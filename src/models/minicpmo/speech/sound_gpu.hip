#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <random>
#include <string>

#include "src/models/minicpmo/speech/arithmetic.hpp"
#include "src/models/minicpmo/speech/sound_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen3_tts/hip/encoder_support.hpp"

namespace superroc::models::minicpmo::speech::sound {
namespace {
namespace kernels = superroc::models::qwen3_tts::hip;
using Buffer = kernels::EncoderDeviceBuffer<float>;
using Ptr = const float*;
using std::string;
using std::to_string;
constexpr Part enc = Part::kEncoder, dit = Part::kFlow, voc = Part::kHiFT;
constexpr int threads = 256, width = 512, channels = 80, layers = 16;
constexpr int mod_width = 9 * width, mod_stride = layers * mod_width + 1024;
int Blocks(int n) {
  return (n + threads - 1) / threads;
}
void Check(hipError_t result) {
  kernels::RequireEncoderHip(result, "sound render");
}
struct Queue {
  hipStream_t stream{};
  kernels::EncoderF32Gemm gemm;
  Queue() { Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
  ~Queue() { (void)hipStreamDestroy(stream); }
  void Wait() {
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
  }
};

struct Matrix {
  Ptr w{}, bias{};
  int in{}, out{};
  const __half* half{};
};
struct Affine {
  Ptr scale{}, bias{};
};
enum class Act { none, silu, gelu, leaky, elu, absolute, mish };

__device__ float Activate(float x, Act act) {
  switch (act) {
    case Act::silu:
      return x / (1 + expf(-x));
    case Act::gelu:
      return .5F * x *
             (1 + tanhf(sqrtf(2.F / pi) * (x + .044715F * x * x * x)));
    case Act::leaky:
      return x < 0 ? x * .01F : x;
    case Act::elu:
      return x < 0 ? expm1f(x) : x;
    case Act::absolute:
      return fabsf(x);
    case Act::mish:
      return x * tanhf(log1pf(expf(x)));
    default:
      return x;
  }
}
__global__ void Finish(float* y, Ptr bias, int n, int out, Act act,
                       float* residual, Ptr gate, Ptr cross) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float value =
        cross ? cross[i] + (cross[n + i] + cross[2 * n + i]) / 2048.F : y[i];
    float f = Activate(value + (bias ? bias[i % out] : 0.F), act);
    if (residual)
      residual[i] += f * (gate ? gate[i % width] : 1.F);
    else
      y[i] = f;
  }
}
__global__ void PackHalf(Ptr x, __half* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    __half hi = __float2half(x[i]);
    dst[i] = hi;
    dst[n + i] = __float2half((x[i] - __half2float(hi)) * 2048.F);
  }
}

struct Compute : Queue {
  __half* pair_input{};
  float* products{};
  // Preserve low bits upstream of pitch. Stack both input halves in
  // the first launch, then apply the weight correction to the high rows.
  void Product(const Matrix& m, Ptr x, float* y, int rows, Act act = Act::none,
               float* residual = nullptr, Ptr gate = nullptr) {
    if (m.half) {
      PackHalf<<<Blocks(rows * m.in), threads, 0, stream>>>(x, pair_input,
                                                            rows * m.in);
      using qwen38_flash_next::rocm::UnquantizedF16Gemm;
      if (!UnquantizedF16Gemm(m.half, pair_input, products, rows * 2, m.out,
                              m.in, stream) ||
          !UnquantizedF16Gemm(m.half + m.in * m.out, pair_input,
                              products + 2 * rows * m.out, rows, m.out, m.in,
                              stream))
        throw std::runtime_error("Unsupported sound FP16 matrix shape.");
    } else
      gemm.Run(m.w, x, y, rows, m.out, m.in, stream);
    if (m.half || m.bias || act != Act::none || residual)
      Finish<<<Blocks(rows * m.out), threads, 0, stream>>>(
          y, m.bias, rows * m.out, m.out, act, residual, gate,
          m.half ? products : nullptr);
  }
};

// Softmax and layer statistics use one reduction per workgroup.
template<bool maximum = false>
__device__ float Reduce(float x, float* tmp) {
  int i = threadIdx.x, lane = i % 32;
  for (int d = 16; d; d /= 2) {
    float z = __shfl_down(x, d, 32);
    x = maximum ? fmaxf(x, z) : x + z;
  }
  if (lane == 0)
    tmp[i / 32] = x;
  __syncthreads();
  x = lane < int(blockDim.x / 32) ? tmp[lane] : (maximum ? -INFINITY : 0.F);
  __syncthreads();
  for (int d = 4; d; d /= 2) {
    float z = __shfl_xor(x, d, 32);
    x = maximum ? fmaxf(x, z) : x + z;
  }
  return __shfl(x, 0, 32);
}
template<int size>
__global__ void Normalize(Ptr x, float* y, Affine affine, float eps, bool mod,
                          Act act, float factor) {
  __shared__ float tmp[threads / 32];
  int i = threadIdx.x;
  x += blockIdx.x * size;
  y += blockIdx.x * size;
  float a = x[i], b = size == width ? x[i + threads] : 0.F;
  float mean = Reduce(a + b, tmp) / size;
  a -= mean;
  if constexpr (size == width)
    b -= mean;
  float inv = 1.F / sqrtf(Reduce(a * a + b * b, tmp) / size + eps);
  for (int j = i; j < size; j += blockDim.x) {
    float s = affine.scale[j] + (mod ? 1.F : 0.F);
    y[j] = factor * Activate((j == i ? a : b) * inv * s + affine.bias[j], act);
  }
}

// Both branches share a GEMM. The history of each starts at a distinct base.
__global__ void CachedColumns(Ptr x, Ptr cache, float* cols, int rows,
                              int taps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b = blockIdx.y;
  if (i >= rows * width * taps)
    return;
  int c = i / taps % width, r = i / (width * taps) + i % taps - (taps - 1);
  cols[b * rows * width * taps + i] =
      r < 0 ? cache[((b + 1) * (taps - 1) + r) * width + c]
            : x[(b * rows + r) * width + c];
}
__global__ void UpdateConv(Ptr x, float* cache, int rows, int past) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
  cache += b * past * width;
  for (int j = 0; j < past; ++j) {
    int r = rows - past + j;
    cache[j * width + c] =
        r < 0 ? cache[(j + rows) * width + c] : x[(b * rows + r) * width + c];
  }
}

// Flow prepends fresh rows. Encoder appends them. Compact only after
// materializing the complete attention input in shared stream scratch.
__global__ void MergeKV(Ptr k, Ptr v, Ptr cache, float* kv, int rows, int old,
                        int capacity, bool prepend) {
  int t = blockIdx.x, b = blockIdx.y;
  int at = prepend ? t : t - old;
  int dst = (b * (rows + old) + t) * 1024;
  for (int i = threadIdx.x; i < 1024; i += threads) {
    if (at >= 0 && at < rows) {
      int j = (b * rows + at) * width + (i / 128) * 64 + i % 64;
      kv[dst + i] = (i % 128 < 64 ? k : v)[j];
    } else
      kv[dst + i] = cache[(b * capacity + t - (prepend ? rows : 0)) * 1024 + i];
  }
}
__global__ void RetainKV(Ptr kv, float* cache, int keys, int keep,
                         int capacity) {
  int t = blockIdx.x, b = blockIdx.y;
  int from = t + (t >= keep && keys > capacity ? keys - capacity : 0);
  for (int i = threadIdx.x; i < 1024; i += threads)
    cache[(b * capacity + t) * 1024 + i] = kv[(b * keys + from) * 1024 + i];
}

__global__ void Attention(Ptr q, Ptr kv, Ptr pos, Ptr u, Ptr v, int rows,
                          int keys, float* out) {
  __shared__ float scores[max_keys], tmp[threads / 32], partial[threads];
  int i = threadIdx.x, t = blockIdx.x, h = blockIdx.y * 64, b = blockIdx.z;
  int lane = i % 32;
  kv += b * keys * 1024 + 2 * h;
  q += (b * rows + t) * width + h;
  float z = q[lane], w = q[lane + 32];
  float high = -INFINITY;
  for (int j = i / 32; j < keys; j += threads / 32) {
    Ptr key = kv + j * 1024;
    float a = (z + (pos ? u[h + lane] : 0.F)) * key[lane] +
              (w + (pos ? u[h + 32 + lane] : 0.F)) * key[lane + 32];
    if (pos) {
      Ptr p = pos + (rows - 1 - t + j) * width + h;
      a += (z + v[h + lane]) * p[lane] + (w + v[h + 32 + lane]) * p[lane + 32];
    }
    for (int d = 16; d; d /= 2)
      a += __shfl_down(a, d, 32);
    if (!lane) {
      scores[j] = a / 8;
      high = fmaxf(high, a / 8);
    }
  }
  high = Reduce<true>(high, tmp);
  float sum = 0;
  for (int j = i; j < keys; j += threads)
    sum += (scores[j] = expf(scores[j] - high));
  sum = Reduce(sum, tmp);
  float value = 0;
  for (int j = i / 64; j < keys; j += threads / 64)
    value += scores[j] * kv[j * 1024 + 64 + i % 64];
  partial[i] = value;
  __syncthreads();
  if (i < 64)
    out[(b * rows + t) * width + h + i] =
        (partial[i] + partial[i + 64] + partial[i + 128] + partial[i + 192]) /
        sum;
}

__global__ void EmbedTime(Ptr grid, float* x) {
  int i = threadIdx.x;
  float a = grid[blockIdx.x] * 1000 * expf(-logf(10000.F) * i / 128);
  x[blockIdx.x * 256 + i] = cosf(a);
  x[blockIdx.x * 256 + 128 + i] = sinf(a);
}
__global__ void PackFlow(Ptr x, Ptr mu, Ptr speaker, float* input, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  int j = i / 80 * 320 + i % 80;
  input[j] = input[j + count * 4] = x[i];
  input[j + 80] = mu[i];
  input[j + 160] = speaker[i % 80];
  input[j + 240] = 0;
  input[j + count * 4 + 80] = input[j + count * 4 + 160] =
      input[j + count * 4 + 240] = 0;
}
__global__ void Advance(float* x, float* field, Ptr grid, int step, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  float f = 1.7F * field[i] - .7F * field[count + i];
  field[i] = f;
  x[i] += (grid[step + 1] - grid[step]) * f;
}

struct Block {
  Matrix qkv, out, fc1, fc2, conv1, conv2, pos;
  Affine qnorm, knorm, convnorm, attnorm, ffnorm;
  Ptr u{}, bias{};
};
__global__ void Positions(float* pe) {
  int j = threadIdx.x * 2;
  float angle =
      (max_keys - 1 - int(blockIdx.x)) * expf(j * (-logf(10000.F) / 512));
  pe[blockIdx.x * width + j] = sinf(angle);
  pe[blockIdx.x * width + j + 1] = cosf(angle);
}
struct Residual {
  Matrix conv[6];
  Ptr alpha[6]{};
  int taps{};
};
struct PitchLayer {
  const double* weight{};
  Ptr bias{};
  int in{}, out{};
};
constexpr int rates[] = {8, 5, 3}, up_taps[] = {16, 11, 7}, down[] = {15, 3, 1};
constexpr int chunk = 16, window_frames = history + delay + chunk;
constexpr int fft_rows = window_frames * (hop / shift) + 1;
constexpr int noise_frames = 300 * 24000 / hop;
struct Weights {
  std::vector<Buffer> storage;
  std::vector<kernels::EncoderDeviceBuffer<__half>> halves;
  const Token2Wav& model;
  int steps, prompt;
  Ptr grid{}, speaker{}, flow_kv{}, flow_cnn{};
  Block blocks[layers];
  Buffer params;
  explicit Weights(const Token2Wav& m)
      : model(m), steps(m.VoiceSteps()), prompt(m.VoiceFrames()) {
    LoadFlow();
    LoadEncoder();
    LoadVocoder();
  }
  Ptr Store(View x) {
    auto dst = storage.emplace_back(x.size()).get();
    Check(hipMemcpy(dst, x.data(), x.size_bytes(), hipMemcpyHostToDevice));
    return dst;
  }
  Ptr Tensor(Part p, const string& name, int size) {
    return Store(model.Tensor(p, name, size));
  }
  void Split(Matrix& m, View w) {
    auto dst = halves.emplace_back(2 * w.size()).get();
    std::vector<__half> data(2 * w.size());
    for (size_t j = 0; j < w.size(); ++j) {
      data[j] = __float2half(w[j]);
      data[w.size() + j] =
          __float2half((w[j] - __half2float(data[j])) * 2048.F);
    }
    Check(hipMemcpy(dst, data.data(), data.size() * sizeof(__half),
                    hipMemcpyHostToDevice));
    m.half = dst;
  }
  Matrix Linear(Part p, const string& name, int in, int out, bool bias = true) {
    Matrix m{nullptr, bias ? Tensor(p, name + ".bias", out) : nullptr, in, out};
    auto w = model.Tensor(p, name + ".weight", in * out);
    if (p == enc || (p == dit && name.find("adaLN") == string::npos &&
                     name.find("t_embedder") == string::npos))
      Split(m, w);
    else
      m.w = Store(w);
    return m;
  }
  Affine Norm(Part p, const string& name, int size = width) {
    return {Tensor(p, name + ".weight", size), Tensor(p, name + ".bias", size)};
  }
  void LoadBlock(Block& b, Part p, const string& name) {
    string a = name + (p == dit ? ".attn." : ".self_attn.");
    string qkv = a + (p == dit ? "to_" : "linear_");
    Vec weights, bias;
    for (auto suffix : {"q", "k", "v"}) {
      auto w = model.Tensor(p, qkv + suffix + ".weight", width * width);
      auto v = model.Tensor(p, qkv + suffix + ".bias", width);
      weights.insert(weights.end(), w.begin(), w.end());
      bias.insert(bias.end(), v.begin(), v.end());
    }
    b.qkv = {nullptr, Store(bias), width, 3 * width};
    Split(b.qkv, weights);
    b.out = Linear(p, a + (p == dit ? "proj" : "linear_out"), 512, 512);
    string ff = name + (p == dit ? ".mlp.fc" : ".feed_forward.w_");
    b.fc1 = Linear(p, ff + "1", 512, 2048);
    b.fc2 = Linear(p, ff + "2", 2048, 512);
    if (p == dit) {
      b.qnorm = Norm(p, a + "q_norm", 64);
      b.knorm = Norm(p, a + "k_norm", 64);
      b.conv1 = Linear(p, name + ".conv.block.1", 1536, 512);
      b.convnorm = Norm(p, name + ".conv.block.3");
      b.conv2 = Linear(p, name + ".conv.block.6", 1536, 512);
    }
  }
  Matrix embed[2], look1, look2, up, projection;
  Affine embed_norm[2], after;
  Ptr table{}, enc_cnn{}, enc_kv{};
  Block encoder[10];
  Buffer pe;
  void LoadEncoder() {
    enc_cnn =
        Tensor(Part::kPrompt, "prompt_cache.conformer_cnn_cache", 6 * 512);
    enc_kv = Tensor(Part::kPrompt, "prompt_cache.conformer_att_cache",
                    10 * prompt * 1024);
    table = Tensor(Part::kExtra, "input_embedding.weight", 6561 * 512);
    projection = Linear(Part::kExtra, "encoder_proj", 512, 80);
    after = Norm(enc, "after_norm");
    up = Linear(enc, "up_layer.conv", 5 * 512, 512);
    look1 = Linear(enc, "pre_lookahead_layer.conv1", 4 * 512, 512);
    look2 = Linear(enc, "pre_lookahead_layer.conv2", 3 * 512, 512);
    for (int level = 0; level < 2; ++level) {
      string prefix = level ? "up_" : "";
      embed[level] = Linear(enc, prefix + "embed.out.0", 512, 512);
      embed_norm[level] = Norm(enc, prefix + "embed.out.1");
      for (int l = 0; l < (level ? 4 : 6); ++l) {
        auto name = prefix + "encoders." + to_string(l);
        Block& b = encoder[level * 6 + l];
        LoadBlock(b, enc, name);
        b.attnorm = Norm(enc, name + ".norm_mha");
        b.ffnorm = Norm(enc, name + ".norm_ff");
        b.pos = Linear(enc, name + ".self_attn.linear_pos", 512, 512, false);
        b.u = Tensor(enc, name + ".self_attn.pos_bias_u", 512);
        b.bias = Tensor(enc, name + ".self_attn.pos_bias_v", 512);
      }
    }
    pe.Reset((2 * max_keys - 1) * width);
    Queue q;
    Positions<<<2 * max_keys - 1, threads, 0, q.stream>>>(pe.get());
    q.Wait();
  }
  PitchLayer pitch[6];
  std::array<kernels::EncoderDeviceBuffer<double>, 6> pitch_data;
  Matrix source, pre, post, upsample[3], side[3];
  Residual aux[3], main[3][3];
  kernels::EncoderDeviceBuffer<Transform> transform;
  void LoadResidual(Residual& r, const string& name, int ch, int taps) {
    r.taps = taps;
    for (int i = 0; i < 6; ++i) {
      string id = to_string(1 + i % 2) + "." + to_string(i / 2);
      r.alpha[i] = Tensor(voc, name + ".activations" + id + ".alpha", ch);
      r.conv[i] = Linear(voc, name + ".convs" + id, ch * taps, ch);
    }
  }
  void LoadVocoder() {
    for (int i = 0; i < 6; ++i) {
      string name = i == 5 ? "f0_predictor.classifier"
                           : "f0_predictor.condnet." + to_string(2 * i);
      int in = i == 0 ? 320 : (i == 5 ? 512 : 1536), out = i == 5 ? 1 : 512;
      auto weight = model.Tensor(voc, name + ".weight", in * out);
      std::vector<double> values(weight.begin(), weight.end());
      pitch_data[i].Reset(values.size());
      Check(hipMemcpy(pitch_data[i].get(), values.data(),
                      values.size() * sizeof(double), hipMemcpyHostToDevice));
      pitch[i] = {pitch_data[i].get(), Tensor(voc, name + ".bias", out), in,
                  out};
    }
    source = Linear(voc, "m_source.l_linear", bins, 1);
    pre = Linear(voc, "conv_pre", 5 * 80, 512);
    post = Linear(voc, "conv_post", 7 * 64, 18);
    for (int i = 0; i < 3; ++i) {
      int ch = 256 >> i;
      string id = to_string(i);
      upsample[i] = Linear(voc, "ups." + id, up_taps[i] * 2 * ch, ch);
      side[i] = Linear(voc, "source_downs." + id,
                       (i == 2 ? 1 : 2 * down[i]) * 18, ch);
      LoadResidual(aux[i], "source_resblocks." + id, ch, i == 2 ? 11 : 7);
      for (int j = 0; j < 3; ++j)
        LoadResidual(main[i][j], "resblocks." + to_string(i * 3 + j), ch,
                     3 + 4 * j);
    }
    transform.Reset(1);
    Transform tables;
    Check(hipMemcpy(transform.get(), &tables, sizeof(tables),
                    hipMemcpyHostToDevice));
  }
  Matrix input, output;
  void LoadFlow() {
    auto sp = model.CachedSpeaker();
    Vec unit(sp.begin(), sp.end());
    float ss = 0;
    for (float v : unit)
      ss += v * v;
    for (auto& v : unit)
      v /= std::max(1e-12F, std::sqrt(ss));
    speaker = Store(model.SpeakerAffine(unit));
    grid = Store(Times(steps));
    input = Linear(dit, "estimator.in_proj", 320, 512);
    output = Linear(dit, "estimator.final_layer.linear", 512, 80);
    flow_kv = Tensor(Part::kPrompt, "prompt_cache.estimator_att_cache",
                     2 * steps * layers * prompt * 1024);
    flow_cnn = Tensor(Part::kPrompt, "prompt_cache.estimator_cnn_cache",
                      2 * steps * layers * 2 * 1024);
    // Time and modulation are invariant across pieces and branches.
    params.Reset(steps * mod_stride);
    Buffer a(steps * 512), b(steps * 512), mod(steps * mod_width);
    Compute q;
    auto t0 = Linear(dit, "estimator.t_embedder.mlp.0", 256, 512);
    auto t2 = Linear(dit, "estimator.t_embedder.mlp.2", 512, 512);
    EmbedTime<<<steps, 128, 0, q.stream>>>(grid, a.get());
    q.Product(t0, a.get(), b.get(), steps, Act::silu);
    q.Product(t2, b.get(), a.get(), steps, Act::silu);
    for (int i = 0; i <= layers; ++i) {
      string stem = i == layers ? "estimator.final_layer"
                                : "estimator.blocks." + to_string(i);
      if (i < layers)
        LoadBlock(blocks[i], dit, stem);
      int out = i == layers ? 1024 : mod_width;
      auto m = Linear(dit, stem + ".adaLN_modulation.1", 512, out);
      q.Product(m, a.get(), mod.get(), steps);
      Check(hipMemcpy2DAsync(params.get() + i * mod_width,
                             mod_stride * sizeof(float), mod.get(),
                             out * sizeof(float), out * sizeof(float), steps,
                             hipMemcpyDeviceToDevice, q.stream));
    }
    q.Wait();
  }
};

__global__ void ResetKV(Ptr src, float* dst, int prompt, int capacity,
                        int branches, int slots) {
  int row = blockIdx.x, slot = blockIdx.y, b = blockIdx.z;
  src += (b * slots + slot) * prompt * 1024;
  dst += ((slot * branches + b) * capacity + row) * 1024;
  for (int i = threadIdx.x; i < 1024; i += threads)
    dst[i] = src[(i / 128 * prompt + row) * 128 + i % 128];
}
__global__ void ResetConv(Ptr src, float* dst, int slots) {
  int slot = blockIdx.x, b = blockIdx.y, layer = blockIdx.z;
  for (int i = threadIdx.x; i < 1024; i += threads)
    dst[((slot * 2 + layer) * 2 + b) * 1024 + i] =
        src[((b * slots + slot) * 2 + i / 512) * 1024 + layer * 512 + i % 512];
}
__global__ void Noise(Ptr table, float* x, int start, int n) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n)
    x[i] = table[(i % 80) * 30000 + start + i / 80];
}

using Clock = std::chrono::steady_clock;
__global__ void Unpack(Ptr src, float* q, float* k, float* v, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < count) {
    int j = i / width * (3 * width) + i % width;
    q[i] = src[j];
    k[i] = src[j + width];
    v[i] = src[j + 2 * width];
  }
}
struct Flow : Compute {
  const Weights& w;
  SoundTrace* trace{};
  int flow_old;
  float *flow_cache{}, *flow_conv{}, *normal{}, *mel{}, *packed{}, *field{},
      *mu{};
  float *x{}, *a{}, *y{}, *q{}, *k{}, *v{}, *kv{}, *att{}, *wide{}, *cols{},
      *position{};
  explicit Flow(const Weights& weights) : w(weights), flow_old(w.prompt) {}
  void ResetFlow() {
    int slots = w.steps * layers;
    ResetKV<<<dim3(w.prompt, slots, 2), threads, 0, stream>>>(
        w.flow_kv, flow_cache, w.prompt, w.prompt + 100, 2, slots);
    ResetConv<<<dim3(slots, 2, 2), threads, 0, stream>>>(w.flow_cnn, flow_conv,
                                                         slots);
  }
  void Mark(const char* name, Clock::time_point& start) {
    if (!trace)
      return;
    Wait();
    auto end = Clock::now();
    trace->milliseconds[name] +=
        std::chrono::duration<double, std::milli>(end - start).count();
    start = end;
  }
  void Save(const string& name, Ptr data, int count) {
    if (!trace || !count)
      return;
    auto& dst = trace->stages[name];
    auto prev = dst.size();
    dst.resize(prev + count);
    Check(hipMemcpyAsync(dst.data() + prev, data, count * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Wait();
  }
  void Norm(Ptr src, float* dst, int rows, Affine weights, float eps = 1e-5F,
            Act act = Act::none, float factor = 1) {
    Normalize<width><<<rows, threads, 0, stream>>>(src, dst, weights, eps,
                                                   false, act, factor);
  }
  void Modulate(Ptr mod, int rows) {
    Normalize<width><<<rows, threads, 0, stream>>>(
        x, a, Affine{mod + width, mod}, 1e-6F, true, Act::none, 1.F);
  }
  void Cached(Matrix m, Ptr src, float* dst, float* cache, int rows,
              int branches, float* residual = nullptr, Ptr gate = nullptr) {
    int taps = m.in / width;
    CachedColumns<<<dim3(Blocks(rows * m.in), branches), threads, 0, stream>>>(
        src, cache, cols, rows, taps);
    UpdateConv<<<dim3(width / threads, branches), threads, 0, stream>>>(
        src, cache, rows, taps - 1);
    Product(m, cols, dst, rows * branches, Act::none, residual, gate);
  }
  void Attend(const Block& block, int rows, int old, int keep, int cap,
              float* cache, Ptr gate, Ptr pe = nullptr) {
    int branches = pe ? 1 : 2, n = rows * branches, keys = old + rows;
    Product(block.qkv, a, wide, n);
    Unpack<<<Blocks(n * width), threads, 0, stream>>>(wide, q, k, v, n * width);
    if (!pe) {
      Normalize<64><<<n * 8, 64, 0, stream>>>(q, q, block.qnorm, 1e-5F, false,
                                              Act::none, 1.F);
      Normalize<64><<<n * 8, 64, 0, stream>>>(k, k, block.knorm, 1e-5F, false,
                                              Act::none, 1.F);
    } else
      Product(block.pos, pe, position, 2 * keys - 1);
    MergeKV<<<dim3(keys, branches), threads, 0, stream>>>(k, v, cache, kv, rows,
                                                          old, cap, !pe);
    RetainKV<<<dim3(std::min(keys, cap), branches), threads, 0, stream>>>(
        kv, cache, keys, keep, cap);
    Attention<<<dim3(rows, 8, branches), threads, 0, stream>>>(
        q, kv, pe ? position : nullptr, block.u, block.bias, rows, keys, att);
    Product(block.out, att, y, n, Act::none, x, gate);
  }
  void FeedForward(const Block& b, int n, Ptr gate) {
    Product(b.fc1, a, wide, n, gate ? Act::gelu : Act::silu);
    Product(b.fc2, wide, y, n, Act::none, x, gate);
  }
  void Field(int step, int rows) {
    int n = rows * 2, cap = w.prompt + 100;
    Ptr mod = w.params.get() + step * mod_stride;
    Product(w.input, packed, x, n);
    for (int i = 0; i < layers; ++i, mod += mod_width) {
      const Block& block = w.blocks[i];
      int slot = step * layers + i;
      float* state = flow_conv + slot * 4096;
      Modulate(mod, n);
      Attend(block, rows, flow_old, w.prompt, cap,
             flow_cache + size_t(slot) * 2 * cap * 1024, mod + 2 * width);
      Modulate(mod + 6 * width, n);
      Cached(block.conv1, a, y, state, rows, 2);
      Norm(y, a, n, block.convnorm, 1e-5F, Act::mish);
      Cached(block.conv2, a, y, state + 2048, rows, 2, x, mod + 8 * width);
      Modulate(mod + 3 * width, n);
      FeedForward(block, n, mod + 5 * width);
    }
    Modulate(mod, n);
    Product(w.output, a, field, n);
  }
  void Solve(int rows, View noise) {
    int count = rows * 80;
    if (noise.empty())
      Noise<<<Blocks(count), threads, 0, stream>>>(normal, mel, flow_old,
                                                   count);
    else
      Check(hipMemcpyAsync(mel, noise.data(), noise.size_bytes(),
                           hipMemcpyHostToDevice, stream));
    if (trace) {
      Save("time", w.grid, w.steps + 1);
      Save("noise", mel, count);
    }
    for (int step = 0; step < w.steps; ++step) {
      PackFlow<<<Blocks(count), threads, 0, stream>>>(mel, mu, w.speaker,
                                                      packed, count);
      if (!step && trace)
        Save("flow_input", packed, 8 * count);
      auto tic = Clock::now();
      Field(step, rows);
      Advance<<<Blocks(count), threads, 0, stream>>>(mel, field, w.grid, step,
                                                     count);
      if (trace) {
        string suffix = to_string(step + 1);
        Mark(("flow_step_" + suffix).c_str(), tic);
        if (step == 0 || step == 4 || step + 1 == w.steps) {
          Save("field" + suffix, field, count);
          Save("state" + suffix, mel, count);
        }
      }
    }
    flow_old = std::min(w.prompt + 100, flow_old + rows);
    if (trace)
      Save("mel", mel, count);
  }
};

__global__ void Gather(const Id* ids, Ptr table, float* dst) {
  int row = blockIdx.x;
  for (int i = threadIdx.x; i < width; i += threads)
    dst[row * width + i] = table[ids[row] * width + i];
}
__global__ void LookAhead(Ptr x, float* columns, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  int r = i / 2048 + i % 4;
  columns[i] = x[r * width + (i / 4) % width];
}
__global__ void DoubleRows(Ptr x, float* dst) {
  int row = blockIdx.x;
  for (int i = threadIdx.x; i < width; i += threads)
    dst[row * width + i] = x[row / 2 * width + i];
}
struct Encoder : Flow {
  using Flow::Flow;
  Id* ids{};
  float *enc_cache{}, *enc_conv{};
  int enc_old[2]{};
  void ResetEncoder() {
    Check(hipMemcpyAsync(enc_conv, w.enc_cnn, 6 * width * sizeof(float),
                         hipMemcpyDeviceToDevice, stream));
    for (int level = 0; level < 2; ++level) {
      int keep = level ? w.prompt : w.prompt / 2;
      enc_old[level] = keep;
      ResetKV<<<dim3(keep, level ? 4 : 6), threads, 0, stream>>>(
          w.enc_kv + level * 6 * w.prompt * 1024,
          enc_cache + level * 6 * (w.prompt + 100) * 1024, w.prompt,
          w.prompt + 100, 1, level ? 4 : 6);
    }
  }
  void Encode(const Piece& piece, int fresh) {
    int count = int(piece.codes.size());
    Check(hipMemcpyAsync(ids, piece.codes.data(), count * sizeof(Id),
                         hipMemcpyHostToDevice, stream));
    Gather<<<count, threads, 0, stream>>>(ids, w.table, y);
    for (int level = 0; level < 2; ++level) {
      int rows = level ? 2 * fresh : fresh;
      if (level) {
        DoubleRows<<<rows, threads, 0, stream>>>(x, a);
        Cached(w.up, a, y, enc_conv + 2 * width, rows, 1);
      }
      Product(w.embed[level], y, x, level ? rows : count);
      Norm(x, x, level ? rows : count, w.embed_norm[level], 1e-5F, Act::none,
           std::sqrt(512.F));
      if (!level) {
        if (piece.last)
          Check(hipMemsetAsync(x + rows * width, 0, 3 * width * sizeof(float),
                               stream));
        LookAhead<<<Blocks(rows * 2048), threads, 0, stream>>>(x, cols,
                                                               rows * 2048);
        Product(w.look1, cols, a, rows, Act::leaky);
        Cached(w.look2, a, y, enc_conv, rows, 1, x);
      }
      int keep = level ? w.prompt : w.prompt / 2,
          cap = keep + (level ? 100 : 50);
      int keys = enc_old[level] + rows;
      Ptr pe = w.pe.get() + (max_keys - keys) * width;
      for (int l = 0; l < (level ? 4 : 6); ++l) {
        int i = level * 6 + l;
        const Block& block = w.encoder[i];
        Norm(x, a, rows, block.attnorm, 1e-12F);
        Attend(block, rows, enc_old[level], keep, cap,
               enc_cache + i * (w.prompt + 100) * 1024, nullptr, pe);
        Norm(x, a, rows, block.ffnorm, 1e-12F);
        FeedForward(block, rows, nullptr);
      }
      enc_old[level] = std::min(cap, keys);
    }
    Norm(x, a, 2 * fresh, w.after);
    if (trace)
      Save("encoder", a, 2 * fresh * width);
    Product(w.projection, a, mu, 2 * fresh);
  }
};

__global__ void PitchColumns(Ptr features, const double* hidden,
                             double* columns, int count, int available,
                             bool first) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  if (first) {
    int t = i / 320 + i % 4;
    columns[i] = t < available ? features[t * 80 + i / 4 % 80] : 0.;
  } else {
    int t = i / 1536 + i % 3 - 2;
    columns[i] = t >= 0 ? hidden[t * 512 + i / 3 % 512] : 0.;
  }
}
__global__ void PitchAct(double* hidden, Ptr bias, float* pitch, int count,
                         bool last) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  double z = hidden[i] + bias[last ? 0 : i % 512];
  if (last)
    pitch[i] = float(fabs(z));
  else
    hidden[i] = z < 0 ? expm1(z) : z;
}
__global__ void Harmonics(Ptr pitch, int rows, double* phase, float* sine) {
  int h = threadIdx.x;
  if (h >= bins)
    return;
  double p = phase[h];
  for (int i = 0; i < rows; ++i) {
    float f = pitch[i];
    float inc = fmodf(f * (h + 1) / 24000.F, 1.F);
    p = fmod(p + double(inc) * hop, 1.);
    sine[i * bins + h] =
        f > 10 ? .1F * float(sin(p * 2 * std::numbers::pi)) : 0.F;
  }
  phase[h] = p;
}
__global__ void Excitation(Ptr pitch, Ptr sine, Ptr noise, Ptr weight, Ptr bias,
                           float* out, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  float amplitude = pitch[i / hop] > 10 ? .003F : .1F / 3;
  float a = *bias;
  for (int h = 0; h < bins; ++h)
    a += weight[h] *
         (sine[i / hop * bins + h] + amplitude * noise[i * bins + h]);
  out[i] = tanhf(a);
}
__global__ void Spectrum(Ptr samples, int n, float* spec, int count,
                         const Transform* tr) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  int k = i % bins, t = i / bins;
  float a = 0, b = 0;
  for (int j = 0; j < fft; ++j) {
    int r = abs(t * shift + j - fft / 2);
    float f = tr->window[j] * samples[r < n ? r : 2 * n - r - 2];
    a += f * tr->cosine[j][k];
    b -= f * tr->sine[j][k];
  }
  spec[t * 2 * bins + k] = a;
  spec[t * 2 * bins + bins + k] = b;
}
__global__ void PredictedSpectrum(float* data, int count) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  int j = i / bins * 2 * bins + i % bins;
  float mag = fminf(expf(data[j]), 100.F), angle = sinf(data[j + bins]);
  data[j] = mag * cosf(angle);
  data[j + bins] = mag * sinf(angle);
}
__global__ void Inverse(Ptr data, int rows, int start, float* pcm, int count,
                        const Transform* tr) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= count)
    return;
  int center = start + i + fft / 2;
  float sum = 0, weight = 0;
  for (int t = center / shift - (fft / shift - 1); t <= center / shift; ++t) {
    if (t < 0 || t >= rows)
      continue;
    int j = center - t * shift;
    Ptr p = data + t * 2 * bins;
    float a = p[0] + (j % 2 ? -p[bins - 1] : p[bins - 1]);
    for (int k = 1; k < bins - 1; ++k)
      a += 2 * (p[k] * tr->cosine[j][k] - p[k + bins] * tr->sine[j][k]);
    sum += a * tr->window[j] / fft;
    weight += tr->window[j] * tr->window[j];
  }
  pcm[i] = fminf(.99F, fmaxf(-.99F, sum / weight));
}

// Lower repeated rows directly into convolution columns.
// The last upsampling stage reserves its first row for reflection.
template<typename T>
__global__ void VocColumns(Ptr src, T* dst, int n, int ch, int taps, int left,
                           int dilation, int stride, int repeat, int available,
                           float slope) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i >= n)
    return;
  int j = i / taps;
  int t = j / ch * stride + i % taps * dilation - left;
  float f =
      (t < 0 || t / repeat >= available) ? 0.F : src[t / repeat * ch + j % ch];
  if (f < 0)
    f *= slope;
  dst[i] = T(f);
}
__global__ void Snake(Ptr src, Ptr alpha, float* dst, int ch, int n) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n) {
    float a = alpha[i % ch], f = src[i], s = sinf(f * a);
    dst[i] = f + s * s / (a + 1e-9F);
  }
}
__global__ void Combine(float* dst, Ptr src, int n, bool init, bool average) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n) {
    float value = (init ? 0.F : dst[i]) + src[i];
    dst[i] = average ? value / 3 : value;
  }
}
struct PitchBlas {
  rocblas_handle handle{};
  PitchBlas() {
    kernels::RequireEncoderRocblas(rocblas_create_handle(&handle),
                                   "pitch handle");
  }
  ~PitchBlas() { (void)rocblas_destroy_handle(handle); }
};
struct Vocoder : Encoder {
  using Encoder::Encoder;
  PitchBlas blas;
  double *hidden{}, *pitch_columns{}, *phase{};
  float *pitch{}, *sine{}, *spec{}, *spectral{}, *history_mel{}, *history_src{},
      *pcm{}, *source_noise{};
  float *current{}, *branch{}, *sum{}, *skip{}, *temp{}, *snake{}, *voc_cols{};

  int emitted = 0, generated = 0, received = 0, offset = 0;
  void Pitch(Ptr features, int available, int rows) {
    for (int i = 0; i < 6; ++i) {
      auto& m = w.pitch[i];
      if (i < 5)
        PitchColumns<<<Blocks(rows * m.in), threads, 0, stream>>>(
            features, hidden, pitch_columns, rows * m.in, available, !i);
      const double one = 1, zero = 0;
      double* dst = i == 5 ? pitch_columns : hidden;
      kernels::RequireEncoderRocblas(
          rocblas_dgemm(blas.handle, rocblas_operation_transpose,
                        rocblas_operation_none, m.out, rows, m.in, &one,
                        m.weight, m.in, i == 5 ? hidden : pitch_columns, m.in,
                        &zero, dst, m.out),
          "pitch convolution");
      PitchAct<<<Blocks(rows * m.out), threads, 0, stream>>>(
          dst, m.bias, pitch, rows * m.out, i == 5);
    }
  }
  void Conv(const Matrix& m, Ptr src, float* dst, int rows, int ch,
            int available, int left, int dil = 1, int stride = 1,
            int repeat = 1, float slope = 1, float* residual = nullptr) {
    int count = rows * m.in;
    VocColumns<float><<<Blocks(count), threads, 0, stream>>>(
        src, voc_cols, count, ch, m.in / ch, left, dil, stride, repeat,
        available, slope);
    Product(m, voc_cols, dst, rows, Act::none, residual);
  }
  void ResidualBlock(const Residual& r, Ptr src, float* dst, int rows, int ch) {
    int n = rows * ch;
    if (src != dst)
      Check(hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice,
                           stream));
    for (int i = 0; i < 6; ++i) {
      Snake<<<Blocks(n), threads, 0, stream>>>(i % 2 ? temp : dst, r.alpha[i],
                                               snake, ch, n);
      int d = i % 2 ? 1 : 1 + i;
      Conv(r.conv[i], snake, temp, rows, ch, rows, (r.taps - 1) * d, d, 1, 1, 1,
           i % 2 ? dst : nullptr);
    }
  }
  void Decode(Ptr features, Ptr src, int frames, bool final, float* output,
              int count) {
    auto tic = Clock::now();
    int rows = frames - (final ? 0 : 4);
    int spec_rows = rows * (hop / shift) + 1;
    Spectrum<<<Blocks(spec_rows * bins), threads, 0, stream>>>(
        src, frames * hop, spec, spec_rows * bins, w.transform.get());
    Mark("source_stft", tic);
    Conv(w.pre, features, current, rows, 80, frames, 0);
    for (int i = 0; i < 3; ++i) {
      int ch = 256 >> i, stride = down[i];
      int up_rows = rows * rates[i];
      Conv(w.upsample[i], current, skip + (i == 2 ? ch : 0), up_rows, 2 * ch,
           rows, up_taps[i] - 1, 1, 1, rates[i], .1F);
      rows = up_rows + (i == 2);
      if (i == 2)
        Check(hipMemcpyAsync(skip, skip + 2 * ch, ch * sizeof(float),
                             hipMemcpyDeviceToDevice, stream));
      Conv(w.side[i], spec, branch, rows, 18, spec_rows, stride - 1, 1, stride);
      ResidualBlock(w.aux[i], branch, branch, rows, ch);
      int n = rows * ch;
      Combine<<<Blocks(n), threads, 0, stream>>>(skip, branch, n, false, false);
      for (int j = 0; j < 3; ++j) {
        ResidualBlock(w.main[i][j], skip, branch, rows, ch);
        Combine<<<Blocks(n), threads, 0, stream>>>(sum, branch, n, j == 0,
                                                   j == 2);
      }
      std::swap(current, sum);
    }
    Conv(w.post, current, spectral, rows, 64, rows, 6, 1, 1, 1, .01F);
    Mark("vocoder_convolutions", tic);
    PredictedSpectrum<<<Blocks(rows * bins), threads, 0, stream>>>(spectral,
                                                                   rows * bins);
    Inverse<<<Blocks(count), threads, 0, stream>>>(
        spectral, rows, (emitted - offset) * hop, output, count,
        w.transform.get());
    Mark("inverse", tic);
  }

  float *next_mel{}, *next_src{};
  Ptr uniform{};
  void Process(bool final, int base, int initial, int& written) {
    int target = std::max(0, received - (final ? 0 : 3));
    if (target > generated) {
      int start = std::max(0, generated - 8);
      int count = target - generated;
      auto tic = Clock::now();
      Pitch(history_mel + (start - base) * 80, received - start,
            target - start);
      Mark("pitch", tic);
      Ptr f0 = pitch + (generated - start);
      float* out = history_src + (generated - base) * hop;
      Harmonics<<<1, 64, 0, stream>>>(f0, count, phase, sine);
      for (int j = 0; j < count;) {
        int row = (generated + j) % noise_frames;
        int length = std::min(count - j, noise_frames - row);
        Ptr table = uniform
                        ? uniform + row * hop * bins
                        : source_noise + (generated + j - initial) * hop * bins;
        Excitation<<<Blocks(length * hop), threads, 0, stream>>>(
            f0 + j, sine + j * bins, table, w.source.w, w.source.bias,
            out + j * hop, length * hop);
        j += length;
      }
      generated = target;
      Mark("source", tic);
      if (trace) {
        Save("pitch", f0, count);
        Save("source", out, count * hop);
      }
    }
    int next = std::max(0, generated - (final ? 0 : 5));
    if (next > emitted) {
      int count = (next - emitted) * hop;
      Decode(history_mel + (offset - base) * 80,
             history_src + (offset - base) * hop, generated - offset, final,
             pcm + written, count);
      written += count;
      emitted = next;
    }
    offset = std::max(0, emitted - history);
  }
  void SourceTable(View noise, int frames, bool last, Ptr native) {
    uniform = noise.empty() ? native : nullptr;
    if (uniform)
      return;
    int count = std::max(0, received + frames - (last ? 0 : 3) - generated);
    for (int j = 0; j < count;) {
      int row = (generated + j) % noise_frames;
      int length = std::min(count - j, noise_frames - row);
      if (noise.size() < size_t(row + length) * hop * bins)
        throw std::runtime_error("Short source noise.");
      Check(hipMemcpyAsync(
          source_noise + j * hop * bins, noise.data() + row * hop * bins,
          length * hop * bins * sizeof(float), hipMemcpyHostToDevice, stream));
      j += length;
    }
  }
  int Synthesize(int frames, bool last) {
    int base = offset, initial = generated;
    int written =
        (!emitted && !last && received + frames > delay) ? delay * hop : 0;
    if (written)
      Check(hipMemsetAsync(pcm, 0, written * sizeof(float), stream));
    if (frames)
      Check(hipMemcpyAsync(history_mel + (received - base) * 80, mel,
                           frames * 80 * sizeof(float), hipMemcpyDeviceToDevice,
                           stream));
    for (int j = 0; j < frames; j += chunk) {
      received += std::min(chunk, frames - j);
      Process(false, base, initial, written);
    }
    if (last)
      Process(true, base, initial, written);
    if (!last) {
      if (received > offset)
        Check(hipMemcpyAsync(next_mel, history_mel + (offset - base) * 80,
                             (received - offset) * 80 * sizeof(float),
                             hipMemcpyDeviceToDevice, stream));
      if (generated > offset)
        Check(hipMemcpyAsync(next_src, history_src + (offset - base) * hop,
                             (generated - offset) * hop * sizeof(float),
                             hipMemcpyDeviceToDevice, stream));
      std::swap(history_mel, next_mel);
      std::swap(history_src, next_src);
    }
    return written;
  }
};

// Reserve a single aligned allocation. Flow and decoding run in order,
// so their transient rows can occupy the same part of the arena.
struct Arena {
  float* base{};
  size_t used{};
  template<typename T>
  void Take(T*& target, size_t count) {
    if (base)
      target = reinterpret_cast<T*>(base + used);
    used += (sizeof(T) * count + 255) / 256 * (256 / sizeof(float));
  }
};

struct NativeNoise {
  Buffer gaussian, uniform;
  explicit NativeNoise(unsigned seed)
      : gaussian(80 * 30000), uniform(noise_frames * hop * bins) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> draw;
    Vec staging(gaussian.size());
    for (float& f : staging)
      f = normal(rng);
    Check(hipMemcpy(gaussian.get(), staging.data(),
                    staging.size() * sizeof(float), hipMemcpyHostToDevice));
    for (size_t i = 0; i < uniform.size(); i += staging.size()) {
      auto count = std::min(staging.size(), uniform.size() - i);
      for (size_t j = 0; j < count; ++j)
        staging[j] = draw(rng);
      Check(hipMemcpy(uniform.get() + i, staging.data(), count * sizeof(float),
                      hipMemcpyHostToDevice));
    }
  }
};
struct Turn final : Vocoder, DeviceStream {
  Buffer storage;
  std::unique_ptr<NativeNoise> own_noise;
  Ptr native{};
  bool closed = false;
  size_t Layout(float* base) {
    Arena pool{base};
    int cap = w.prompt + 100;
    pool.Take(flow_cache, size_t(w.steps) * layers * 2 * cap * 1024);
    pool.Take(flow_conv, w.steps * layers * 4096);
    pool.Take(enc_cache, 10 * cap * 1024);
    pool.Take(enc_conv, 6 * width);
    pool.Take(phase, bins);
    pool.Take(mel, max_keys * 80);
    pool.Take(source_noise, (max_keys + delay) * hop * bins);
    for (float** dst : {&history_mel, &next_mel})
      pool.Take(*dst, (max_keys + history + delay) * 80);
    for (float** dst : {&history_src, &next_src})
      pool.Take(*dst, (max_keys + history + delay) * hop);
    auto shared = pool.used;
    pool.Take(ids, max_keys);
    pool.Take(packed, 2 * max_keys * 320);
    pool.Take(field, 2 * max_keys * 80);
    pool.Take(mu, max_keys * 80);
    for (float** dst : {&x, &a, &y, &q, &k, &v, &att, &position})
      pool.Take(*dst, 2 * max_keys * width);
    pool.Take(kv, 2 * max_keys * 1024);
    pool.Take(wide, 2 * max_keys * 2048);
    pool.Take(cols, 2 * max_keys * 1536);
    pool.Take(pair_input, 2 * 2 * max_keys * 2048);
    pool.Take(products, 3 * 2 * max_keys * 2048);
    auto flow_size = pool.used;
    pool.used = shared;
    pool.Take(hidden, window_frames * 512);
    pool.Take(pitch_columns, window_frames * 1536);
    pool.Take(pitch, window_frames);
    pool.Take(sine, window_frames * bins);
    pool.Take(spec, fft_rows * 2 * bins);
    pool.Take(spectral, fft_rows * 2 * bins);
    for (float** dst : {&current, &branch, &sum, &skip, &temp, &snake})
      pool.Take(*dst, fft_rows * 64);
    pool.Take(voc_cols, fft_rows * 1024);

    pool.Take(pcm, (max_keys + delay) * hop);
    return std::max(flow_size, pool.used);
  }
  Turn(const Weights& weights, const NativeNoise& defaults, unsigned seed)
      : Vocoder(weights) {
    storage.Reset(Layout(nullptr));
    Layout(storage.get());
    if (seed)
      own_noise = std::make_unique<NativeNoise>(seed);
    auto& noise = seed ? *own_noise : defaults;
    normal = noise.gaussian.get();
    native = noise.uniform.get();
    kernels::RequireEncoderRocblas(rocblas_set_stream(blas.handle, stream),
                                   "pitch stream");
    Check(hipMemsetAsync(phase, 0, bins * sizeof(double), stream));
    ResetFlow();
    ResetEncoder();
    Wait();
  }
  void Render(const Piece& piece, SoundTrace* record, View noise, View table,
              Vec& result) override {
    if (closed)
      throw std::runtime_error("Sound stream already closed.");
    if (!piece.last && piece.codes.size() <= 3)
      throw std::runtime_error(
          "Nonfinal sound piece needs three lookahead codes.");
    if (piece.codes.size() > 30000 / 2)
      throw std::runtime_error("Sound piece exceeds noise capacity.");
    int fresh = int(piece.codes.size()) - (piece.last ? 0 : 3);
    int frames = 2 * fresh;
    if (frames + flow_old > max_keys)
      throw std::runtime_error(
          "Sound piece exceeds estimator attention buffer.");
    if (!noise.empty() && noise.size() != size_t(frames) * 80)
      throw std::runtime_error("Wrong flow noise shape.");
    detail::CheckCodes(piece.codes);
    trace = record;
    if (trace)
      *trace = {};
    auto begin = Clock::now(), tic = begin;
    SourceTable(table, frames, piece.last, native);
    if (fresh) {
      Encode(piece, fresh);
      Mark("encoder", tic);
      Solve(frames, noise);
      Mark("flow_all", tic);
    }
    int count = Synthesize(frames, piece.last);
    result.resize(count);
    if (count)
      Check(hipMemcpyAsync(result.data(), pcm, count * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
    Wait();
    closed = piece.last;
    if (trace) {
      Mark("vocoder_all", tic);
      trace->stages["samples"] = result;
      Mark("render", begin);
    }
  }
};
struct Resident final : DeviceModel {
  Weights weights;
  NativeNoise defaults{0};
  explicit Resident(const Token2Wav& model) : weights(model) {}
  std::unique_ptr<DeviceStream> Start(unsigned seed) const override {
    return std::make_unique<Turn>(weights, defaults, seed);
  }
};
}  // namespace

std::shared_ptr<DeviceModel> Upload(const Token2Wav& model) {
  return std::make_shared<Resident>(model);
}
}  // namespace superroc::models::minicpmo::speech::sound
