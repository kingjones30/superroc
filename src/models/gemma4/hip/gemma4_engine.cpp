// gemma4_engine.cpp — the gemma4 GPU engine (see gemma4_engine.hpp).
//
// Op order per block is reference.cpp's (CPU reference forward): attn_norm,
// q/k/v projections, q/k norm + RoPE + cache write, attention, o projection,
// post_attention_norm, residual; dense GELU branch with post_ffw_norm_1;
// router (weightless norm * 1/sqrt(hidden) * gate_inp.scale, F32 product,
// softmax top-k, per-expert scale once); routed experts on pre_ffw_norm_2
// with post_ffw_norm_2; sum, post_ffw_norm, residual, layer_output_scale.

#include "src/models/gemma4/hip/gemma4_engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/gemma4/hip/gemma4_attention.hpp"
#include "src/models/gemma4/hip/gemma4_kernels.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

using core::GgmlType;

/// Ring rows of a sliding block: window + prompt chunk (CONTRACT 2.1).
constexpr std::uint32_t kRingRows = 3072;
/// The largest reduction width of the projections (full-block attn_output).
constexpr std::size_t kMaxReduction = 8192;

std::string HipError(const char* what) {
  return std::string(what) + ": " + hipGetErrorString(hipGetLastError());
}

void* DevAlloc(std::size_t bytes) {
  void* p = nullptr;
  if (hipMalloc(&p, std::max<std::size_t>(bytes, 1)) != hipSuccess) {
    return nullptr;
  }
  return p;
}

/// Copies through one pinned 64 MiB bounce buffer: a plain copy out of the
/// GGUF mapping would pin the whole file-backed range on this unified-memory
/// machine.
bool DevCopy(void* d, const void* s, std::size_t n) {
  constexpr std::size_t kChunk = std::size_t{64} << 20;
  static void* bounce = nullptr;
  if (bounce == nullptr &&
      hipHostMalloc(&bounce, kChunk, hipHostMallocDefault) != hipSuccess) {
    bounce = nullptr;
    return hipMemcpy(d, s, n, hipMemcpyHostToDevice) == hipSuccess;
  }
  auto* dst = static_cast<std::uint8_t*>(d);
  const auto* src = static_cast<const std::uint8_t*>(s);
  for (std::size_t off = 0; off < n; off += kChunk) {
    const std::size_t c = std::min(kChunk, n - off);
    std::memcpy(bounce, src + off, c);
    if (hipMemcpy(dst + off, bounce, c, hipMemcpyHostToDevice) != hipSuccess) {
      return false;
    }
  }
  return true;
}

struct DevTensor {
  void* p{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{0};
  std::uint64_t experts{1};
};

struct DevLayer {
  bool full{false};
  std::uint32_t head_dim{0};
  std::uint32_t kv_heads{0};
  DevTensor q, k, v, o, gate, up, down, gate_inp, gate_up_exps, down_exps;
  float* attn_norm{nullptr};
  float* q_norm{nullptr};
  float* k_norm{nullptr};
  float* post_attention_norm{nullptr};
  float* ffn_norm{nullptr};
  float* post_ffw_norm{nullptr};
  float* pre_ffw_norm_2{nullptr};
  float* post_ffw_norm_1{nullptr};
  float* post_ffw_norm_2{nullptr};
  float* gate_inp_scale{nullptr};
  float* down_exps_scale{nullptr};
  float* layer_output_scale{nullptr};
};

Gemma4WeightType KernelType(GgmlType t) {
  switch (t) {
    case GgmlType::kQ4_0_ROCMFP4:
      return Gemma4WeightType::kQ4_0Rocmfp4;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return Gemma4WeightType::kQ4_0Rocmfp4Fast;
    default:
      return Gemma4WeightType::kQ8_0;
  }
}

}  // namespace

struct Engine::Impl {
  std::unique_ptr<core::GgufReader> reader;
  Config config;
  EngineOptions options;
  std::vector<void*> allocations;
  std::size_t weight_bytes{0};
  std::size_t state_bytes{0};

  DevTensor embd;
  float* output_norm{nullptr};
  float* rope_factors{nullptr};
  std::vector<DevLayer> layers;

  // State: rings of sliding blocks, V-hat planes of full blocks.
  std::vector<Gemma4RingView> rings;        // indexed by block (empty if full)
  std::vector<Gemma4FullPlaneView> planes;  // indexed by block (empty if not)
  std::uint32_t position{0};

  // Scratch (one row).
  float *x{}, *h{}, *q{}, *k{}, *v{}, *attn{}, *o{}, *attn_out{}, *m{},
      *dense{}, *router_in{}, *router_logits{}, *route_w{}, *moe_in{}, *moe{},
      *f{}, *logits{};
  std::int32_t* route_ids{nullptr};
  void* attn_scratch{nullptr};
  std::size_t attn_scratch_bytes{0};
  hipStream_t stream{nullptr};
  EngineTrace trace;

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    for (void* p : allocations) {
      (void)hipFree(p);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  template<typename T>
  T* Alloc(std::size_t count, std::size_t* counter) {
    void* p = DevAlloc(count * sizeof(T));
    if (p != nullptr) {
      allocations.push_back(p);
      *counter += count * sizeof(T);
    }
    return static_cast<T*>(p);
  }

  bool Upload(const TensorRef& t, DevTensor* out, std::string* error) {
    out->cols = t.cols;
    out->rows = t.rows;
    out->experts = t.experts;
    if (t.type == GgmlType::kQ8_0_ROCMFPX) {
      // Repacked to Q8_0 (34-byte blocks): the GEMV and expert kernels read
      // Q8_0; the values are equal (CPU reference check, phase 1).
      const std::size_t blocks = t.ElementCount() / 32;
      const std::size_t bytes = blocks * 34;
      auto* dst = static_cast<std::uint8_t*>(DevAlloc(bytes));
      if (dst == nullptr) {
        *error = "device allocation failed for " + std::string(t.name);
        return false;
      }
      allocations.push_back(dst);
      weight_bytes += bytes;
      constexpr std::size_t kBlocksPerChunk = std::size_t{1} << 20;
      std::vector<std::uint8_t> host(kBlocksPerChunk * 34);
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      for (std::size_t b = 0; b < blocks; b += kBlocksPerChunk) {
        const std::size_t nb = std::min(kBlocksPerChunk, blocks - b);
        quant::RepackQ8_0_ROCMFPXToQ8_0(src + b * 33, host.data(), nb);
        if (!DevCopy(dst + b * 34, host.data(), nb * 34)) {
          *error = HipError("upload");
          return false;
        }
      }
      out->p = dst;
      out->type = GgmlType::kQ8_0;
      return true;
    }
    const std::size_t bytes = t.SizeBytes();
    void* dst = DevAlloc(bytes);
    if (dst == nullptr) {
      *error = "device allocation failed for " + std::string(t.name);
      return false;
    }
    allocations.push_back(dst);
    weight_bytes += bytes;
    if (!DevCopy(dst, t.data, bytes)) {
      *error = HipError("upload");
      return false;
    }
    out->p = dst;
    out->type = t.type;
    return true;
  }

  bool UploadVec(const VectorRef& v, float** out, std::string* error) {
    DevTensor t;
    if (!Upload(v.tensor, &t, error)) {
      return false;
    }
    *out = static_cast<float*>(t.p);
    return true;
  }

  /// Set when a traced copy failed: the step then fails instead of handing
  /// stale bytes to the trace.
  bool trace_failed{false};

  void Emit(std::int32_t block, const char* name, const float* dev,
            std::size_t width) {
    if (!trace) {
      return;
    }
    std::vector<float> host(width);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(host.data(), dev, width * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      trace_failed = true;
      return;
    }
    trace(block, name, host.data(), width, 1);
  }

  /// The routed expert ids, traced as floats (the CPU reference does too).
  void EmitIds(std::int32_t block, const std::int32_t* dev, std::size_t n) {
    if (!trace) {
      return;
    }
    std::vector<std::int32_t> ids(n);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(ids.data(), dev, n * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      trace_failed = true;
      return;
    }
    std::vector<float> as_float(ids.begin(), ids.end());
    trace(block, "ffn_moe_ids", as_float.data(), n, 1);
  }

  bool Check(Gemma4Status s, const char* what, std::string* error) {
    if (s == Gemma4Status::kOk) {
      return true;
    }
    if (error != nullptr) {
      *error = std::string(what) + (s == Gemma4Status::kNotImplemented
                                        ? ": not implemented yet"
                                        : ": launch failed");
    }
    return false;
  }

  void Gemv(const DevTensor& t, const float* xin, float* y) {
    superroc::hip::LaunchGEMV(t.p, t.type, xin, y, t.rows, t.cols, stream);
  }

  /// One block for the row at position `pos`; x holds the block input and
  /// receives its output.
  bool Block(std::uint32_t il, std::uint32_t pos, std::string* error) {
    const DevLayer& l = layers[il];
    const auto b = static_cast<std::int32_t>(il);
    const std::size_t H = config.hidden_size;
    const std::size_t nq = config.num_heads;
    const std::size_t d = l.head_dim;
    const float eps = config.rms_eps;

    superroc::hip::LaunchRMSNorm(x, l.attn_norm, h, H, eps, stream);
    Emit(b, "attn_norm", h, H);
    Gemv(l.q, h, q);
    Gemv(l.k, h, k);
    Emit(b, "Qcur", q, nq * d);
    Emit(b, "Kcur", k, l.kv_heads * d);
    if (l.full) {
      const Gemma4RopeParams rope{config.rope_freq_base, rope_factors,
                                  static_cast<std::uint32_t>(d)};
      if (!Check(Gemma4QkNormRopeWriteFull(q, k, l.q_norm, eps, rope, pos, 1,
                                           static_cast<std::uint32_t>(nq),
                                           planes[il], stream),
                 "Gemma4QkNormRopeWriteFull", error)) {
        return false;
      }
      Emit(b, "Qcur_pos", q, nq * d);
      Emit(b, "Vcur_normed", k, l.kv_heads * d);
      if (!Check(Gemma4AttnFullDecode(q, planes[il], l.k_norm, rope, pos,
                                      static_cast<std::uint32_t>(nq), attn,
                                      attn_scratch, attn_scratch_bytes, stream),
                 "Gemma4AttnFullDecode", error)) {
        return false;
      }
    } else {
      Gemv(l.v, h, v);
      const Gemma4RopeParams rope{config.rope_freq_base_swa, nullptr,
                                  static_cast<std::uint32_t>(d)};
      if (!Check(Gemma4QkNormRopeWriteSliding(
                     q, k, v, l.q_norm, l.k_norm, eps, rope, pos, 1,
                     static_cast<std::uint32_t>(nq), rings[il], stream),
                 "Gemma4QkNormRopeWriteSliding", error)) {
        return false;
      }
      Emit(b, "Qcur_pos", q, nq * d);
      Emit(b, "Kcur_pos", k, l.kv_heads * d);
      Emit(b, "Vcur_normed", v, l.kv_heads * d);
      if (!Check(Gemma4AttnSlidingDecode(
                     q, rings[il], pos, static_cast<std::uint32_t>(nq), attn,
                     attn_scratch, attn_scratch_bytes, stream),
                 "Gemma4AttnSlidingDecode", error)) {
        return false;
      }
    }
    Emit(b, "kqv_out", attn, nq * d);
    Gemv(l.o, attn, o);
    // Norms never run in place: out != x keeps the shared kernel's
    // restrict-qualified pointers honest.
    superroc::hip::LaunchRMSNorm(o, l.post_attention_norm, h, H, eps, stream);
    Emit(b, "attn_post_norm", h, H);
    superroc::hip::LaunchResidualAdd(h, x, attn_out, H, stream);
    Emit(b, "attn_out", attn_out, H);

    // Dense GELU branch.
    superroc::hip::LaunchRMSNorm(attn_out, l.ffn_norm, m, H, eps, stream);
    Emit(b, "ffn_norm_1", m, H);
    if (!Check(Gemma4DenseGeluDecode(
                   KernelType(l.gate.type), l.gate.p, l.up.p, l.down.p, m,
                   static_cast<std::uint32_t>(H),
                   static_cast<std::uint32_t>(config.feed_forward_length),
                   dense, stream),
               "Gemma4DenseGeluDecode", error)) {
      return false;
    }
    superroc::hip::LaunchRMSNorm(dense, l.post_ffw_norm_1, m, H, eps, stream);
    Emit(b, "ffn_mlp", m, H);

    // Router and routed experts.
    const std::size_t E = config.expert_count;
    const std::size_t K = config.expert_used_count;
    if (!Check(Gemma4RouterInput(attn_out, l.gate_inp_scale,
                                 1.0F / std::sqrt(static_cast<float>(H)), eps,
                                 H, 1, router_in, stream),
               "Gemma4RouterInput", error)) {
      return false;
    }
    Gemv(l.gate_inp, router_in, router_logits);
    Emit(b, "ffn_moe_logits", router_logits, E);
    if (!Check(Gemma4RouteRows(router_logits, l.down_exps_scale, 1,
                               static_cast<std::uint32_t>(E),
                               static_cast<std::uint32_t>(K), route_ids,
                               route_w, stream),
               "Gemma4RouteRows", error)) {
      return false;
    }
    Emit(b, "ffn_moe_weights_norm", route_w, K);
    EmitIds(b, route_ids, K);
    superroc::hip::LaunchRMSNorm(attn_out, l.pre_ffw_norm_2, moe_in, H, eps,
                                 stream);
    Emit(b, "ffn_norm_2", moe_in, H);
    if (!Check(
            Gemma4ExpertGeluDecode(
                KernelType(l.gate_up_exps.type), l.gate_up_exps.p,
                l.down_exps.p, moe_in, route_ids, route_w,
                static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(E),
                static_cast<std::uint32_t>(H),
                static_cast<std::uint32_t>(config.expert_feed_forward_length),
                moe, stream),
            "Gemma4ExpertGeluDecode", error)) {
      return false;
    }
    Emit(b, "ffn_moe_out", moe, H);
    superroc::hip::LaunchRMSNorm(moe, l.post_ffw_norm_2, moe_in, H, eps,
                                 stream);
    Emit(b, "ffn_moe", moe_in, H);
    superroc::hip::LaunchResidualAdd(m, moe_in, f, H, stream);
    Emit(b, "ffn_moe_combined", f, H);
    superroc::hip::LaunchRMSNorm(f, l.post_ffw_norm, h, H, eps, stream);
    Emit(b, "ffn_post_norm", h, H);
    if (!Check(Gemma4AddScale(h, attn_out, l.layer_output_scale, H, x, stream),
               "Gemma4AddScale", error)) {
      return false;
    }
    Emit(b, "l_out", x, H);
    if (trace_failed) {
      trace_failed = false;
      if (error != nullptr) {
        *error = "a traced copy failed";
      }
      return false;
    }
    if (hipGetLastError() != hipSuccess) {
      if (error != nullptr) {
        *error = HipError("block launch");
      }
      return false;
    }
    return true;
  }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

const Config& Engine::config() const noexcept {
  return impl_->config;
}
std::size_t Engine::WeightBytes() const noexcept {
  return impl_->weight_bytes;
}
std::size_t Engine::StateBytes() const noexcept {
  return impl_->state_bytes;
}
void Engine::Reset() noexcept {
  impl_->position = 0;
}
std::uint32_t Engine::Position() const noexcept {
  return impl_->position;
}
void Engine::SetTrace(EngineTrace trace) {
  impl_->trace = std::move(trace);
}

bool Engine::Rollback(std::uint32_t r) noexcept {
  if (r > impl_->position || r > 2048) {
    return false;
  }
  impl_->position -= r;
  return true;
}

namespace {

constexpr std::uint32_t kSnapshotMagic = 0x53533447U;  // "G4SS"
constexpr std::uint32_t kLayoutL1 = 1;

/// CONTRACT section 3: {magic, layout, P, ring_rows, window}, then every
/// sliding block (block order) K rows then V rows, then every full block's
/// V-hat rows.
struct SnapshotHeader {
  std::uint32_t magic;
  std::uint32_t layout;
  std::uint32_t position;
  std::uint32_t ring_rows;
  std::uint32_t window;
};

std::size_t SnapshotBytes(const Config& c, std::uint32_t P) {
  const std::uint32_t first =
      P + 1 > c.sliding_window ? P + 1 - c.sliding_window : 0;
  std::size_t bytes = sizeof(SnapshotHeader);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
    bytes += c.IsFull(b) ? row * P : 2 * row * (P - first);
  }
  return bytes;
}

/// Copies `count` consecutive positions starting at `first` between a ring
/// (rows `ring_rows`, `row_bytes` each) and a host buffer, in position order;
/// the ring range wraps at most once.
bool RingCopy(std::uint8_t* ring, std::uint8_t* host, std::uint32_t first,
              std::uint32_t count, std::uint32_t ring_rows,
              std::size_t row_bytes, bool to_host) {
  std::uint32_t done = 0;
  while (done < count) {
    const std::uint32_t row = (first + done) % ring_rows;
    const std::uint32_t run = std::min(count - done, ring_rows - row);
    std::uint8_t* dev = ring + static_cast<std::size_t>(row) * row_bytes;
    std::uint8_t* h = host + static_cast<std::size_t>(done) * row_bytes;
    const std::size_t bytes = static_cast<std::size_t>(run) * row_bytes;
    const hipError_t rc = to_host
                              ? hipMemcpy(h, dev, bytes, hipMemcpyDeviceToHost)
                              : hipMemcpy(dev, h, bytes, hipMemcpyHostToDevice);
    if (rc != hipSuccess) {
      return false;
    }
    done += run;
  }
  return true;
}

}  // namespace

bool Engine::SaveSnapshot(std::vector<std::uint8_t>& out,
                          std::string* error_msg) const {
  const Impl& e = *impl_;
  const Config& c = e.config;
  (void)hipStreamSynchronize(e.stream);
  const std::uint32_t P = e.position;
  const std::uint32_t first =
      P + 1 > c.sliding_window ? P + 1 - c.sliding_window : 0;
  out.assign(SnapshotBytes(c, P), 0);
  const SnapshotHeader hdr{kSnapshotMagic, kLayoutL1, P, kRingRows,
                           c.sliding_window};
  std::memcpy(out.data(), &hdr, sizeof(hdr));
  std::uint8_t* cur = out.data() + sizeof(hdr);
  for (const bool full_pass : {false, true}) {
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsFull(b) != full_pass) {
        continue;
      }
      const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
      if (full_pass) {
        if (P > 0 && hipMemcpy(cur, e.planes[b].vhat, row * P,
                               hipMemcpyDeviceToHost) != hipSuccess) {
          if (error_msg != nullptr) {
            *error_msg = HipError("snapshot");
          }
          return false;
        }
        cur += row * P;
        continue;
      }
      const Gemma4RingView& r = e.rings[b];
      for (std::uint16_t* plane : {r.k, r.v}) {
        if (!RingCopy(reinterpret_cast<std::uint8_t*>(plane), cur, first,
                      P - first, r.rows, row, true)) {
          if (error_msg != nullptr) {
            *error_msg = HipError("snapshot");
          }
          return false;
        }
        cur += row * (P - first);
      }
    }
  }
  return true;
}

bool Engine::RestoreSnapshot(const std::vector<std::uint8_t>& in,
                             std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  auto fail = [&](const char* why) {
    if (error_msg != nullptr) {
      *error_msg = why;
    }
    return false;
  };
  SnapshotHeader hdr{};
  if (in.size() < sizeof(hdr)) {
    return fail("snapshot too short");
  }
  std::memcpy(&hdr, in.data(), sizeof(hdr));
  if (hdr.magic != kSnapshotMagic || hdr.layout != kLayoutL1) {
    return fail("snapshot of another layout");
  }
  if (hdr.window != c.sliding_window) {
    return fail("snapshot of another model geometry");
  }
  if (hdr.position > e.options.max_context) {
    return fail("snapshot does not fit this session");
  }
  if (kRingRows < c.sliding_window + 2048) {
    return fail("ring too small for the restored session");
  }
  const std::uint32_t P = hdr.position;
  if (in.size() != SnapshotBytes(c, P)) {
    return fail("snapshot size does not match its header");
  }
  const std::uint32_t first =
      P + 1 > c.sliding_window ? P + 1 - c.sliding_window : 0;
  std::vector<std::uint8_t> copy(in.begin() + sizeof(hdr), in.end());
  std::uint8_t* cur = copy.data();
  (void)hipStreamSynchronize(e.stream);
  e.position = 0;  // an interrupted restore leaves an empty session
  for (const bool full_pass : {false, true}) {
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsFull(b) != full_pass) {
        continue;
      }
      const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
      if (full_pass) {
        if (P > 0 && hipMemcpy(e.planes[b].vhat, cur, row * P,
                               hipMemcpyHostToDevice) != hipSuccess) {
          return fail("snapshot upload failed");
        }
        cur += row * P;
        continue;
      }
      const Gemma4RingView& r = e.rings[b];
      for (std::uint16_t* plane : {r.k, r.v}) {
        if (!RingCopy(reinterpret_cast<std::uint8_t*>(plane), cur, first,
                      P - first, r.rows, row, false)) {
          return fail("snapshot upload failed");
        }
        cur += row * (P - first);
      }
    }
  }
  e.position = P;
  return true;
}

std::unique_ptr<Engine> Engine::Load(const std::string& path,
                                     const EngineOptions& options,
                                     std::string* error_msg) {
  std::string error;
  auto fail = [&](std::string why) -> std::unique_ptr<Engine> {
    if (error_msg != nullptr) {
      *error_msg = std::move(why);
    }
    return nullptr;
  };
  auto impl = std::make_unique<Impl>();
  impl->options = options;
  impl->reader = core::GgufReader::OpenFile(
      path, &error, core::GgufReader::FileRole::kMetadata);
  if (!impl->reader) {
    return fail("open: " + error);
  }
  auto config = Config::FromGguf(*impl->reader, &error);
  if (!config) {
    return fail("config: " + error);
  }
  impl->config = *config;
  auto weights = Weights::Bind(*impl->reader, *config, &error);
  if (!weights) {
    return fail("bind: " + error);
  }
  for (const auto& l : weights->layers) {
    for (const TensorRef* t :
         {&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_output, &l.ffn_gate,
          &l.ffn_up, &l.ffn_down, &l.ffn_gate_up_exps, &l.ffn_down_exps}) {
      if (!t->empty() && t->type != GgmlType::kQ4_0_ROCMFP4 &&
          t->type != GgmlType::kQ4_0_ROCMFP4_FAST &&
          t->type != GgmlType::kQ8_0_ROCMFPX && t->type != GgmlType::kQ8_0) {
        return fail(std::string(t->name) +
                    ": storage type not served by the GPU path");
      }
    }
  }
  // One storage type per operator group (the kernels take one type), and the
  // embedding / router types the shared kernels serve.
  if (weights->token_embd.type != GgmlType::kQ6_K &&
      weights->token_embd.type != GgmlType::kQ8_0) {
    return fail("token_embd: storage type not served by the GPU path");
  }
  for (const auto& l : weights->layers) {
    if (l.ffn_gate.type != l.ffn_up.type ||
        l.ffn_gate.type != l.ffn_down.type ||
        l.ffn_gate_up_exps.type != l.ffn_down_exps.type ||
        l.ffn_gate_inp.type != GgmlType::kF32) {
      return fail(std::string(l.ffn_gate.name) +
                  ": mixed storage types in one operator group");
    }
  }
  if (hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking) !=
      hipSuccess) {
    return fail(HipError("stream"));
  }
  Impl& e = *impl;
  if (!e.Upload(weights->token_embd, &e.embd, &error) ||
      !e.UploadVec(weights->output_norm, &e.output_norm, &error) ||
      !e.UploadVec(weights->rope_freqs, &e.rope_factors, &error)) {
    return fail(error);
  }
  e.layers.resize(config->block_count);
  for (std::uint32_t i = 0; i < config->block_count; ++i) {
    const LayerWeights& w = weights->layers[i];
    DevLayer& d = e.layers[i];
    d.full = config->IsFull(i);
    d.head_dim = config->HeadDim(i);
    d.kv_heads = config->HeadCountKv(i);
    bool ok = e.Upload(w.attn_q, &d.q, &error) &&
              e.Upload(w.attn_k, &d.k, &error) &&
              (d.full || e.Upload(w.attn_v, &d.v, &error)) &&
              e.Upload(w.attn_output, &d.o, &error) &&
              e.Upload(w.ffn_gate, &d.gate, &error) &&
              e.Upload(w.ffn_up, &d.up, &error) &&
              e.Upload(w.ffn_down, &d.down, &error) &&
              e.Upload(w.ffn_gate_inp, &d.gate_inp, &error) &&
              e.Upload(w.ffn_gate_up_exps, &d.gate_up_exps, &error) &&
              e.Upload(w.ffn_down_exps, &d.down_exps, &error);
    ok = ok && e.UploadVec(w.attn_norm, &d.attn_norm, &error) &&
         e.UploadVec(w.attn_q_norm, &d.q_norm, &error) &&
         e.UploadVec(w.attn_k_norm, &d.k_norm, &error) &&
         e.UploadVec(w.post_attention_norm, &d.post_attention_norm, &error) &&
         e.UploadVec(w.ffn_norm, &d.ffn_norm, &error) &&
         e.UploadVec(w.post_ffw_norm, &d.post_ffw_norm, &error) &&
         e.UploadVec(w.pre_ffw_norm_2, &d.pre_ffw_norm_2, &error) &&
         e.UploadVec(w.post_ffw_norm_1, &d.post_ffw_norm_1, &error) &&
         e.UploadVec(w.post_ffw_norm_2, &d.post_ffw_norm_2, &error) &&
         e.UploadVec(w.ffn_gate_inp_scale, &d.gate_inp_scale, &error) &&
         e.UploadVec(w.ffn_down_exps_scale, &d.down_exps_scale, &error) &&
         e.UploadVec(w.layer_output_scale, &d.layer_output_scale, &error);
    if (!ok) {
      return fail(error);
    }
  }
  // The weights stay on the device; the mapping is no longer read.
  if (!superroc::hip::WarmupRocmFp4Slots(kMaxReduction, e.stream)) {
    return fail("FP4 GEMV warm-up for K = 8192 failed");
  }

  // Session state, sized for max_context at creation (fails closed).
  const std::uint32_t ctx = options.max_context;
  if (ctx == 0 || ctx > config->context_length) {
    return fail("max_context out of range");
  }
  e.rings.resize(config->block_count);
  e.planes.resize(config->block_count);
  for (std::uint32_t i = 0; i < config->block_count; ++i) {
    const std::size_t row =
        static_cast<std::size_t>(config->HeadCountKv(i)) * config->HeadDim(i);
    if (config->IsFull(i)) {
      Gemma4FullPlaneView& p = e.planes[i];
      p.vhat = e.Alloc<std::uint16_t>(static_cast<std::size_t>(ctx) * row,
                                      &e.state_bytes);
      p.capacity = ctx;
      p.kv_heads = config->HeadCountKv(i);
      p.head_dim = config->HeadDim(i);
      if (p.vhat == nullptr) {
        return fail("state allocation failed (full plane)");
      }
    } else {
      Gemma4RingView& r = e.rings[i];
      r.k = e.Alloc<std::uint16_t>(kRingRows * row, &e.state_bytes);
      r.v = e.Alloc<std::uint16_t>(kRingRows * row, &e.state_bytes);
      r.rows = kRingRows;
      r.kv_heads = config->HeadCountKv(i);
      r.head_dim = config->HeadDim(i);
      r.window = config->sliding_window;
      if (r.k == nullptr || r.v == nullptr) {
        return fail("state allocation failed (ring)");
      }
    }
  }
  const std::size_t H = config->hidden_size;
  const std::size_t qw = static_cast<std::size_t>(config->num_heads) * 512;
  std::size_t* sb = &e.state_bytes;
  e.x = e.Alloc<float>(H, sb);
  e.h = e.Alloc<float>(H, sb);
  e.q = e.Alloc<float>(qw, sb);
  e.k = e.Alloc<float>(qw, sb);
  e.v = e.Alloc<float>(qw, sb);
  e.attn = e.Alloc<float>(qw, sb);
  e.o = e.Alloc<float>(H, sb);
  e.attn_out = e.Alloc<float>(H, sb);
  e.m = e.Alloc<float>(H, sb);
  e.dense = e.Alloc<float>(H, sb);
  e.router_in = e.Alloc<float>(H, sb);
  e.router_logits = e.Alloc<float>(config->expert_count, sb);
  e.route_w = e.Alloc<float>(config->expert_used_count, sb);
  e.route_ids = e.Alloc<std::int32_t>(config->expert_used_count, sb);
  e.moe_in = e.Alloc<float>(H, sb);
  e.moe = e.Alloc<float>(H, sb);
  e.f = e.Alloc<float>(H, sb);
  e.logits = e.Alloc<float>(config->vocab_size, sb);
  e.attn_scratch_bytes = Gemma4AttnDecodeScratchBytes(ctx, config->num_heads);
  e.attn_scratch =
      e.Alloc<std::uint8_t>(std::max<std::size_t>(e.attn_scratch_bytes, 1), sb);
  for (const void* p :
       {static_cast<const void*>(e.x), static_cast<const void*>(e.h),
        static_cast<const void*>(e.q), static_cast<const void*>(e.k),
        static_cast<const void*>(e.v), static_cast<const void*>(e.attn),
        static_cast<const void*>(e.o), static_cast<const void*>(e.attn_out),
        static_cast<const void*>(e.m), static_cast<const void*>(e.dense),
        static_cast<const void*>(e.router_in),
        static_cast<const void*>(e.router_logits),
        static_cast<const void*>(e.route_w),
        static_cast<const void*>(e.route_ids),
        static_cast<const void*>(e.moe_in), static_cast<const void*>(e.moe),
        static_cast<const void*>(e.f), static_cast<const void*>(e.logits),
        static_cast<const void*>(e.attn_scratch)}) {
    if (p == nullptr) {
      return fail("scratch allocation failed");
    }
  }
  (void)hipStreamSynchronize(e.stream);
  return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

bool Engine::DecodeStep(std::int32_t token, float* logits,
                        std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "token outside the vocabulary";
    }
    return false;
  }
  if (e.position >= e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "context full";
    }
    return false;
  }
  const std::size_t H = c.hidden_size;
  superroc::hip::LaunchEmbeddingLookup(e.embd.p, e.embd.type,
                                       static_cast<std::uint32_t>(token), e.x,
                                       H, e.stream);
  if (!e.Check(Gemma4Scale(e.x, H, std::sqrt(static_cast<float>(H)), e.stream),
               "Gemma4Scale", error_msg)) {
    return false;
  }
  e.Emit(-1, "inp_scaled", e.x, H);
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    if (!e.Block(il, e.position, error_msg)) {
      return false;
    }
  }
  superroc::hip::LaunchRMSNorm(e.x, e.output_norm, e.h, H, c.rms_eps, e.stream);
  e.Emit(-1, "result_norm", e.h, H);
  e.Gemv(e.embd, e.h, e.logits);
  if (!e.Check(Gemma4Softcap(e.logits, c.vocab_size, c.final_logit_softcapping,
                             e.stream),
               "Gemma4Softcap", error_msg)) {
    return false;
  }
  if (logits != nullptr) {
    if (hipMemcpyAsync(logits, e.logits, c.vocab_size * sizeof(float),
                       hipMemcpyDeviceToHost, e.stream) != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = HipError("logits copy");
      }
      return false;
    }
  }
  if (hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = HipError("decode step");
    }
    return false;
  }
  ++e.position;
  return true;
}

bool Engine::LoadKvHistory(std::uint32_t block, std::uint32_t rows,
                           const float* k, const float* v,
                           std::string* error_msg) {
  Impl& e = *impl_;
  const Config& c = e.config;
  if (block >= c.block_count || rows > e.options.max_context ||
      (!c.IsFull(block) && rows > kRingRows)) {
    if (error_msg != nullptr) {
      *error_msg = "history out of range";
    }
    return false;
  }
  const std::size_t width =
      static_cast<std::size_t>(c.HeadCountKv(block)) * c.HeadDim(block);
  std::vector<std::uint16_t> half(static_cast<std::size_t>(rows) * width);
  const auto to_half = [&](const float* src) {
    for (std::size_t i = 0; i < half.size(); ++i) {
      half[i] = quant::FloatToFp16(src[i]);
    }
  };
  (void)hipStreamSynchronize(e.stream);
  const std::size_t row_bytes = width * sizeof(std::uint16_t);
  bool ok = true;
  if (c.IsFull(block)) {
    to_half(v);  // V-hat; K is formed from it on read
    ok = hipMemcpy(e.planes[block].vhat, half.data(), rows * row_bytes,
                   hipMemcpyHostToDevice) == hipSuccess;
  } else {
    const Gemma4RingView& r = e.rings[block];
    to_half(k);
    ok = RingCopy(reinterpret_cast<std::uint8_t*>(r.k),
                  reinterpret_cast<std::uint8_t*>(half.data()), 0, rows, r.rows,
                  row_bytes, false);
    to_half(v);
    ok = ok && RingCopy(reinterpret_cast<std::uint8_t*>(r.v),
                        reinterpret_cast<std::uint8_t*>(half.data()), 0, rows,
                        r.rows, row_bytes, false);
  }
  if (!ok && error_msg != nullptr) {
    *error_msg = HipError("history upload");
  }
  return ok;
}

bool Engine::RunBlock(std::uint32_t block, std::uint32_t pos,
                      const float* input_row, float* output_row,
                      std::string* error_msg) {
  Impl& e = *impl_;
  const std::size_t H = e.config.hidden_size;
  if (block >= e.config.block_count || pos >= e.options.max_context) {
    if (error_msg != nullptr) {
      *error_msg = "block or position out of range";
    }
    return false;
  }
  if (hipMemcpyAsync(e.x, input_row, H * sizeof(float), hipMemcpyHostToDevice,
                     e.stream) != hipSuccess ||
      !e.Block(block, pos, error_msg) ||
      hipMemcpyAsync(output_row, e.x, H * sizeof(float), hipMemcpyDeviceToHost,
                     e.stream) != hipSuccess ||
      hipStreamSynchronize(e.stream) != hipSuccess) {
    if (error_msg != nullptr && error_msg->empty()) {
      *error_msg = HipError("block");
    }
    return false;
  }
  return true;
}

}  // namespace superroc::models::gemma4::gpu
