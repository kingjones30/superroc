#include <cstdio>
// engine.cpp — device-resident weights and per-sequence state. See engine.hpp.
//
// Load: the file is memory-mapped, parsed and bound by the package's config
// and weight code (the same validation the float32 reference runs), the
// geometry the device kernels are written for is checked, and every tensor is
// copied once into one device arena in its stored form. The host mapping is
// released when Init returns; the descriptors keep their shapes and their
// names, and their data pointers are the device addresses.
//
// State: one arena of device buffers per sequence — streams, f16 attention
// and indexer rows, convolution history and delta state — plus the two
// position counters. Nothing is allocated per token.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/local_vram.hpp"
#include "src/core/host_memory.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/stock_experts.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/unified_memory.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/nemochonk/kernels/rocm/decode.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa_prefill.hpp"
#include "src/models/nemochonk/kernels/rocm/gdp.hpp"
#include "src/models/nemochonk/kernels/rocm/gemv.hpp"
#include "src/models/nemochonk/kernels/rocm/glue.hpp"
#include "src/models/nemochonk/kernels/rocm/hc.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "src/models/nemochonk/kernels/rocm/moe_prefill.hpp"
#include "src/models/nemochonk/vision/device_input.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/gate_npu.hpp"
#include "src/npu/weight_rows.hpp"

namespace superroc::models::nemochonk {
namespace {

using core::GgmlType;
using core::GgufReader;

/// Every device buffer starts on this boundary. The kernel tiles read whole
/// 16-byte vectors, so a tensor may read a few bytes past its own end.
constexpr std::size_t kPad = 64;

/// Prompt passes above this many tokens take the tiled prefill kernels; the
/// per-token kernels stay for decode and for short batches, where the tiling
/// has no work to share.
constexpr std::uint32_t kPrefillTokens = 8;

[[nodiscard]] std::size_t AlignUp(std::size_t n) noexcept {
  return (n + kPad - 1) / kPad * kPad;
}

[[nodiscard]] rocm::NcGemvMatrix NcGemvMatrixFor(const TensorRef& t,
                                                 const float* x, float* y) {
  rocm::NcGemvMatrix m{};
  m.weights = t.data;
  m.x = x;
  m.y = y;
  m.rows = t.rows;
  m.cols = t.cols;
  m.type = t.type;
  return m;
}

bool FourRows(unsigned n) {
  static const bool on = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_VERIFY4");
    return flag && std::string_view(flag) == "1";
  }();
  return n == 4 && on;
}

// Three-row verification has its own switch, independent of the two-row
// switches. Call only during capture, where each input is a full F32 row.
[[nodiscard]] bool GroupVerifyProjections(unsigned tokens, bool pair_enabled) {
  if (tokens != 3)
    return (tokens == 2 && pair_enabled) || FourRows(tokens);
  static const bool enabled = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_VERIFY3");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}

std::string HipError(const char* what) {
  return std::string(what) + ": " + hipGetErrorString(hipGetLastError());
}

void* DevAlloc(std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) {
    return nullptr;
  }
  return p;
}

/// Copies host memory to the device through one pinned 64 MiB bounce buffer:
/// a plain copy out of a large file mapping makes HIP pin tens of GiB of
/// file-backed pages, which stalls the load on a unified-memory box.
bool DevCopy(void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0) {
    return true;
  }
  constexpr std::size_t kChunk = std::size_t{64} << 20;
  static void* bounce = nullptr;
  static bool bounce_failed = false;
  if (bounce == nullptr && !bounce_failed) {
    if (hipHostMalloc(&bounce, kChunk, hipHostMallocDefault) != hipSuccess) {
      bounce = nullptr;
      bounce_failed = true;
    }
  }
  if (bounce == nullptr) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
  }
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  for (std::size_t off = 0; off < bytes; off += kChunk) {
    const std::size_t n = (bytes - off) < kChunk ? (bytes - off) : kChunk;
    std::memcpy(bounce, in + off, n);
    if (hipMemcpy(out + off, bounce, n, hipMemcpyHostToDevice) != hipSuccess) {
      return false;
    }
  }
  return true;
}

/// The weight arena: every tensor's device bytes, freed together.
struct WeightArena {
  std::vector<void*> owned;
  std::size_t bytes{0};

  void* Add(std::size_t bytes_in) {
    void* p = DevAlloc(bytes_in + kPad);
    if (p == nullptr) {
      return nullptr;
    }
    owned.push_back(p);
    bytes += bytes_in;
    return p;
  }

  ~WeightArena() {
    for (void* p : owned) {
      (void)hipFree(p);
    }
  }
};

/// Visits every TensorRef the binding filled: the trunk tensors and, per
/// block, the stream selectors, the mixer and the feed-forward tensors. Empty
/// fields (the ones a block's kind does not have) are skipped.
template<typename F>
void ForEachBoundTensor(Weights& w, F&& fn) {
  auto one = [&fn](TensorRef& t) {
    if (!t.empty()) {
      fn(t);
    }
  };
  one(w.token_embd);
  one(w.output);
  one(w.output_norm.tensor);
  one(w.hc_head_read.tensor);
  for (LayerWeights& l : w.layers) {
    one(l.attn_norm.tensor);
    one(l.attn_hc.read.tensor);
    one(l.attn_hc.write.tensor);
    one(l.attn_hc.mix);
    one(l.gdp.attn_q);
    one(l.gdp.attn_k);
    one(l.gdp.attn_v);
    one(l.gdp.ssm_conv1d);
    one(l.gdp.ssm_a.tensor);
    one(l.gdp.ssm_dt.tensor);
    one(l.gdp.ssm_alpha);
    one(l.gdp.ssm_beta);
    one(l.gdp.attn_gate);
    one(l.gdp.attn_output);
    one(l.gdp.ssm_norm.tensor);
    one(l.dsa.attn_q);
    one(l.dsa.attn_k);
    one(l.dsa.attn_v);
    one(l.dsa.attn_output);
    one(l.dsa.indexer_attn_k);
    one(l.dsa.indexer_attn_q_b);
    one(l.dsa.indexer_proj);
    one(l.dsa.indexer_q_norm.tensor);
    one(l.dsa.indexer_q_norm_bias.tensor);
    one(l.dsa.indexer_k_norm.tensor);
    one(l.dsa.indexer_k_norm_bias.tensor);
    one(l.ffn_hc.read.tensor);
    one(l.ffn_hc.write.tensor);
    one(l.ffn_hc.mix);
    one(l.hc_moe_read.tensor);
    one(l.mlp.ffn_norm.tensor);
    one(l.mlp.ffn_pre_exp_norm.tensor);
    one(l.mlp.ffn_up);
    one(l.mlp.ffn_down);
    one(l.mlp.ffn_up_exps);
    one(l.mlp.ffn_down_exps);
    one(l.mlp.ffn_up_shexp);
    one(l.mlp.ffn_down_shexp);
    one(l.mlp.ffn_gate_inp);
    one(l.mlp.exp_probs_b.tensor);
    one(l.mlp.ffn_latent_down);
    one(l.mlp.ffn_latent_up);
    one(l.mlp.ffn_routed_norm.tensor);
    one(l.nextn_enorm.tensor);
    one(l.nextn_hnorm.tensor);
    one(l.nextn_shared_head_norm.tensor);
    one(l.nextn_eh_proj);
  }
}

/// The geometry the kernels fix. A mismatch is refused at load: the kernels
/// would read the wrong rows rather than fail.
std::string GeometryProblem(const NemoChonkConfig& c, const Weights& w) {
  const auto want = [](std::uint64_t got, std::uint64_t expect,
                       const char* what) {
    return std::string(what) + ": the artifact has " + std::to_string(got) +
           ", the kernels are written for " + std::to_string(expect);
  };
  constexpr std::uint64_t kHidden = 3072;
  if (c.hidden_size != kHidden) {
    return want(c.hidden_size, kHidden, "hidden width");
  }
  if (c.hyper_connection_count != rocm::kHcStreams) {
    return want(c.hyper_connection_count, rocm::kHcStreams, "residual streams");
  }
  if (c.ssm_group_count != static_cast<std::uint64_t>(rocm::kGdpHeads)) {
    return want(c.ssm_group_count, rocm::kGdpHeads, "delta-rule heads");
  }
  if (c.ssm_state_size != static_cast<std::uint64_t>(rocm::kGdpKeyDim)) {
    return want(c.ssm_state_size, rocm::kGdpKeyDim, "delta-rule key dim");
  }
  if (c.ssm_inner_size != static_cast<std::uint64_t>(rocm::kGdpHeads) *
                              static_cast<std::uint64_t>(rocm::kGdpValueDim)) {
    return want(c.ssm_inner_size,
                static_cast<std::uint64_t>(rocm::kGdpHeads) *
                    static_cast<std::uint64_t>(rocm::kGdpValueDim),
                "delta-rule value width");
  }
  if (c.ssm_conv_kernel != static_cast<std::uint64_t>(rocm::kGdpConvTaps)) {
    return want(c.ssm_conv_kernel, rocm::kGdpConvTaps, "convolution taps");
  }
  if (c.num_heads != rocm::kDsaHeads) {
    return want(c.num_heads, rocm::kDsaHeads, "attention heads");
  }
  if (c.key_length != rocm::kDsaHeadDim ||
      c.value_length != rocm::kDsaHeadDim) {
    return want(c.key_length, rocm::kDsaHeadDim, "attention key/value width");
  }
  if (c.indexer_heads != rocm::kDsaIndexerHeads) {
    return want(c.indexer_heads, rocm::kDsaIndexerHeads, "indexer heads");
  }
  if (c.indexer_key_length != rocm::kDsaIndexerDim) {
    return want(c.indexer_key_length, rocm::kDsaIndexerDim, "indexer key dim");
  }
  if (c.indexer_top_k != rocm::kDsaTopK) {
    return want(c.indexer_top_k, rocm::kDsaTopK, "indexer top-k");
  }
  if (c.expert_count != rocm::kMoeExperts) {
    return want(c.expert_count, rocm::kMoeExperts, "expert count");
  }
  if (c.expert_used_count != rocm::kMoeTopK) {
    return want(c.expert_used_count, rocm::kMoeTopK,
                "routed experts per token");
  }
  if (c.moe_latent_size != rocm::kMoeLatent) {
    return want(c.moe_latent_size, rocm::kMoeLatent, "mixture latent width");
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.expert_feed_forward_lengths[b] != rocm::kMoeExpertHidden &&
        w.layers[b].ffn == NemoChonkFfnKind::kMoe) {
      return want(c.expert_feed_forward_lengths[b], rocm::kMoeExpertHidden,
                  "expert hidden width");
    }
  }
  if (c.expert_gating_func != 2U) {
    return want(c.expert_gating_func, 2, "expert gating function (sigmoid)");
  }
  if (!c.expert_weights_norm) {
    return "the artifact does not normalize the routed weights";
  }
  if (!(c.expert_weights_scale > 3.0F && c.expert_weights_scale < 3.3F)) {
    return "routed weight scale: the artifact has " +
           std::to_string(c.expert_weights_scale) +
           ", the kernels are written for 3.16";
  }
  // A file without an MTP block has zero prediction layers and no trailing
  // block to check; one prediction layer still needs the sparse block with
  // a mixture of experts, and anything else is refused as before.
  const bool has_mtp =
      c.nextn_predict_layers == 1 && c.trunk_block_count + 1 == c.block_count;
  if (c.nextn_predict_layers != 0 && !has_mtp) {
    return "the artifact does not carry exactly one trailing prediction block";
  }
  if (has_mtp) {
    const LayerWeights& mtp = w.layers[c.trunk_block_count];
    if (mtp.mixer != NemoChonkMixerKind::kDsa ||
        mtp.ffn != NemoChonkFfnKind::kMoe) {
      return "the trailing prediction block is not a sparse block with a "
             "mixture of experts";
    }
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const LayerWeights& l = w.layers[b];
    const std::string where = "block " + std::to_string(b);
    if (l.mixer == NemoChonkMixerKind::kGdp) {
      const GdpWeights& g = l.gdp;
      if (g.attn_q.rows != static_cast<std::uint64_t>(rocm::kGdpQWidth) ||
          g.attn_k.rows != static_cast<std::uint64_t>(rocm::kGdpKWidth) ||
          g.attn_v.rows != static_cast<std::uint64_t>(rocm::kGdpVWidth) ||
          g.attn_gate.rows != static_cast<std::uint64_t>(rocm::kGdpGateWidth) ||
          g.attn_output.cols !=
              static_cast<std::uint64_t>(rocm::kGdpGateWidth) ||
          g.ssm_conv1d.cols != static_cast<std::uint64_t>(rocm::kGdpConvTaps) ||
          g.ssm_conv1d.rows != static_cast<std::uint64_t>(rocm::kGdpChannels)) {
        return where + " has delta-rule widths the kernels are not written for";
      }
    } else {
      const DsaWeights& d = l.dsa;
      if (d.attn_q.rows !=
              static_cast<std::uint64_t>(rocm::kDsaHeads) * rocm::kDsaHeadDim ||
          d.attn_k.rows != rocm::kDsaHeadDim ||
          d.attn_v.rows != rocm::kDsaHeadDim ||
          d.attn_output.cols != d.attn_q.rows ||
          d.indexer_attn_k.rows != rocm::kDsaIndexerDim ||
          d.indexer_attn_q_b.rows !=
              static_cast<std::uint64_t>(rocm::kDsaIndexerHeads) *
                  rocm::kDsaIndexerDim ||
          d.indexer_proj.rows != rocm::kDsaIndexerHeads) {
        return where +
               " has attention or indexer widths the kernels are not "
               "written for";
      }
    }
    if (l.ffn == NemoChonkFfnKind::kMoe) {
      const FfnWeights& m = l.mlp;
      if (m.ffn_up_exps.cols != rocm::kMoeLatent ||
          m.ffn_up_exps.rows != rocm::kMoeExpertHidden ||
          m.ffn_up_exps.experts != rocm::kMoeExperts ||
          m.ffn_down_exps.cols != rocm::kMoeExpertHidden ||
          m.ffn_down_exps.rows != rocm::kMoeLatent ||
          m.ffn_down_exps.experts != rocm::kMoeExperts ||
          m.ffn_gate_inp.rows != rocm::kMoeExperts) {
        return where +
               " has mixture-of-experts widths the kernels are not "
               "written for";
      }
    }
  }
  return {};
}

/// Copies every tensor of the file into one device arena and rewrites the
/// bound descriptors to point at it. `names` owns the descriptor names; the
/// caller may release the mapped file afterwards.
bool Upload(const GgufReader& reader, WeightArena* arena, Weights* weights,
            std::deque<std::string>* names, LoadReport* report,
            std::string* error_msg) {
  const auto infos = reader.GetTensors();
  if (infos.empty()) {
    *error_msg = "the artifact has no tensors";
    return false;
  }
  std::size_t total = 0;
  std::uint64_t payload = 0;
  for (const auto& info : infos) {
    total = AlignUp(total) + info.size_bytes;
    payload += info.size_bytes;
  }
  total = AlignUp(total);
  auto* base = static_cast<std::uint8_t*>(arena->Add(total));
  if (base == nullptr) {
    *error_msg = HipError("allocating the weight arena");
    return false;
  }

  std::unordered_map<std::string_view, const void*> device;
  device.reserve(infos.size() * 2);
  std::size_t offset = 0;
  for (const auto& info : infos) {
    offset = AlignUp(offset);
    if (!DevCopy(base + offset, info.data, info.size_bytes)) {
      *error_msg = HipError("uploading a weight tensor");
      return false;
    }
    device.emplace(info.name, base + offset);
    offset += info.size_bytes;
  }

  std::uint64_t mapped = 0;
  bool every_field_found = true;
  ForEachBoundTensor(*weights, [&](TensorRef& t) {
    const auto it = device.find(t.name);
    if (it == device.end()) {
      every_field_found = false;
      return;
    }
    names->emplace_back(t.name);
    t.name = names->back();
    t.data = it->second;
    ++mapped;
  });
  if (!every_field_found) {
    *error_msg = "a bound tensor is not in the artifact's tensor table";
    return false;
  }
  if (mapped != infos.size() || mapped != weights->bound_tensors) {
    *error_msg = "the device binding covered " + std::to_string(mapped) +
                 " tensors, the artifact holds " + std::to_string(infos.size());
    return false;
  }

  report->tensors = mapped;
  report->tensor_bytes = payload;
  report->device_bytes = total;
  return true;
}

// ---- forward
// -----------------------------------------------------------------

/// The artifact's clamped squared ReLU limit: the conversion recipe fixes it,
/// no GGUF key carries it.
constexpr float kReluClamp = 16.0F;

/// From this many rows on the prompt router multiplies on the dense panels.
constexpr std::uint32_t kRouterPanelRows = 256;

/// Whether a batched projection of this type reads the half staging only.
bool ReadsHalves(GgmlType type) {
  return type == GgmlType::kQ8_0 || type == GgmlType::kQ4_0_ROCMFP4 ||
         type == GgmlType::kQ4_0_ROCMFP4_FAST ||
         type == GgmlType::kQ5_0_ROCMFP5;
}

/// Whether all six input projections of a delta-rule block do.
bool ReadsHalves(const GdpWeights& g) {
  return ReadsHalves(g.attn_q.type) && ReadsHalves(g.attn_k.type) &&
         ReadsHalves(g.attn_v.type) && ReadsHalves(g.ssm_alpha.type) &&
         ReadsHalves(g.ssm_beta.type) && ReadsHalves(g.attn_gate.type);
}

/// Whether a batched projection of this tensor may store halves instead of
/// floats (FP32 accumulation either way). Only the three batched routes the
/// delta-rule q/k/v projections take qualify; anything else stays F32.
bool HalfOutput(const TensorRef& t) {
  return t.type == GgmlType::kQ8_0 || t.type == GgmlType::kQ4_0_ROCMFP4 ||
         t.type == GgmlType::kQ4_0_ROCMFP4_FAST;
}

/// SUPERROC_NEMO_GDP_HALF=1: the prompt q/k/v projections store halves.
bool GdpHalfOn() {
  static const bool on = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_GDP_HALF");
    return flag && std::string_view(flag) == "1";
  }();
  return on;
}

/// SUPERROC_NEMO_HC_BF16=1: prompt residual streams travel as bfloat16.
bool HcBf16On() {
  static const bool on = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_HC_BF16");
    return flag && std::string_view(flag) == "1";
  }();
  return on;
}

/// SUPERROC_EXPERT_FLOOR=SHARE: a routed expert holding less than this share
/// of its token's routing weight counts as nothing in reply passes. Read once;
/// the router clamps it to 0..0.1.
[[nodiscard]] float ExpertFloor() {
  static const float floor = [] {
    const char* v = core::GetEnv("SUPERROC_EXPERT_FLOOR");
    const float f = v != nullptr ? std::strtof(v, nullptr) : 0.0F;
    return f > 0.0F && f < 1.0F ? f : 0.0F;
  }();
  return floor;
}

/// The widest rows one forward pass works in; the scratch is sized from them.
struct Widths {
  std::uint32_t hidden{0};       ///< residual width
  std::uint32_t dense_ff{0};     ///< widest dense feed-forward row
  std::uint32_t shared_ff{0};    ///< widest shared-expert row
  std::uint32_t vocab{0};        ///< output rows
  std::uint32_t block_count{0};  ///< trunk blocks plus the trailing one
};

/// Every device buffer one pass needs besides the weights and the sequence
/// state. All of them are at least `tokens` rows wide; the trailing block's
/// own rows are one row each, because it drafts one token at a time.
/// The smallest f32 that is not below `v`.
float RoundUpF32(double v) {
  float f = static_cast<float>(v);
  if (static_cast<double>(f) < v) {
    f = std::nextafter(f, std::numeric_limits<float>::infinity());
  }
  return f;
}

/// Builds the 4-bit copy of the Q8_0 output head on the host: every row is
/// requantized block by block (32 values, one unsigned-E4M3 half scale,
/// the code nearest the value) into the 17-byte fast format the 4-bit
/// GEMV reads, and the per-row error norm E_i = ||w_i - q_i||_2 and norm
/// sum ||w_i||_2 + ||q_i||_2 are formed in f64 from the dequantized f32
/// values and stored rounded up. Rows are split over host threads; each
/// row's result is independent of the split.
bool BuildHeadFp4(const void* host_q8, std::uint64_t rows, std::uint64_t cols,
                  std::vector<std::uint8_t>* fp4, std::vector<float>* err,
                  std::vector<float>* norm_sum, double* err_mean,
                  double* err_max) {
  const std::size_t num_blocks = static_cast<std::size_t>(cols / 32);
  fp4->assign(static_cast<std::size_t>(rows) * num_blocks * 17, 0);
  err->assign(static_cast<std::size_t>(rows), 0.0F);
  norm_sum->assign(static_cast<std::size_t>(rows), 0.0F);
  // The copy has the steps that the process's 4-bit kernels read.
  const core::Fp4Steps& steps = core::HostFp4Steps();
  const float unit = steps.low * 1024.0F;
  int magnitudes[8];
  float middles[7];
  for (int k = 0; k < 8; ++k) {
    magnitudes[k] = core::Fp4StepOf(steps, static_cast<std::uint32_t>(k));
    if (k > 0) {
      middles[k - 1] =
          0.5F * static_cast<float>(magnitudes[k - 1] + magnitudes[k]);
    }
  }
  std::vector<float> scale_vals;
  std::vector<std::uint8_t> scale_bytes;
  for (int e = 0; e <= 0x7e; ++e) {
    const float v =
        quant::Ue4m3ScaleToFloat(static_cast<std::uint8_t>(e)) * unit;
    if (v > 0.0F) {
      scale_vals.push_back(v);
      scale_bytes.push_back(static_cast<std::uint8_t>(e));
    }
  }
  std::vector<std::size_t> order(scale_vals.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return scale_vals[a] < scale_vals[b];
  });
  std::vector<float> sorted_vals;
  std::vector<std::uint8_t> sorted_bytes;
  for (std::size_t i : order) {
    if (!sorted_vals.empty() && sorted_vals.back() == scale_vals[i]) {
      continue;
    }
    sorted_vals.push_back(scale_vals[i]);
    sorted_bytes.push_back(scale_bytes[i]);
  }
  unsigned threads = std::thread::hardware_concurrency();
  threads = threads == 0 ? 1 : std::min(threads, 8U);
  if (rows < 4096) {
    threads = 1;
  }
  std::vector<double> part_sum(threads, 0.0);
  std::vector<double> part_max(threads, 0.0);
  const auto work = [&](unsigned part) {
    const std::uint64_t r0 = rows * part / threads;
    const std::uint64_t r1 = rows * (part + 1) / threads;
    const auto* src_base = static_cast<const std::uint8_t*>(host_q8);
    double sum = 0.0;
    double mx = 0.0;
    float wblock[32];
    for (std::uint64_t r = r0; r < r1; ++r) {
      const std::uint8_t* row_src =
          src_base + static_cast<std::size_t>(r) * num_blocks * 34;
      std::uint8_t* row_dst =
          fp4->data() + static_cast<std::size_t>(r) * num_blocks * 17;
      double err_sq = 0.0;
      double w_sq = 0.0;
      double q_sq = 0.0;
      for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::uint8_t* blk = row_src + b * 34;
        std::uint8_t* out = row_dst + b * 17;
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = quant::Fp16ToFloat(d_bits);
        float amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
          const float wv =
              d * static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
          wblock[j] = wv;
          amax = std::max(amax, std::fabs(wv));
        }
        if (amax == 0.0F) {
          continue;
        }
        const float ideal = amax * (1.0F / static_cast<float>(magnitudes[7]));
        std::size_t at = static_cast<std::size_t>(
            std::lower_bound(sorted_vals.begin(), sorted_vals.end(), ideal) -
            sorted_vals.begin());
        if (at >= sorted_vals.size()) {
          at = sorted_vals.size() - 1;
        } else if (at > 0 &&
                   ideal - sorted_vals[at - 1] < sorted_vals[at] - ideal) {
          --at;
        }
        const float scale = sorted_vals[at];
        out[16] = sorted_bytes[at];
        const float inv = 1.0F / scale;
        for (int j = 0; j < 32; ++j) {
          const float wv = wblock[j];
          const float a = std::fabs(wv * inv);
          int mag_idx = 0;
          while (mag_idx < 7 && a >= middles[mag_idx]) {
            ++mag_idx;
          }
          const int mag = magnitudes[mag_idx];
          const std::uint8_t nib =
              static_cast<std::uint8_t>(mag_idx | (wv < 0.0F ? 8 : 0));
          if (j < 16) {
            out[j] = static_cast<std::uint8_t>(out[j] | nib);
          } else {
            out[j - 16] = static_cast<std::uint8_t>(out[j - 16] | (nib << 4));
          }
          const float qv = static_cast<float>(wv < 0.0F ? -mag : mag) * scale;
          const double diff = static_cast<double>(wv) - qv;
          err_sq += diff * diff;
          w_sq += static_cast<double>(wv) * wv;
          q_sq += static_cast<double>(qv) * qv;
        }
      }
      const double e = std::sqrt(err_sq);
      (*err)[static_cast<std::size_t>(r)] = RoundUpF32(e);
      (*norm_sum)[static_cast<std::size_t>(r)] =
          RoundUpF32(std::sqrt(w_sq) + std::sqrt(q_sq));
      sum += e;
      mx = std::max(mx, e);
    }
    part_sum[part] = sum;
    part_max[part] = mx;
  };
  if (threads == 1) {
    work(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (unsigned t = 1; t < threads; ++t) {
      pool.emplace_back(work, t);
    }
    work(0);
    for (std::thread& th : pool) {
      th.join();
    }
  }
  double total = 0.0;
  double mx = 0.0;
  for (unsigned t = 0; t < threads; ++t) {
    total += part_sum[t];
    mx = std::max(mx, part_max[t]);
  }
  *err_mean = rows == 0 ? 0.0 : total / static_cast<double>(rows);
  *err_max = mx;
  return true;
}

struct Scratch {
  rocm::NcHeadScreenWork screen{};
  float* streams{nullptr};      ///< [tokens][3][hidden]
  float* a{nullptr};            ///< [tokens][hidden] stream read
  float* sc{nullptr};           ///< [tokens][hidden] pre-attention read
  __half* sc_half{nullptr};     ///< the same row as halves, prompt passes only
  float* f{nullptr};            ///< [tokens][hidden] post-attention read
  float* y{nullptr};            ///< [tokens][hidden] mixer output
  float* u{nullptr};            ///< [tokens][hidden] feed-forward output
  float* tmp1{nullptr};         ///< [tokens][hidden] indexer query LayerNorm
  __half* fp16x{nullptr};       ///< [tokens][fp16_width] batch-GEMM activations
  std::uint32_t fp16_width{0};  ///< width of one fp16x row, elements
  float* mixed{nullptr};        ///< [tokens][16896] q|k|v projection row
  std::size_t mixed_floats{0};  ///< the plane also holds conved and more
  float* conved{nullptr};       ///< [tokens][16896] convolution output
  float* beta_in{nullptr};      ///< [tokens][72]
  float* alpha_in{nullptr};     ///< [tokens][24]
  float* gate{nullptr};         ///< [tokens][1536]
  float* g{nullptr};            ///< [tokens][24] log decay
  float* o{nullptr};            ///< [tokens][24][64]
  float* epi{nullptr};          ///< [tokens][1536]
  float* qdsa{nullptr};         ///< [tokens][4096]
  float* kdsa{nullptr};         ///< [tokens][256]
  float* vdsa{nullptr};         ///< [tokens][256]
  float* attnout{nullptr};      ///< [tokens][4096]
  float* kraw{nullptr};         ///< [tokens][128] indexer key projection
  float* qI{nullptr};           ///< [tokens][512]
  float* wI{nullptr};           ///< [tokens][4]
  std::int32_t* keyidx{nullptr};  ///< [tokens][2048]
  std::int32_t* keycnt{nullptr};  ///< [tokens]
  std::int32_t* ids{nullptr};     ///< [tokens][10]
  float* moew{nullptr};           ///< [tokens][10]
  float* z{nullptr};              ///< [tokens][768]
  float* r{nullptr};              ///< [tokens][768]
  float* ffbuf{nullptr};          ///< [tokens][max(dense_ff, shared_ff)]
  float* shared{nullptr};         ///< [tokens][hidden]
  float* hfin{nullptr};           ///< [hidden] last position's hidden row
  float* logits{nullptr};         ///< [vocab]
  float* logits_rows{nullptr};    ///< [8][vocab] small-batch verify head
  std::uint32_t* ids3{nullptr};   ///< [3 * tokens] one embedding id per stream
  float* mtp_e{nullptr};          ///< [hidden]
  float* mtp_hh{nullptr};         ///< [hidden]
  float* mtp_concat{nullptr};     ///< [2 * hidden]
  float* mtp_x{nullptr};          ///< [hidden]
  float* mtp_cur{nullptr};        ///< [hidden]
  float* mtp_y{nullptr};          ///< [hidden]
  float* mtp_res{nullptr};        ///< [hidden]
  float* mtp_f{nullptr};          ///< [hidden]
  float* mtp_routed{nullptr};     ///< [hidden]
  float* mtp_moe{nullptr};        ///< [hidden]
  float* mtp_out{nullptr};        ///< [hidden]
  float* mtp_normed{nullptr};     ///< [hidden]
};

/// Bump allocator over one arena: 256-byte aligned, counts with a null base.
class Bump {
public:
  Bump(std::uint8_t* base, std::size_t* at) : base_(base), at_(at) {}

  template<typename T>
  T* Take(std::size_t count) {
    *at_ = (*at_ + 255) / 256 * 256;
    const std::size_t offset = *at_;
    *at_ += count * sizeof(T);
    return base_ == nullptr ? nullptr : reinterpret_cast<T*>(base_ + offset);
  }

private:
  std::uint8_t* base_;
  std::size_t* at_;
};

/// Lays out every scratch buffer in `s`; returns the arena bytes the layout
/// needs. With a null `base` it only counts.
std::size_t BuildScratch(std::uint8_t* base, std::uint32_t tokens,
                         const Widths& w, Scratch* s) {
  const std::size_t t = tokens;
  const std::size_t h = w.hidden;
  const std::size_t ff = std::max<std::uint32_t>(w.dense_ff, w.shared_ff);
  const std::size_t qkv = static_cast<std::size_t>(rocm::kGdpChannels);
  const std::size_t dsa = static_cast<std::size_t>(rocm::kDsaHeads) *
                          static_cast<std::size_t>(rocm::kDsaHeadDim);
  const std::size_t iq = static_cast<std::size_t>(rocm::kDsaIndexerHeads) *
                         static_cast<std::size_t>(rocm::kDsaIndexerDim);
  std::size_t at = 0;
  Bump bump(base, &at);
  s->streams = bump.Take<float>(t * 3 * h);
  s->a = bump.Take<float>(t * h);
  s->sc = bump.Take<float>(t * h);
  s->sc_half = tokens > kPrefillTokens ? bump.Take<__half>(t * h) : nullptr;
  s->f = bump.Take<float>(t * h);
  s->y = bump.Take<float>(t * h);
  s->u = bump.Take<float>(t * h);
  s->tmp1 = bump.Take<float>(t * h);
  // One row for the widest cast any call site makes, not for two hidden rows:
  // the dense feed-forward row is wider than both hidden rows together.
  s->fp16_width = ScratchStagingWidth(w.hidden, w.dense_ff, w.shared_ff);
  s->fp16x = bump.Take<__half>(t * s->fp16_width);
  // These two planes, the prompt index scores and the grouped experts are
  // used in disjoint stages on the same stream. A short prompt's experts need
  // more than the two planes, so the larger of the two decides.
  static_assert((rocm::kGdpChannels * sizeof(float)) % 256 == 0);
  s->mixed_floats = 2 * t * qkv;
  if (tokens > kPrefillTokens)
    s->mixed_floats = std::max(
        s->mixed_floats, rocm::MoePrefillWorkBytes(tokens) / sizeof(float));
  s->mixed = bump.Take<float>(s->mixed_floats);
  s->conved = base ? s->mixed + t * qkv : nullptr;
  s->beta_in = bump.Take<float>(t * rocm::kGdpBetaWidth);
  s->alpha_in = bump.Take<float>(t * rocm::kGdpHeads);
  s->gate = bump.Take<float>(t * rocm::kGdpGateWidth);
  s->g = bump.Take<float>(t * rocm::kGdpHeads);
  s->o = bump.Take<float>(t * rocm::kGdpGateWidth);
  s->epi = bump.Take<float>(t * rocm::kGdpGateWidth);
  s->qdsa = bump.Take<float>(t * dsa);
  s->kdsa = bump.Take<float>(t * rocm::kDsaHeadDim);
  s->vdsa = bump.Take<float>(t * rocm::kDsaHeadDim);
  s->attnout = bump.Take<float>(t * dsa);
  s->kraw = bump.Take<float>(t * rocm::kDsaIndexerDim);
  s->qI = bump.Take<float>(t * iq);
  s->wI = bump.Take<float>(t * rocm::kDsaIndexerHeads);
  s->keyidx = bump.Take<std::int32_t>(t * rocm::kDsaTopK);
  s->keycnt = bump.Take<std::int32_t>(t);
  s->ids = bump.Take<std::int32_t>(t * rocm::kMoeTopK);
  s->moew = bump.Take<float>(t * rocm::kMoeTopK);
  s->z = bump.Take<float>(t * rocm::kMoeLatent);
  s->r = bump.Take<float>(t * rocm::kMoeLatent);
  s->ffbuf = bump.Take<float>(t * ff);
  s->shared = bump.Take<float>(t * h);
  s->hfin = bump.Take<float>(h);
  s->logits = bump.Take<float>(w.vocab);
  s->logits_rows = bump.Take<float>(8 * static_cast<std::size_t>(w.vocab));
  s->ids3 = bump.Take<std::uint32_t>(3 * t);
  s->mtp_e = bump.Take<float>(h);
  s->mtp_hh = bump.Take<float>(h);
  s->mtp_concat = bump.Take<float>(2 * h);
  s->mtp_x = bump.Take<float>(h);
  s->mtp_cur = bump.Take<float>(h);
  s->mtp_y = bump.Take<float>(h);
  s->mtp_res = bump.Take<float>(h);
  s->mtp_f = bump.Take<float>(h);
  s->mtp_routed = bump.Take<float>(h);
  s->mtp_moe = bump.Take<float>(h);
  s->mtp_out = bump.Take<float>(h);
  s->mtp_normed = bump.Take<float>(h);
  s->screen = {bump.Take<float>(w.vocab),
               bump.Take<std::int32_t>(rocm::kNcHeadScreenMaxSurvivors),
               bump.Take<std::int32_t>(32),
               bump.Take<double>(264),
               bump.Take<float>(4096),
               bump.Take<std::int32_t>(4096)};
  return at;
}

/// The float32 view of a bound F32 vector or matrix.
const float* F32Of(const TensorRef& t) {
  return static_cast<const float*>(t.data);
}

const float* F32Of(const VectorRef& v) {
  return F32Of(v.tensor);
}

[[nodiscard]] bool Fail(std::string* error_msg, std::string text) {
  if (error_msg != nullptr) {
    *error_msg = std::move(text);
  }
  return false;
}

/// Greedy argmax over one host-side logits row: the first maximum wins, a
/// non-finite logit fails the call. The draft chain picks its next input
/// token this way.
[[nodiscard]] bool ArgmaxOf(std::span<const float> logits, std::uint32_t* id,
                            std::string* error_msg) {
  if (logits.empty()) {
    return Fail(error_msg, "empty logits");
  }
  std::uint32_t best = 0;
  float best_value = logits[0];
  if (!std::isfinite(best_value)) {
    return Fail(error_msg, "non-finite logit");
  }
  for (std::size_t i = 1; i < logits.size(); ++i) {
    const float value = logits[i];
    if (!std::isfinite(value)) {
      return Fail(error_msg, "non-finite logit");
    }
    if (value > best_value) {
      best_value = value;
      best = static_cast<std::uint32_t>(i);
    }
  }
  *id = best;
  return true;
}

}  // namespace

std::uint32_t WorkRoomRows(std::uint32_t tokens,
                           std::uint32_t widest) noexcept {
  if (tokens <= kPrefillTokens || tokens >= widest)
    return tokens;
  const std::uint32_t room = tokens <= 256              ? 256U
                             : tokens <= kFirstWorkRows ? kFirstWorkRows
                             : tokens <= kWideWorkRows  ? kWideWorkRows
                                                        : std::bit_ceil(tokens);
  return std::min(widest, room);
}

std::uint32_t PassRowsInMemory(std::uint32_t rows, std::uint64_t need,
                               std::uint64_t held, std::uint64_t free,
                               std::uint64_t limit) noexcept {
  constexpr std::uint64_t kKeepFree = std::uint64_t{4} << 30;
  if (rows <= kFirstWorkRows || need <= held)
    return rows;
  // What is held now is given back before the larger piece is taken.
  const bool fits =
      (limit == 0 || need <= limit) && need + kKeepFree <= free + held;
  return fits ? rows : kFirstWorkRows;
}

bool WideWorkAtStart(std::uint64_t need, std::uint64_t free,
                     std::uint64_t limit) noexcept {
  constexpr std::uint64_t kKeepFree = std::uint64_t{32} << 30;
  return (limit == 0 || need <= limit) && need + kKeepFree <= free;
}

std::uint32_t ScratchStagingWidth(std::uint32_t hidden, std::uint32_t dense_ff,
                                  std::uint32_t shared_ff) noexcept {
  // The two hidden rows are what the mixer and the indexer casts need; the
  // dense feed-forward row (12288 on this artifact) and the sparse-attention
  // row (4096) are wider on their own, and the delta-rule gate row is staged
  // after the epilogue. A buffer sized on the hidden rows alone would be
  // overrun by the feed-forward cast.
  std::uint32_t width = hidden * 2;
  width = std::max(width, dense_ff);
  width = std::max(width, shared_ff);
  width = std::max(width, static_cast<std::uint32_t>(rocm::kDsaHeads) *
                              static_cast<std::uint32_t>(rocm::kDsaHeadDim));
  width = std::max(width, static_cast<std::uint32_t>(rocm::kGdpGateWidth));
  return width;
}

struct Model::Impl {
  const void* head_fp4{nullptr};
  const float* head_err{nullptr};
  const float* head_norm_sum{nullptr};
  Weights weights;  ///< descriptors whose data are device pointers
  std::deque<std::string> names;  ///< owns weights.*.name
  LoadReport report;
  WeightArena arena;
  /// (F32 gate matrix, half copy on device) for every MoE layer's router.
  std::vector<std::pair<const void*, const void*>> router_fp16;
  std::vector<std::pair<const void*, const void*>> expert_panels;
  std::vector<std::pair<const void*, const void*>> dense_panels;
  std::uint32_t max_context{0};
  std::shared_ptr<vision::Encoder> vision;
};

struct Session::Impl {
  mutable std::weak_ptr<const SharedRows::Prefix> live_prefix;
  const void* head_fp4{nullptr};
  const float* head_err{nullptr};
  const float* head_norm_sum{nullptr};
  /// One sparse block's caches (also the trailing prediction block's own).
  struct AttentionCache {
    __half* k{nullptr};
    __half* v{nullptr};
    __half* indexer{nullptr};
  };
  /// One delta-rule block's recurrent state.
  struct RecurrentCache {
    float* conv{nullptr};
    float* delta{nullptr};
  };
  struct Buffer {
    void* p{nullptr};
    std::size_t bytes{0};
  };

  std::vector<AttentionCache> attention;  ///< block_count entries
  std::vector<RecurrentCache> recurrent;  ///< block_count entries
  float* streams{nullptr};                ///< [streams][hidden]
  std::vector<Buffer> owned;
  std::size_t bytes{0};

  /// The pictures of the current prompt; empty for text.
  vision::DeviceInput images;
  /// The model this sequence runs on; keeping it alive keeps the weights.
  std::shared_ptr<const Model> model;
  const Weights* weights{nullptr};
  const NemoChonkConfig* config{nullptr};
  /// (F32 gate matrix, half copy on device) per MoE layer, copied from the
  /// model; a missing entry selects the exact F32 decode router.
  std::vector<std::pair<const void*, const void*>> router_fp16;
  std::vector<std::pair<const void*, const void*>> expert_panels;
  std::vector<std::pair<const void*, const void*>> dense_panels;
  /// The last columns of the delta-rule key product on the NPU while a prompt
  /// is read; the GPU computes the first `npu_first` of them.
  using NpuPart = superroc::models::qwen38_flash_next::rocm::GateNpu;
  std::unique_ptr<NpuPart> gdp_npu;
  std::uint32_t npu_first{0};
  /// Both products of the shared expert on the NPU while the GPU computes the
  /// routed ones: they read the row from before the mixer, so neither waits for
  /// the other. The expert layers in order, by their up matrix.
  std::unique_ptr<NpuPart> shared_up_npu;
  std::unique_ptr<NpuPart> shared_down_npu;
  std::vector<const void*> shared_layers;
  /// Stock expert scratch (the routed K-quant kernels) for expert types the
  /// packed MXFP4 kernels do not read; sized on first use.
  quant::StockExpertsHandle stock_experts;
  bool stock_ready{false};
  Widths widths;
  /// The forward scratch, grown to the widest pass seen so far.
  void* work{nullptr};
  std::size_t work_bytes{0};
  std::uint32_t scratch_tokens{0};
  Scratch scratch;
  /// The widest pass the caller will ever ask for: room is never made for more.
  std::uint32_t widest_pass{0};
  bool pad_rows = [] {
    const char* mode = core::GetEnv("SUPERROC_NEMO_PAD64");
    return mode && std::string_view(mode) == "1";
  }();
  void* padded_input{nullptr};
  std::size_t padded_size{0};
  /// Pinned host staging for the single-token (T == 1) output copies: both
  /// D2H copies are enqueued asynchronously after the head projection and one
  /// stream wait covers them, so the GPU does not idle between the two
  /// synchronous copies. Grown once for the session.
  float* pinned_out{nullptr};
  std::size_t pinned_out_floats{0};
  /// Opt-in batched readback for verify passes of two or three rows: the
  /// rows and the per-row logits (or device argmax ids) are staged here and
  /// copied behind one stream wait. Grown once for the session; an
  /// allocation failure leaves it null and the caller falls back to the
  /// synchronous copies.
  bool batch_readback = [] {
    const char* mode = core::GetEnv("SUPERROC_NEMO_BATCH_READBACK");
    return mode && std::string_view(mode) == "1";
  }();
  float* batch_pinned{nullptr};
  std::size_t batch_pinned_floats{0};

  void* Add(std::size_t n) {
    void* p = DevAlloc(n + kPad);
    if (p == nullptr) {
      return nullptr;
    }
    owned.push_back(Buffer{p, n});
    bytes += n;
    return p;
  }

  ~Impl() {
    for (hipEvent_t& event : stage_events) {
      (void)hipEventDestroy(event);
    }
    for (const Buffer& b : owned) {
      (void)hipFree(b.p);
    }
    if (work != nullptr) {
      (void)hipFree(work);
    }
    if (padded_input)
      (void)hipFree(padded_input);
    if (pinned_out != nullptr) {
      (void)hipHostFree(pinned_out);
    }
    if (batch_pinned != nullptr) {
      (void)hipHostFree(batch_pinned);
    }
    quant::StockExpertsDestroy(&stock_experts);
  }

  /// Grows `*slot` to at least `need` bytes, keeping whatever it already
  /// holds when it is large enough. A resize drains the stream first, so no
  /// earlier launch can still be reading the old buffer.
  [[nodiscard]] bool Reserve(void** slot, std::size_t* held, std::size_t need,
                             const char* what, std::string* error_msg) {
    if (*slot != nullptr && *held >= need) {
      return true;
    }
    if (*slot != nullptr) {
      (void)hipDeviceSynchronize();
      (void)hipFree(*slot);
      *slot = nullptr;
      *held = 0;
    }
    void* p = DevAlloc(need);
    if (p == nullptr) {
      return Fail(error_msg, HipError(what));
    }
    *slot = p;
    *held = need;
    return true;
  }

  /// Allocates and zeroes every buffer for `max_context` positions.
  [[nodiscard]] bool Allocate(const NemoChonkConfig& c,
                              std::uint32_t max_context,
                              std::string* error_msg) {
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t stream_count = c.hyper_connection_count;
    const std::uint64_t key = c.key_length;
    const std::uint64_t value = c.value_length;
    const std::uint64_t indexer = c.indexer_key_length;
    const std::uint64_t heads = c.ssm_group_count;
    const std::uint64_t key_dim = c.ssm_state_size;
    const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
    const std::uint64_t taps = c.ssm_conv_kernel;
    const std::uint64_t channels =
        static_cast<std::uint64_t>(rocm::kGdpChannels);

    attention.resize(c.block_count);
    recurrent.resize(c.block_count);

    const auto fail = [&](const char* what) {
      *error_msg = HipError(what);
      return false;
    };

    const std::uint64_t stream_bytes = stream_count * hidden * sizeof(float);
    if (stream_bytes > std::numeric_limits<std::size_t>::max()) {
      *error_msg = "the stream state does not fit a size_t";
      return false;
    }
    streams = static_cast<float*>(Add(static_cast<std::size_t>(stream_bytes)));
    if (streams == nullptr) {
      return fail("allocating the stream state");
    }

    // f16 caches: one key row, one value row and one indexer key row per
    // position, each a separate buffer.
    const auto positions_bytes = [&](std::uint64_t width) {
      return width * sizeof(__half) * max_context;
    };
    const std::uint64_t key_bytes = positions_bytes(key);
    const std::uint64_t value_bytes = positions_bytes(value);
    const std::uint64_t indexer_bytes = positions_bytes(indexer);
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsGdp(b)) {
        RecurrentCache& r = recurrent[b];
        const std::uint64_t conv_bytes = (taps - 1) * channels * sizeof(float);
        const std::uint64_t delta_bytes =
            heads * value_dim * key_dim * sizeof(float);
        if (conv_bytes > std::numeric_limits<std::size_t>::max() ||
            delta_bytes > std::numeric_limits<std::size_t>::max()) {
          *error_msg = "a recurrent state does not fit a size_t";
          return false;
        }
        r.conv = static_cast<float*>(Add(static_cast<std::size_t>(conv_bytes)));
        r.delta =
            static_cast<float*>(Add(static_cast<std::size_t>(delta_bytes)));
        if (r.conv == nullptr || r.delta == nullptr) {
          return fail("allocating a recurrent state");
        }
      } else {
        AttentionCache& a = attention[b];
        a.k = static_cast<__half*>(Add(static_cast<std::size_t>(key_bytes)));
        a.v = static_cast<__half*>(Add(static_cast<std::size_t>(value_bytes)));
        a.indexer =
            static_cast<__half*>(Add(static_cast<std::size_t>(indexer_bytes)));
        if (a.k == nullptr || a.v == nullptr || a.indexer == nullptr) {
          return fail("allocating the attention caches");
        }
      }
    }
    return Clear(error_msg);
  }

  /// Keep immutable device addresses across request resets and restores.
  [[nodiscard]] bool Clear(std::string* error_msg) {
    prior_position = 0;
    verify_open = false;
    verify_tokens.clear();
    for (const Buffer& b : owned) {
      // Both verify pointer arrays are views into this single allocation.
      // Resetting its contents would leave the next snapshot reading null.
      if (b.p == verify_conv_ptrs)
        continue;
      if (hipMemset(b.p, 0, b.bytes) != hipSuccess) {
        *error_msg = HipError("zeroing the sequence state");
        return false;
      }
    }
    return true;
  }

  /// The last block capture: its two reads, the mixer row and the residual
  /// streams, at the last position of the call that recorded it.
  struct Dump {
    bool valid{false};
    std::uint32_t layer{0};
    std::vector<float> a;
    std::vector<float> sc;
    std::vector<float> y;
    std::vector<float> streams;
  };
  std::optional<std::uint32_t> dump_layer;
  Dump dump;

  /// Copies one block's rows to the host as the capture for `layer`:
  /// `stream_rows` hidden-wide rows of the stream state (3 for a trunk block,
  /// 1 for the trailing block's normalized row), the attention read, the
  /// mixture read (null when the block has none) and the mixer row.
  [[nodiscard]] bool StoreDump(const float* streams, std::size_t stream_rows,
                               const float* a, const float* sc, const float* y,
                               std::uint32_t layer, std::string* error_msg);

  /// Per-stage device timing. One boundary event is recorded at each stage
  /// switch; the elapsed time between adjacent boundaries belongs to the
  /// stage named by the earlier one, so the stages tile the device part of
  /// the call with no gaps.
  enum class Stage : std::uint8_t {
    kOther = 0,
    kStreams,
    kProjections,
    kGdp,
    kDsa,
    kMoe,
    kHead,
  };
  bool stage_timing{false};
  bool stage_failed{false};
  StageTimes stage_times;
  std::vector<hipEvent_t> stage_events;
  std::vector<Stage> stage_of;
  std::size_t stage_used{0};

  static void AddStageTime(StageTimes* times, Stage stage, double ms) {
    switch (stage) {
      case Stage::kStreams:
        times->streams_ms += ms;
        break;
      case Stage::kProjections:
        times->projections_ms += ms;
        break;
      case Stage::kGdp:
        times->gdp_ms += ms;
        break;
      case Stage::kDsa:
        times->dsa_ms += ms;
        break;
      case Stage::kMoe:
        times->moe_ms += ms;
        break;
      case Stage::kHead:
        times->head_ms += ms;
        break;
      case Stage::kOther:
        times->other_ms += ms;
        break;
    }
  }

  void StageReset() {
    stage_times = StageTimes{};
    stage_failed = false;
    stage_used = 0;
    stage_of.clear();
  }

  void StageEnter(Stage stage) {
    if (!stage_timing || stage_failed) {
      return;
    }
    if (stage_used == stage_events.size()) {
      hipEvent_t event = nullptr;
      if (hipEventCreateWithFlags(&event, hipEventDefault) != hipSuccess) {
        stage_failed = true;
        return;
      }
      stage_events.push_back(event);
    }
    if (hipEventRecord(stage_events[stage_used], nullptr) != hipSuccess) {
      stage_failed = true;
      return;
    }
    stage_of.push_back(stage);
    ++stage_used;
  }

  /// Records the closing boundary; it names no stage.
  void StageClose() {
    if (!stage_timing || stage_failed) {
      return;
    }
    if (stage_used == stage_events.size()) {
      hipEvent_t event = nullptr;
      if (hipEventCreateWithFlags(&event, hipEventDefault) != hipSuccess) {
        stage_failed = true;
        return;
      }
      stage_events.push_back(event);
    }
    if (hipEventRecord(stage_events[stage_used], nullptr) != hipSuccess) {
      stage_failed = true;
      return;
    }
    ++stage_used;
  }

  [[nodiscard]] bool StageCollect(std::string* error_msg) {
    if (!stage_timing) {
      return true;
    }
    if (stage_failed) {
      return Fail(error_msg, "the stage timing events failed");
    }
    if (stage_used < 2) {
      return true;
    }
    if (hipEventSynchronize(stage_events[stage_used - 1]) != hipSuccess) {
      return Fail(error_msg, "the stage timing wait failed");
    }
    for (std::size_t i = 0; i + 1 < stage_used; ++i) {
      float ms = 0.0F;
      if (hipEventElapsedTime(&ms, stage_events[i], stage_events[i + 1]) !=
          hipSuccess) {
        return Fail(error_msg, "the stage timing query failed");
      }
      AddStageTime(&stage_times, stage_of[i], static_cast<double>(ms));
    }
    return true;
  }

  // The forward path. `start_pos` is the first position the call covers; the
  // callers own the position counters and advance them on success. With
  // `all_row_logits` every row's head is projected (keep_rows implied) and
  // `out->logits` holds [tokens][vocab] unless `copy_logits` is false, in
  // which case each row's device argmax token is written to `argmax_out`
  // instead and `out->logits` stays empty.
  [[nodiscard]] bool Forward(std::span<const std::uint32_t> tokens,
                             std::uint32_t start_pos, bool keep_rows,
                             ForwardOutput* out, std::string* error_msg,
                             bool all_row_logits = false,
                             bool copy_logits = true,
                             std::vector<std::uint32_t>* argmax_out = nullptr,
                             bool device_rows = false,
                             float shortlist_margin = 0);
  [[nodiscard]] bool Draft(std::span<const float> h, std::uint32_t next_token,
                           std::uint32_t start_pos, DraftOutput* out,
                           std::string* error_msg);
  // One trailing-block step on the device: runs the block for `next_token`
  // at `start_pos` and leaves its normalized output row in `mtp_normed` and
  // its logits in `logits`. The input hidden row is read from `h_host` or,
  // when `h_on_device`, from the previous step's `mtp_normed`.
  [[nodiscard]] bool RunMtpBlock(std::uint32_t next_token,
                                 std::uint32_t start_pos, const float* h_host,
                                 bool h_on_device, std::string* error_msg,
                                 const float* band_prior,
                                 const unsigned* previous);
  // The verify pass's pre-pass snapshot (the convolution history and delta
  // state of every gated-delta-product block plus the residual streams) and
  // the pass's tokens and first position, for CommitVerify's exact rollback.
  // The snapshot is independent of the pass width, so one buffer serves.
  [[nodiscard]] bool SnapshotVerify(std::string* error_msg);
  [[nodiscard]] bool RestoreVerify(std::string* error_msg);
  // Re-advances the recurrent states over the kept rows from the restored
  // snapshot, reading the projection inputs a small verify pass captured.
  [[nodiscard]] bool ReplayGdp(std::uint32_t keep, std::string* error_msg);
  float* prior_row = nullptr;
  unsigned prior_position = 0;
  bool fork_leaf = false;
  bool dedup = [] {
    const char* mode = core::GetEnv("SUPERROC_NEMO_DEDUP");
    return mode && std::string_view(mode) == "1";
  }();
  void* verify_snapshot{nullptr};
  float** verify_conv_ptrs{
      nullptr};  ///< device pointer table, one per GDP block
  float** verify_delta_ptrs{
      nullptr};                  ///< device pointer table, one per GDP block
  float* verify_mixed{nullptr};  ///< [gdp][8][kGdpChannels] captured inputs
  float* verify_beta{nullptr};   ///< [gdp][8][kGdpBetaWidth] raw beta
  float* verify_alpha{nullptr};  ///< [gdp][8][kGdpHeads] raw alpha
  std::vector<std::uint32_t> verify_tokens;
  std::uint32_t verify_start{0};
  bool verify_open{false};
  [[nodiscard]] bool BuildWork(std::uint32_t tokens, std::string* error_msg);
  [[nodiscard]] bool Project(const TensorRef& t, const float* x,
                             const __half* x_fp16, float* y,
                             std::uint32_t tokens, std::string* error_msg,
                             bool final_panel = false,
                             bool half_output = false);
  [[nodiscard]] bool Cast(const float* x, __half* dst, std::uint32_t tokens,
                          std::uint32_t width, std::string* error_msg);
  /// Reads the launch error slot after a wrapper that returns void; every
  /// other launch in this file is checked through its own return value. The
  /// slot is cleared by the read, so a failed launch is reported here instead
  /// of surfacing later as stale output.
  [[nodiscard]] bool CheckLaunch(const char* what, std::string* error_msg);
  [[nodiscard]] bool RunGdp(const GdpWeights& g, RecurrentCache* state,
                            const float* x, float* y, std::uint32_t tokens,
                            std::uint32_t gdp_slot, bool capture,
                            std::string* error_msg, bool x_half = false);
  [[nodiscard]] bool RunDsa(const DsaWeights& d, AttentionCache* cache,
                            const float* x, float* y, std::uint32_t tokens,
                            std::uint32_t start_pos, std::string* error_msg,
                            bool capture = false);
  [[nodiscard]] bool RunMoe(const FfnWeights& m, const float* x,
                            const float* sc, float* y, std::uint32_t tokens,
                            std::string* error_msg, bool decode_fast = false,
                            bool capture = false, bool x_half = false,
                            bool sc_half = false, bool draft = false);
  [[nodiscard]] bool RunStockMoe(const FfnWeights& m, std::uint32_t tokens,
                                 bool route_first, std::string* error_msg);
  /// `x_half` above and in RunDense: the row at `x` holds halves already, and
  /// every projection that reads it reads halves. `sc_half`: scratch.sc_half
  /// holds the row at `sc`.
  ///
  /// The unpacked form of a projection, or null when the load made none.
  /// The NPU, when it was asked for and this file and machine allow it.
  void StartNpu();
  /// The place of an expert layer in `shared_layers`; -1: not on the NPU.
  [[nodiscard]] int SharedLayer(const FfnWeights& m) const {
    if (shared_down_npu == nullptr) {
      return -1;
    }
    for (std::size_t i = 0; i < shared_layers.size(); ++i) {
      if (shared_layers[i] == m.ffn_up_shexp.data) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }
  [[nodiscard]] const void* PanelOf(const TensorRef& t) const {
    for (const auto& [key, value] : dense_panels)
      if (key == t.data)
        return value;
    return nullptr;
  }
  /// The feed-forward up projection of a prompt pass and its activation, as
  /// halves for the down projection. Null when a launch failed.
  [[nodiscard]] const __half* ProjectUp(const TensorRef& up,
                                        const TensorRef& down, const float* x,
                                        const __half* xf, std::uint32_t tokens,
                                        std::string* error_msg,
                                        bool final_panel = false);
  [[nodiscard]] bool RunDense(const FfnWeights& m, const float* x, float* y,
                              std::uint32_t tokens, std::string* error_msg,
                              bool capture = false, bool final_panel = false,
                              bool x_half = false);
};

bool Session::Impl::BuildWork(std::uint32_t tokens, std::string* error_msg) {
  const std::size_t bytes = BuildScratch(nullptr, tokens, widths, &scratch);
  if (work == nullptr || work_bytes < bytes) {
    // Growing stops the device. Prompts that get a little longer each turn
    // would pay that every time, so take room for more rows than asked.
    std::size_t room = BuildScratch(nullptr, WorkRoomRows(tokens, widest_pass),
                                    widths, &scratch);
    if (work != nullptr) {
      (void)hipDeviceSynchronize();
      (void)hipFree(work);
      work = nullptr;
      work_bytes = 0;
    }
    work = DevAlloc(room);
    if (work == nullptr && room > bytes) {
      room = bytes;
      work = DevAlloc(room);
    }
    if (work == nullptr) {
      return Fail(error_msg, HipError("allocating the forward scratch"));
    }
    work_bytes = room;
  }
  (void)BuildScratch(static_cast<std::uint8_t*>(work), tokens, widths,
                     &scratch);
  scratch_tokens = tokens;
  return true;
}

bool Session::Impl::Project(const TensorRef& t, const float* x,
                            const __half* x_fp16, float* y,
                            std::uint32_t tokens, std::string* error_msg,
                            bool final_panel, bool half_output) {
  // The prompt pass's half routes need no floats.
  const bool halves =
      x_fp16 != nullptr && tokens >= 1024 && ReadsHalves(t.type);
  if (t.empty() || (x == nullptr && !halves) || y == nullptr || tokens == 0) {
    return Fail(error_msg, "a projection has no tensor, activation or output");
  }
  // Half stores are only for the batched routes below; every other route
  // (one token, small verify, F32/BF16 weights) writes F32 as today.
  const bool half_out = half_output && HalfOutput(t) && tokens > 1;
  auto* y_half = reinterpret_cast<__half*>(y);
  const std::size_t rows = static_cast<std::size_t>(t.rows);
  const std::size_t cols = static_cast<std::size_t>(t.cols);
  if (tokens == 1) {
    if (rocm::NcGemvSupported(t.type, t.rows, t.cols)) {
      const rocm::NcGemvMatrix mat = NcGemvMatrixFor(t, x, y);
      if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
        return Fail(error_msg, "a projection launch failed");
      }
      return true;
    }
    if (t.type == GgmlType::kQ8_0) {
      superroc::hip::LaunchQ8KBlockGEMV(t.data, t.type, x, y, rows, cols,
                                        nullptr);
      return CheckLaunch("a projection launch", error_msg);
    }
    if (t.type == GgmlType::kF32 || t.type == GgmlType::kBF16) {
      superroc::hip::LaunchGEMV(t.data, t.type, x, y, rows, cols, nullptr);
      return CheckLaunch("a projection launch", error_msg);
    }
    // The 4-bit artifact stores its projections as the ROCmFP4 chassis
    // formats; the chassis decode launcher selects the kernel that reads
    // each one.
    if (t.type == GgmlType::kQ4_0_ROCMFP4 ||
        t.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
      superroc::hip::LaunchGEMV(t.data, t.type, x, y, rows, cols, nullptr);
      return CheckLaunch("a projection launch", error_msg);
    }
    return Fail(error_msg,
                "a projection stores a weight format the decode path does not "
                "read");
  }
  if (tokens <= 8 && x_fp16 == nullptr) {
    // Small verify batches with an unstaged (F32) activation: one launch
    // reads every weight row once for all rows and keeps the single-token
    // decode GEMV's arithmetic order per row, so the verify pass matches the
    // plain decode step bit for bit. Half-staged activations and wider
    // batches keep the routes below.
    if (t.type == GgmlType::kQ8_0 || t.type == GgmlType::kQ4_0_ROCMFP4_FAST ||
        t.type == GgmlType::kQ5_0_ROCMFP5) {
      if (!rocm::NcGemvVerifyM(t.data, t.type, x, y, rows, cols, tokens,
                               nullptr)) {
        return Fail(error_msg, "the small-batch projection was refused");
      }
      return true;
    }
    if (t.type == GgmlType::kQ4_0_ROCMFP4) {
      return Fail(error_msg,
                  "a small batch stores a weight format the verify path does "
                  "not read");
    }
  }
  if (t.type == GgmlType::kQ8_0) {
    if (x_fp16 == nullptr) {
      return Fail(error_msg, "a batched projection has no half activation");
    }
    if (half_out) {
      superroc::hip::LaunchBatchedQuantGEMMFp16Half(
          t.type, t.data, x_fp16, y_half, tokens, rows, cols, nullptr);
    } else {
      superroc::hip::LaunchBatchedQuantGEMMFp16(t.type, t.data, x_fp16, y,
                                                tokens, rows, cols, nullptr);
    }
    return CheckLaunch("a batched projection launch", error_msg);
  }
  // The 4-bit artifact's projections: the narrow rows (m <= 1024) route
  // through the packed-FP4 dense GEMM, whose narrow tile wins there (m=768 at
  // batch 2048: 8.60 vs 11.98 ms). Its promoted routing is slower than the
  // generic batched kernel on this model's wide rows (m=3072: 147.5 ms on the
  // promoted tile, 138.1 ms on the (8,1) tile, 131.6 ms on the generic
  // kernel; work/ncpf/prof3, prof4), so wide rows stay on the generic kernel.
  // The generic batched kernel is also the fallback for any shape the
  // promoted launcher rejects.
  if (t.type == GgmlType::kQ4_0_ROCMFP4 ||
      t.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
    if (x_fp16 == nullptr) {
      return Fail(error_msg, "a batched projection has no half activation");
    }
    // The panels take any row count: the prompt's length is not ours to
    // choose, and the last pass of a long prompt is what is left of it.
    const bool pad = pad_rows && tokens % 256 == 0;
    if (t.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
        (tokens >= 1024 || final_panel) && rows > 1024 && rows % 256 == 0 &&
        cols % 64 == 0 && (pad || !dense_panels.empty())) {
      const void* panel = PanelOf(t);
      if (pad && !Reserve(&padded_input, &padded_size,
                          tokens * (cols + 64) * sizeof(__half),
                          "padded inputs", error_msg))
        return false;
      if (panel || pad) {
        if (half_out)
          return superroc::hip::DensePanelGemmHalf(
              panel ? panel : t.data, x_fp16, y_half, tokens, rows, cols,
              pad ? padded_input : nullptr, panel != nullptr);
        return superroc::hip::DensePanelGemm(
            panel ? panel : t.data, x_fp16, y, tokens, rows, cols,
            pad ? padded_input : nullptr, panel != nullptr);
      }
    }
    if (half_out) {
      // The narrow-row half form covers only its register-tile shapes; any
      // other shape falls through to the generic half-store kernel below.
      if (rows <= 1024 &&
          superroc::models::qwen38_flash_next::rocm::Fp4DenseHalfGemm(
              t.data, x_fp16, y_half, tokens, rows, cols,
              t.type == GgmlType::kQ4_0_ROCMFP4_FAST, nullptr)) {
        return CheckLaunch("a batched projection launch", error_msg);
      }
      superroc::hip::LaunchBatchedQuantGEMMFp16Half(
          t.type, t.data, x_fp16, y_half, tokens, rows, cols, nullptr);
      return CheckLaunch("a batched projection launch", error_msg);
    }
    if (rows <= 1024 &&
        superroc::models::qwen38_flash_next::rocm::Fp4DenseF16Gemm(
            t.data, x_fp16, y, tokens, rows, cols,
            t.type == GgmlType::kQ4_0_ROCMFP4_FAST, nullptr)) {
      return CheckLaunch("a batched projection launch", error_msg);
    }
    superroc::hip::LaunchBatchedQuantGEMMFp16(t.type, t.data, x_fp16, y, tokens,
                                              rows, cols, nullptr);
    return CheckLaunch("a batched projection launch", error_msg);
  }
  // The 5.25-bit dense matrices: the FP5 dense GEMM reads the half staging
  // and writes floats, one launch for the whole batch.
  if (t.type == GgmlType::kQ5_0_ROCMFP5) {
    if (x_fp16 == nullptr) {
      return Fail(error_msg, "a batched projection has no half activation");
    }
    if (!superroc::core::Fp5DenseGemm(t.data, x_fp16, y, nullptr, tokens, rows,
                                      cols, 0, 1U, nullptr)) {
      return Fail(error_msg,
                  "the batched ROCmFP5 projection was refused by the dense "
                  "FP5 GEMM");
    }
    return CheckLaunch("a batched projection launch", error_msg);
  }
  if (t.type == GgmlType::kF32) {
    superroc::hip::LaunchBatchedGEMM(t.data, false, x, y, tokens, rows, cols,
                                     nullptr);
    return CheckLaunch("a batched projection launch", error_msg);
  }
  if (t.type == GgmlType::kBF16) {
    superroc::hip::LaunchBatchedGEMM(t.data, true, x, y, tokens, rows, cols,
                                     nullptr);
    return CheckLaunch("a batched projection launch", error_msg);
  }
  return Fail(error_msg,
              "a batched projection stores a weight format the batch path "
              "does not read");
}

const __half* Session::Impl::ProjectUp(const TensorRef& up,
                                       const TensorRef& down, const float* x,
                                       const __half* xf, std::uint32_t tokens,
                                       std::string* error_msg,
                                       bool final_panel) {
  const std::size_t rows = static_cast<std::size_t>(up.rows);
  // One launch when the up projection runs on panels and the down projection
  // reads halves only: the floats between them are never written.
  if (up.type == GgmlType::kQ4_0_ROCMFP4_FAST && ReadsHalves(down.type) &&
      (tokens >= 1024 || final_panel) && !pad_rows && rows > 1024 &&
      rows % 256 == 0 && up.cols % 64 == 0) {
    if (const void* panel = PanelOf(up)) {
      if (!superroc::hip::DensePanelGemm(
              panel, xf, scratch.ffbuf, tokens, static_cast<unsigned>(rows),
              static_cast<unsigned>(up.cols), nullptr, true, kReluClamp)) {
        (void)Fail(error_msg, "the feed-forward up projection failed");
        return nullptr;
      }
      return reinterpret_cast<const __half*>(scratch.ffbuf);
    }
  }
  if (!Project(up, x, xf, scratch.ffbuf, tokens, error_msg, final_panel))
    return nullptr;
  StageEnter(Stage::kOther);
  if (!rocm::ClampedSquaredReluToFp16(scratch.ffbuf, scratch.fp16x,
                                      static_cast<std::uint64_t>(tokens) * rows,
                                      kReluClamp, nullptr)) {
    (void)Fail(error_msg, "the feed-forward activation failed");
    return nullptr;
  }
  StageEnter(Stage::kProjections);
  return scratch.fp16x;
}

bool Session::Impl::Cast(const float* x, __half* dst, std::uint32_t tokens,
                         std::uint32_t width, std::string* error_msg) {
  if (x == nullptr || dst == nullptr) {
    return Fail(error_msg, "a half cast has no buffer");
  }
  if (width > scratch.fp16_width) {
    // Fail closed rather than write past the staging row into the next
    // arena buffer.
    return Fail(error_msg, "a half cast is wider than the staging row");
  }
  const std::size_t count = static_cast<std::size_t>(tokens) * width;
  const bool aligned = (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0;
  if (aligned && rocm::CastToFp16Vec8(x, dst, static_cast<std::uint64_t>(count),
                                      nullptr)) {
    return CheckLaunch("the half cast launch", error_msg);
  }
  superroc::hip::LaunchFloatToFp16(x, dst, count, nullptr);
  return CheckLaunch("the half cast launch", error_msg);
}

bool Session::Impl::CheckLaunch(const char* what, std::string* error_msg) {
  const hipError_t status = hipGetLastError();
  if (status == hipSuccess) {
    return true;
  }
  return Fail(error_msg, std::string(what) + ": " + hipGetErrorString(status));
}

void Session::Impl::StartNpu() {
  using superroc::models::qwen38_flash_next::rocm::GateNpu;
  // Six of the nine blocks of 1,024 columns: the GPU has the first three and
  // the other five products of the same rows meanwhile. Seven make the GPU
  // wait, five leave the NPU idle.
  constexpr std::uint32_t kBlock = 1024;
  std::uint32_t blocks = 6;
  if (const char* v = core::GetEnv("SUPERROC_NPU_FFN_SLICES")) {
    blocks = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
  }
  if (blocks == 0 || blocks * kBlock >= rocm::kGdpKWidth) {
    return;
  }
  npu_first = rocm::kGdpKWidth - blocks * kBlock;
  std::vector<GateNpu::Source> keys;
  for (std::uint32_t b = 0; b < config->trunk_block_count; ++b) {
    const LayerWeights& layer = weights->layers[b];
    if (layer.mixer == NemoChonkMixerKind::kGdp) {
      const TensorRef& t = layer.gdp.attn_k;
      const bool fits = t.rows == rocm::kGdpKWidth &&
                        t.cols == config->hidden_size && PanelOf(t) != nullptr;
      const std::size_t row_bytes = superroc::npu::WeightRowBytes(
          static_cast<int>(t.type), config->hidden_size);
      keys.push_back({static_cast<int>(t.type),
                      fits ? static_cast<const std::uint8_t*>(t.data) +
                                 std::size_t{npu_first} * row_bytes
                           : nullptr});
    }
  }
  std::string why;
  gdp_npu =
      GateNpu::Create(keys, config->hidden_size, blocks * kBlock, nullptr, &why,
                      "the keys", std::clamp(widest_pass, 4096U, 16384U));
  if (gdp_npu == nullptr) {
    if (why != "off") {
      std::fprintf(stderr, "superroc: npu prefill off: %s\n", why.c_str());
    }
    return;
  }
  static const bool shared = [] {
    const char* v = core::GetEnv("SUPERROC_NEMO_NPU_SHARED");
    return v == nullptr || std::string_view(v) != "0";
  }();
  if (!shared) {
    return;
  }
  std::vector<NpuPart::Source> ups;
  std::vector<NpuPart::Source> downs;
  const std::uint32_t hidden = config->hidden_size;
  const std::uint32_t wide = widths.shared_ff;
  for (std::uint32_t b = 0; b < config->trunk_block_count; ++b) {
    const LayerWeights& layer = weights->layers[b];
    if (layer.ffn != NemoChonkFfnKind::kMoe) {
      continue;
    }
    const TensorRef& up = layer.mlp.ffn_up_shexp;
    const TensorRef& down = layer.mlp.ffn_down_shexp;
    if (up.rows != wide || up.cols != hidden || down.rows != hidden ||
        down.cols != wide || PanelOf(up) == nullptr) {
      return;
    }
    shared_layers.push_back(up.data);
    ups.push_back({static_cast<int>(up.type), up.data});
    downs.push_back({static_cast<int>(down.type), down.data});
  }
  const std::uint32_t rows = std::clamp(widest_pass, 4096U, 16384U);
  shared_up_npu =
      GateNpu::Create(ups, hidden, wide, nullptr, &why,
                      "the shared experts' up", rows, gdp_npu.get());
  if (shared_up_npu != nullptr) {
    shared_down_npu =
        GateNpu::Create(downs, wide, hidden, nullptr, &why,
                        "the shared experts' down", rows, gdp_npu.get());
  }
  if (shared_down_npu == nullptr) {
    shared_up_npu.reset();
    std::fprintf(stderr,
                 "superroc: npu prefill: the shared experts stay on the GPU: "
                 "%s\n",
                 why.c_str());
  }
}

bool Session::Impl::RunGdp(const GdpWeights& g, RecurrentCache* state,
                           const float* x, float* y, std::uint32_t tokens,
                           std::uint32_t gdp_slot, bool capture,
                           std::string* error_msg, bool x_half) {
  const std::uint32_t hidden = widths.hidden;
  const bool batch = tokens > 1;
  StageEnter(Stage::kProjections);
  if (batch && !capture && !x_half &&
      !Cast(x, scratch.fp16x, tokens, hidden, error_msg)) {
    return false;
  }
  const __half* xf = x_half                ? reinterpret_cast<const __half*>(x)
                     : (batch && !capture) ? scratch.fp16x
                                           : nullptr;
  // Prompt projections stay planar until convolution. Verification
  // needs a separate output row for replay and retains its own buffer.
  float* q = capture ? scratch.conved : scratch.mixed;
  float* k = batch ? q + static_cast<std::size_t>(tokens) * rocm::kGdpQWidth
                   : q + rocm::kGdpQWidth;
  float* v = batch ? k + static_cast<std::size_t>(tokens) * rocm::kGdpKWidth
                   : q + rocm::kGdpVOffset;
  // A small verify pass keeps its projection inputs, so a rejected pass can
  // re-advance the recurrent state over the kept rows without a new trunk
  // pass. The stored rows sit at a fixed 8-row stride per block.
  float* packed_out = scratch.mixed;
  float* beta_in = scratch.beta_in;
  float* alpha_in = scratch.alpha_in;
  if (capture) {
    if (verify_mixed == nullptr || verify_beta == nullptr ||
        verify_alpha == nullptr) {
      return Fail(error_msg, "the verify capture buffer is missing");
    }
    const std::size_t base = static_cast<std::size_t>(gdp_slot) * 8;
    packed_out = verify_mixed + base * rocm::kGdpChannels;
    beta_in = verify_beta + base * rocm::kGdpBetaWidth;
    alpha_in = verify_alpha + base * rocm::kGdpHeads;
  }
  // Decided once for all three tensors: halves only when every one of them
  // takes a qualifying batched route, else the F32 planes as today.
  const void* key_panel = gdp_npu != nullptr && batch && !capture && !pad_rows
                              ? PanelOf(g.attn_k)
                              : nullptr;
  const bool key_on_npu =
      key_panel != nullptr && gdp_npu->Begin(gdp_slot, xf, hidden, tokens);
  const bool half_mixed = batch && !capture && GdpHalfOn() &&
                          HalfOutput(g.attn_q) && HalfOutput(g.attn_k) &&
                          HalfOutput(g.attn_v);
  if (batch && !capture) {
    if (half_mixed) {
      // Same planar element offsets as the F32 planes, half the bytes.
      auto* qh = reinterpret_cast<__half*>(scratch.mixed);
      auto* kh = qh + static_cast<std::size_t>(tokens) * rocm::kGdpQWidth;
      auto* vh = kh + static_cast<std::size_t>(tokens) * rocm::kGdpKWidth;
      if (!Project(g.attn_q, x, xf, reinterpret_cast<float*>(qh), tokens,
                   error_msg, false, true) ||
          !(key_on_npu ? superroc::hip::DensePanelGemmHalf(
                             key_panel, xf, kh, tokens, rocm::kGdpKWidth,
                             hidden, nullptr, true, npu_first)
                       : Project(g.attn_k, x, xf, reinterpret_cast<float*>(kh),
                                 tokens, error_msg, false, true)) ||
          !Project(g.attn_v, x, xf, reinterpret_cast<float*>(vh), tokens,
                   error_msg, false, true)) {
        return false;
      }
    } else if (!Project(g.attn_q, x, xf, q, tokens, error_msg) ||
               !(key_on_npu ? superroc::hip::DensePanelGemm(
                                  key_panel, xf, k, tokens, rocm::kGdpKWidth,
                                  hidden, nullptr, true, 0.0F, npu_first)
                            : Project(g.attn_k, x, xf, k, tokens, error_msg)) ||
               !Project(g.attn_v, x, xf, v, tokens, error_msg)) {
      return false;
    }
    if (!Project(g.ssm_alpha, x, xf, scratch.alpha_in, tokens, error_msg) ||
        !Project(g.ssm_beta, x, xf, scratch.beta_in, tokens, error_msg) ||
        !Project(g.attn_gate, x, xf, scratch.gate, tokens, error_msg)) {
      return false;
    }
  } else if (capture) {
    // The exact small-batch route: the six projections run from the F32
    // rows, each matching the single-token decode GEMV bit for bit, and the
    // raw beta and alpha rows land in the capture buffers for the rollback
    // replay; the front end packs and convolves below.
    static const bool group_six = [] {
      const char* v = core::GetEnv("SUPERROC_NEMO_GROUP_PROJ");
      return v && std::string_view(v) == "1";
    }();
    bool launched = false;
    if (GroupVerifyProjections(tokens, group_six)) {
      const rocm::NcGemvMatrix mats[6] = {
          NcGemvMatrixFor(g.attn_q, x, q),
          NcGemvMatrixFor(g.attn_k, x, k),
          NcGemvMatrixFor(g.attn_v, x, v),
          NcGemvMatrixFor(g.ssm_alpha, x, alpha_in),
          NcGemvMatrixFor(g.ssm_beta, x, beta_in),
          NcGemvMatrixFor(g.attn_gate, x, scratch.gate)};
      launched = rocm::GdpVerifyGroup(mats, tokens, nullptr);
      if (launched && !CheckLaunch("six GDP projections", error_msg))
        return false;
    }
    if (!launched &&
        (!Project(g.attn_q, x, nullptr, q, tokens, error_msg) ||
         !Project(g.attn_k, x, nullptr, k, tokens, error_msg) ||
         !Project(g.attn_v, x, nullptr, v, tokens, error_msg) ||
         !Project(g.ssm_alpha, x, nullptr, alpha_in, tokens, error_msg) ||
         !Project(g.ssm_beta, x, nullptr, beta_in, tokens, error_msg) ||
         !Project(g.attn_gate, x, nullptr, scratch.gate, tokens, error_msg))) {
      return false;
    }
  } else {
    // One token: all six input projections read x and are independent, so
    // they run in a single fused launch that also reads x once.
    const rocm::NcGemvMatrix mats[6] = {
        NcGemvMatrixFor(g.attn_q, x, q),
        NcGemvMatrixFor(g.attn_k, x, k),
        NcGemvMatrixFor(g.attn_v, x, v),
        NcGemvMatrixFor(g.ssm_alpha, x, scratch.alpha_in),
        NcGemvMatrixFor(g.ssm_beta, x, scratch.beta_in),
        NcGemvMatrixFor(g.attn_gate, x, scratch.gate)};
    if (rocm::NcGemvCanFuse(mats, 6)) {
      if (!rocm::NcGemvLaunch(mats, 6, nullptr)) {
        return Fail(error_msg, "the fused delta-rule projection launch failed");
      }
    } else if (!Project(g.attn_q, x, xf, q, tokens, error_msg) ||
               !Project(g.attn_k, x, xf, k, tokens, error_msg) ||
               !Project(g.attn_v, x, xf, v, tokens, error_msg) ||
               !Project(g.ssm_alpha, x, xf, scratch.alpha_in, tokens,
                        error_msg) ||
               !Project(g.ssm_beta, x, xf, scratch.beta_in, tokens,
                        error_msg) ||
               !Project(g.attn_gate, x, xf, scratch.gate, tokens, error_msg)) {
      return false;
    }
  }
  StageEnter(Stage::kGdp);
  const bool epi_half = batch && !capture && ReadsHalves(g.attn_output.type);
  if (capture) {
    // Small verify batches fuse packing, conv+SiLU, the q/k norms, the
    // beta/g scalars and the conv state update into one launch (the packed
    // copy goes to the capture buffer), then walk the per-token recurrence
    // and the epilogue over all rows, each with the same arithmetic order as
    // the single-token decode path.
    rocm::GdpSmallFrontLauncher(q, k, v, F32Of(g.ssm_conv1d), state->conv,
                                beta_in, alpha_in, F32Of(g.ssm_dt),
                                F32Of(g.ssm_a), packed_out, scratch.mixed,
                                state->conv, scratch.beta_in, scratch.g,
                                static_cast<int>(tokens), nullptr, fork_leaf);
    if (!CheckLaunch("the delta-rule front-end launch", error_msg)) {
      return false;
    }
    rocm::GdpRecurrentLauncher(scratch.mixed, scratch.beta_in, scratch.g,
                               state->delta, scratch.o,
                               static_cast<int>(tokens), nullptr, fork_leaf);
    if (!CheckLaunch("the delta-rule recurrence launch", error_msg)) {
      return false;
    }
    rocm::GdpEpilogueLauncher(scratch.o, scratch.gate, F32Of(g.ssm_norm),
                              scratch.epi, static_cast<int>(tokens), nullptr);
    if (!CheckLaunch("the delta-rule epilogue launch", error_msg)) {
      return false;
    }
  } else if (batch) {
    // Prompt path: the one-pass front end writes the packed planes into the
    // convolution buffer (the packed bytes fit inside its float rows), and
    // the chunked recurrence folds the epilogue in, writing the gated,
    // normalized rows straight to the epilogue buffer.
    const std::size_t conved_bytes =
        static_cast<std::size_t>(tokens) * rocm::kGdpChannels * sizeof(float);
    if (rocm::GdpPackedBytes(static_cast<int>(tokens)) > conved_bytes) {
      return Fail(error_msg,
                  "the packed delta-rule rows exceed the convolution buffer");
    }
    auto* packed = reinterpret_cast<__half*>(scratch.conved);
    // The key plane starts at the same element in halves as in floats.
    if (key_on_npu &&
        !(half_mixed
              ? gdp_npu->FinishHalf(
                    reinterpret_cast<__half*>(scratch.mixed) +
                        static_cast<std::size_t>(tokens) * rocm::kGdpQWidth +
                        npu_first,
                    rocm::kGdpKWidth)
              : gdp_npu->Finish(k + npu_first, rocm::kGdpKWidth))) {
      return Fail(error_msg, "the NPU's part of a key product did not arrive");
    }
    rocm::GdpPlanePrepLauncher(scratch.mixed, F32Of(g.ssm_conv1d), state->conv,
                               scratch.beta_in, scratch.alpha_in,
                               F32Of(g.ssm_dt), F32Of(g.ssm_a), packed,
                               state->conv, scratch.beta_in, scratch.g,
                               static_cast<int>(tokens), nullptr, half_mixed);
    if (!CheckLaunch("the delta-rule convolution launch", error_msg)) {
      return false;
    }
    rocm::GdpChunkPrefillLauncher(packed, scratch.beta_in, scratch.g, nullptr,
                                  nullptr, state->delta, scratch.o, nullptr,
                                  static_cast<int>(tokens), nullptr);
    if (!CheckLaunch("the delta-rule recurrence launch", error_msg)) {
      return false;
    }
    rocm::GdpEpilogueLauncher(scratch.o, scratch.gate, F32Of(g.ssm_norm),
                              scratch.epi, static_cast<int>(tokens), nullptr,
                              epi_half);
    if (!CheckLaunch("the delta-rule epilogue launch", error_msg)) {
      return false;
    }
  } else {
    if (!rocm::GdpFrontFused(scratch.mixed, F32Of(g.ssm_conv1d), state->conv,
                             scratch.conved, scratch.beta_in, scratch.alpha_in,
                             F32Of(g.ssm_dt), F32Of(g.ssm_a), scratch.beta_in,
                             scratch.g, nullptr)) {
      return Fail(error_msg, "the delta-rule front-end launch failed");
    }
    if (!rocm::GdpRecurrentEpilogue(scratch.conved, scratch.beta_in, scratch.g,
                                    state->delta, scratch.gate,
                                    F32Of(g.ssm_norm), scratch.epi, nullptr)) {
      return Fail(error_msg, "the delta-rule recurrence launch failed");
    }
  }
  StageEnter(Stage::kProjections);
  if (batch && !capture && !epi_half &&
      !Cast(scratch.epi, scratch.fp16x, tokens, rocm::kGdpGateWidth,
            error_msg)) {
    return false;
  }
  return Project(g.attn_output, scratch.epi,
                 epi_half ? reinterpret_cast<const __half*>(scratch.epi)
                 : (batch && !capture) ? scratch.fp16x
                                       : nullptr,
                 y, tokens, error_msg);
}

bool Session::Impl::RunDsa(const DsaWeights& d, AttentionCache* cache,
                           const float* x, float* y, std::uint32_t tokens,
                           std::uint32_t start_pos, std::string* error_msg,
                           bool capture) {
  const std::uint32_t hidden = widths.hidden;
  const float lne = config->layer_norm_eps;
  const bool batch = tokens > 1;
  const bool prompt = tokens > kPrefillTokens;
  const std::uint32_t context = start_pos + tokens;
  StageEnter(Stage::kProjections);
  if (batch && !capture && !Cast(x, scratch.fp16x, tokens, hidden, error_msg)) {
    return false;
  }
  const __half* xf = (batch && !capture) ? scratch.fp16x : nullptr;
  if (batch) {
    bool launched = false;
    static const bool grouped = [] {
      const char* e = core::GetEnv("SUPERROC_NEMO_GROUP_DSA");
      return e && std::string_view(e) == "1";
    }();
    if (capture && GroupVerifyProjections(tokens, grouped)) {
      const rocm::NcGemvMatrix mats[4] = {
          NcGemvMatrixFor(d.attn_q, x, scratch.qdsa),
          NcGemvMatrixFor(d.attn_k, x, scratch.kdsa),
          NcGemvMatrixFor(d.attn_v, x, scratch.vdsa),
          NcGemvMatrixFor(d.indexer_attn_k, x, scratch.kraw)};
      launched = rocm::VerifyInputGroup(mats, 4, tokens, nullptr);
      if (launched && !CheckLaunch("grouped DSA", error_msg))
        return false;
    }
    if (!launched &&
        (!Project(d.attn_q, x, xf, scratch.qdsa, tokens, error_msg) ||
         !Project(d.attn_k, x, xf, scratch.kdsa, tokens, error_msg) ||
         !Project(d.attn_v, x, xf, scratch.vdsa, tokens, error_msg) ||
         !Project(d.indexer_attn_k, x, xf, scratch.kraw, tokens, error_msg))) {
      return false;
    }
  } else {
    // One token: the four attention input projections read the same x.
    const rocm::NcGemvMatrix mats[4] = {
        NcGemvMatrixFor(d.attn_q, x, scratch.qdsa),
        NcGemvMatrixFor(d.attn_k, x, scratch.kdsa),
        NcGemvMatrixFor(d.attn_v, x, scratch.vdsa),
        NcGemvMatrixFor(d.indexer_attn_k, x, scratch.kraw)};
    if (rocm::NcGemvCanFuse(mats, 4)) {
      if (!rocm::NcGemvLaunch(mats, 4, nullptr)) {
        return Fail(error_msg, "the fused attention projection launch failed");
      }
    } else if (!Project(d.attn_q, x, xf, scratch.qdsa, tokens, error_msg) ||
               !Project(d.attn_k, x, xf, scratch.kdsa, tokens, error_msg) ||
               !Project(d.attn_v, x, xf, scratch.vdsa, tokens, error_msg) ||
               !Project(d.indexer_attn_k, x, xf, scratch.kraw, tokens,
                        error_msg)) {
      return false;
    }
  }
  StageEnter(Stage::kDsa);
  if (!rocm::DsaIndexerKey(scratch.kraw, F32Of(d.indexer_k_norm),
                           F32Of(d.indexer_k_norm_bias), cache->indexer, tokens,
                           start_pos, lne, nullptr)) {
    return Fail(error_msg, "the indexer key append failed");
  }
  if (!rocm::DsaKvAppend(scratch.kdsa, scratch.vdsa, cache->k, cache->v, tokens,
                         start_pos, nullptr)) {
    return Fail(error_msg, "the attention cache append failed");
  }
  // Past the indexer threshold each query keeps only its highest-scoring keys.
  const bool sparse = context > rocm::kDsaTopK;
  if (sparse) {
    if (!rocm::LayerNorm(x, F32Of(d.indexer_q_norm),
                         F32Of(d.indexer_q_norm_bias), scratch.tmp1, tokens,
                         hidden, lne, nullptr)) {
      return Fail(error_msg, "the indexer query LayerNorm failed");
    }
    // The score weights read the unnormalized row; the query reads the
    // normalized one, so the two projections cannot share the half staging.
    StageEnter(Stage::kProjections);
    // A one-bit weight change can change the last key in the sparse list.
    // Keep decode's reduction order for verification, even across a pair.
    static const bool exact_index = [] {
      const char* flag = core::GetEnv("SUPERROC_NEMO_INDEX_EXACT");
      return flag && std::string_view(flag) == "1";
    }();
    if (exact_index && capture && batch && !prompt) {
      if (d.indexer_proj.type != GgmlType::kF32 ||
          d.indexer_proj.cols != hidden ||
          d.indexer_proj.rows != rocm::kDsaIndexerHeads ||
          !superroc::hip::TryLaunchExactF32Rows(
              d.indexer_proj.data, x, scratch.wI, tokens,
              rocm::kDsaIndexerHeads, hidden, nullptr)) {
        return Fail(error_msg, "the exact indexer shape is unsupported");
      }
      if (!CheckLaunch("the exact indexer projection", error_msg))
        return false;
    } else if (!Project(d.indexer_proj, x, xf, scratch.wI, tokens, error_msg)) {
      return false;
    }
    if (batch && !capture &&
        !Cast(scratch.tmp1, scratch.fp16x, tokens, hidden, error_msg)) {
      return false;
    }
    if (!Project(d.indexer_attn_q_b, scratch.tmp1,
                 (batch && !capture) ? scratch.fp16x : nullptr, scratch.qI,
                 tokens, error_msg)) {
      return false;
    }
    StageEnter(Stage::kDsa);
    const float weight_scale =
        1.0F / std::sqrt(static_cast<float>(rocm::kDsaIndexerDim *
                                            rocm::kDsaIndexerHeads));
    if (!rocm::Scale(
            scratch.wI,
            static_cast<std::uint64_t>(tokens) * rocm::kDsaIndexerHeads,
            weight_scale, nullptr)) {
      return Fail(error_msg, "the indexer weight scale failed");
    }
    if (prompt) {
      const char* causal = core::GetEnv("SUPERROC_NEMO_CAUSAL_SCORES");
      if (!rocm::DsaPrefillIndexerSelect(
              scratch.qI, scratch.wI, cache->indexer, scratch.mixed,
              scratch.mixed_floats, scratch.keyidx, scratch.keycnt, tokens,
              start_pos, context, nullptr,
              causal && std::string_view(causal) == "1")) {
        return Fail(error_msg, "the indexer prefill top-k failed");
      }
    } else if (!rocm::DsaIndexerTopK(scratch.qI, scratch.wI, cache->indexer,
                                     tokens, start_pos, context, scratch.keyidx,
                                     scratch.keycnt, nullptr)) {
      return Fail(error_msg, "the indexer top-k failed");
    }
  }
  bool attended = false;
  if (!prompt) {
    attended = rocm::DsaAttention(
        scratch.qdsa, cache->k, cache->v, scratch.attnout, tokens, start_pos,
        context, sparse ? scratch.keyidx : nullptr,
        sparse ? scratch.keycnt : nullptr, sparse ? rocm::kDsaTopK : 0U,
        nullptr, capture && fork_leaf);
  } else if (sparse) {
    attended = rocm::DsaPrefillAttentionSparse(
        scratch.qdsa, cache->k, cache->v, scratch.keyidx, scratch.keycnt,
        scratch.attnout, tokens, start_pos, context, nullptr);
  } else {
    attended = rocm::DsaPrefillAttentionDense(scratch.qdsa, cache->k, cache->v,
                                              scratch.attnout, tokens,
                                              start_pos, context, nullptr);
  }
  if (!attended) {
    return Fail(error_msg, "the sparse attention failed");
  }
  StageEnter(Stage::kProjections);
  if (batch && !capture &&
      !Cast(scratch.attnout, scratch.fp16x, tokens,
            rocm::kDsaHeads * rocm::kDsaHeadDim, error_msg)) {
    return false;
  }
  return Project(d.attn_output, scratch.attnout,
                 (batch && !capture) ? scratch.fp16x : nullptr, y, tokens,
                 error_msg);
}

bool Session::Impl::RunStockMoe(const FfnWeights& m, std::uint32_t tokens,
                                bool route_first, std::string* error_msg) {
  const std::uint32_t topk = config->expert_used_count;
  if (!stock_ready) {
    std::string error;
    if (!quant::StockExpertsInit(
            &stock_experts, 1024, topk, config->expert_count,
            static_cast<std::uint32_t>(m.ffn_up_exps.cols),
            static_cast<std::uint32_t>(m.ffn_up_exps.rows),
            static_cast<std::uint32_t>(m.ffn_down_exps.rows),
            static_cast<std::uint32_t>(m.ffn_down_exps.cols), false, nullptr,
            &error)) {
      return Fail(error_msg, "the stock expert scratch failed: " + error);
    }
    stock_ready = true;
  }
  if (route_first) {
    // A prompt routes for main layers only: the draft block never prompts.
    // The host reads the ids below, so slots keep their id with weight 0.
    if (!rocm::MoeRouter(scratch.sc, F32Of(m.ffn_gate_inp),
                         F32Of(m.exp_probs_b), scratch.ids, scratch.moew,
                         tokens, nullptr, ExpertFloor(), false)) {
      return Fail(error_msg, "the mixture router failed");
    }
  }
  const std::size_t nslots = static_cast<std::size_t>(tokens) * topk;
  std::vector<std::int32_t> host_ids(nslots);
  std::vector<float> host_weights(nslots);
  if (hipMemcpy(host_ids.data(), scratch.ids, nslots * sizeof(std::int32_t),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(host_weights.data(), scratch.moew, nslots * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying the routed ids"));
  }
  quant::StockExpertsRunArgs args;
  args.up.data = m.ffn_up_exps.data;
  args.up.type = m.ffn_up_exps.type;
  args.up.rows = m.ffn_up_exps.rows;
  args.up.cols = m.ffn_up_exps.cols;
  args.down.data = m.ffn_down_exps.data;
  args.down.type = m.ffn_down_exps.type;
  args.down.rows = m.ffn_down_exps.rows;
  args.down.cols = m.ffn_down_exps.cols;
  args.ids_host = host_ids.data();
  args.weights_host = host_weights.data();
  args.rows_device = scratch.z;
  args.rows = tokens;
  args.slots = topk;
  args.n_experts = config->expert_count;
  args.out_device = scratch.r;
  args.activation = quant::StockActivation::kClampedRelu;
  args.norm_gain_device = F32Of(m.ffn_routed_norm);
  args.norm_eps = config->rms_eps;
  args.stream = nullptr;
  std::string error;
  if (!quant::StockExpertsRun(&stock_experts, args, &error)) {
    return Fail(error_msg, "the routed expert pass failed: " + error);
  }
  return true;
}

bool Session::Impl::RunMoe(const FfnWeights& m, const float* x, const float* sc,
                           float* y, std::uint32_t tokens,
                           std::string* error_msg, bool decode_fast,
                           bool capture, bool x_half, bool sc_half,
                           bool draft) {
  const std::uint32_t hidden = widths.hidden;
  const std::uint32_t shared_ff =
      static_cast<std::uint32_t>(m.ffn_up_shexp.rows);
  const bool batch = tokens > 1;
  const bool prompt = tokens > kPrefillTokens;
  // The router and the latent projection read the pre-attention row. The
  // grouped prefill path runs its own router over the whole batch, so the
  // per-token router is only needed on the decode path.
  StageEnter(Stage::kProjections);
  if (batch && !capture && !sc_half &&
      !Cast(sc, scratch.fp16x, tokens, hidden, error_msg)) {
    return false;
  }
  // MXFP4 experts run on this family's own kernels; every other served type
  // runs the shared expert path with this layer's own ids and weights.
  const bool own_kernels =
      ExpertPathFor(m.ffn_up_exps.type, m.ffn_down_exps.type) ==
      ExpertPath::kOwnKernels;
  StageEnter(Stage::kMoe);
  if (!prompt) {
    // The floor is for main layers only, never the draft block. Ids leave
    // out (-2) only where this file's own routed kernels read them next:
    // the grouped prefill keeps every id (a -2 has no expert row there)
    // and the shared expert path reads ids on the host. Elsewhere a floored
    // slot keeps its id with weight 0.
    const float floor = draft ? 0.0f : ExpertFloor();
    const bool leave_out = !draft && floor > 0.0f && own_kernels &&
                           tokens <= rocm::kMoeRoutedFastTokens;
    bool routed = false;
    if (decode_fast && tokens == 1) {
      const float* gate = F32Of(m.ffn_gate_inp);
      const __half* gate_fp16 = nullptr;
      for (const auto& entry : router_fp16) {
        if (entry.first == gate) {
          gate_fp16 = static_cast<const __half*>(entry.second);
          break;
        }
      }
      routed = rocm::MoeRouterDecode(sc, gate, gate_fp16, F32Of(m.exp_probs_b),
                                     scratch.ids, scratch.moew, nullptr, floor,
                                     leave_out);
    } else if (capture) {
      // Share gate reads across verification rows. Each row still
      // rechecks its own top-k boundary in FP32.
      const float* gate = F32Of(m.ffn_gate_inp);
      const __half* gate_fp16 = nullptr;
      for (const auto& entry : router_fp16) {
        if (entry.first == gate) {
          gate_fp16 = static_cast<const __half*>(entry.second);
          break;
        }
      }
      // tmp1 is dead after the attention query and before the final
      // head read. One hidden row fits the probability and biased scores.
      if (gate_fp16 && (tokens == 2 || tokens == 3 || FourRows(tokens)) &&
          hidden >= 2 * rocm::kMoeExperts) {
        if (!rocm::MoeRouterVerify(sc, gate, gate_fp16, F32Of(m.exp_probs_b),
                                   scratch.ids, scratch.moew, scratch.tmp1,
                                   tokens, nullptr, floor, leave_out))
          return Fail(error_msg, "the batched verification router failed");
      } else {
        for (std::uint32_t row = 0; row < tokens; ++row) {
          if (!rocm::MoeRouterDecode(
                  sc + static_cast<std::size_t>(row) * hidden, gate, gate_fp16,
                  F32Of(m.exp_probs_b),
                  scratch.ids + static_cast<std::size_t>(row) * rocm::kMoeTopK,
                  scratch.moew + static_cast<std::size_t>(row) * rocm::kMoeTopK,
                  nullptr, floor, leave_out)) {
            return Fail(error_msg, "the mixture router failed");
          }
        }
      }
      routed = true;
    } else {
      routed = rocm::MoeRouter(sc, F32Of(m.ffn_gate_inp), F32Of(m.exp_probs_b),
                               scratch.ids, scratch.moew, tokens, nullptr,
                               floor, leave_out);
    }
    if (!routed) {
      return Fail(error_msg, "the mixture router failed");
    }
  }
  StageEnter(Stage::kProjections);
  // The shared expert reads the post-attention row. A prompt pass hands its
  // activation on as halves.
  const __half* shared_act = nullptr;
  bool scored = false;  // the work record holds the router's ranking
  // The NPU starts on the shared expert as soon as its input row is there.
  const int npu_layer =
      prompt && !capture && own_kernels && x_half ? SharedLayer(m) : -1;
  const bool shared_npu =
      npu_layer >= 0 &&
      shared_up_npu->Begin(static_cast<std::size_t>(npu_layer), x, hidden,
                           tokens);
  bool down_npu = false;
  if (batch) {
    bool launched = false;
    static const bool grouped = [] {
      const char* e = core::GetEnv("SUPERROC_NEMO_GROUP_SHARED");
      return e && std::string_view(e) == "1";
    }();
    if (capture && GroupVerifyProjections(tokens, grouped)) {
      const rocm::NcGemvMatrix mats[2] = {
          NcGemvMatrixFor(m.ffn_latent_down, sc, scratch.z),
          NcGemvMatrixFor(m.ffn_up_shexp, x, scratch.ffbuf)};
      launched = rocm::VerifyInputGroup(mats, 2, tokens, nullptr);
      if (launched && !CheckLaunch("grouped shared expert", error_msg))
        return false;
    }
    const __half* shf = capture   ? nullptr
                        : sc_half ? scratch.sc_half
                                  : scratch.fp16x;
    if (!launched &&
        !Project(m.ffn_latent_down, sc, shf, scratch.z, tokens, error_msg)) {
      return false;
    }
    if (!capture) {
      // The router ranks the experts from the same halves.
      const void* gate = prompt && own_kernels && tokens >= kRouterPanelRows
                             ? PanelOf(m.ffn_gate_inp)
                             : nullptr;
      if (gate != nullptr) {
        StageEnter(Stage::kMoe);
        if (!superroc::hip::DensePanelGemm(
                gate, shf,
                rocm::MoePrefillMakeWork(scratch.mixed, tokens).logits, tokens,
                rocm::kMoeExperts, rocm::kMoeRouterIn, nullptr, true))
          return Fail(error_msg, "the prompt router failed");
        StageEnter(Stage::kProjections);
        scored = true;
      }
      if (!x_half && !Cast(x, scratch.fp16x, tokens, hidden, error_msg)) {
        return false;
      }
      if (!shared_npu) {
        shared_act = ProjectUp(
            m.ffn_up_shexp, m.ffn_down_shexp, x,
            x_half ? reinterpret_cast<const __half*>(x) : scratch.fp16x, tokens,
            error_msg);
        if (shared_act == nullptr)
          return false;
      }
    } else if (!launched && !Project(m.ffn_up_shexp, x, nullptr, scratch.ffbuf,
                                     tokens, error_msg)) {
      return false;
    }
  } else {
    // One token: both projections are independent of each other and of what
    // follows the activation, so they run in one fused launch.
    const rocm::NcGemvMatrix mats[2] = {
        NcGemvMatrixFor(m.ffn_latent_down, sc, scratch.z),
        NcGemvMatrixFor(m.ffn_up_shexp, x, scratch.ffbuf)};
    if (rocm::NcGemvCanFuse(mats, 2)) {
      if (!rocm::NcGemvLaunch(mats, 2, nullptr)) {
        return Fail(error_msg, "the fused mixture projection launch failed");
      }
    } else if (!Project(m.ffn_latent_down, sc, nullptr, scratch.z, tokens,
                        error_msg) ||
               !Project(m.ffn_up_shexp, x, nullptr, scratch.ffbuf, tokens,
                        error_msg)) {
      return false;
    }
  }
  StageEnter(Stage::kMoe);
  if (shared_act == nullptr && !shared_npu &&
      !rocm::ClampedSquaredRelu(scratch.ffbuf,
                                static_cast<std::uint64_t>(tokens) * shared_ff,
                                kReluClamp, nullptr)) {
    return Fail(error_msg, "the shared-expert activation failed");
  }
  StageEnter(Stage::kProjections);
  if (!shared_npu && !Project(m.ffn_down_shexp, scratch.ffbuf, shared_act,
                              scratch.shared, tokens, error_msg)) {
    return false;
  }
  // Between the routed experts' two products the up rows arrive, pass the
  // activation and go back for the down product.
  auto* const npu_act = reinterpret_cast<__half*>(scratch.ffbuf);
  std::function<bool()> hand_over;
  if (shared_npu) {
    hand_over = [&] {
      if (!shared_up_npu->FinishSquaredRelu(npu_act, shared_ff, kReluClamp)) {
        return false;
      }
      down_npu = shared_down_npu->Begin(static_cast<std::size_t>(npu_layer),
                                        npu_act, shared_ff, tokens);
      return true;
    };
  }
  StageEnter(Stage::kMoe);
  const bool stock_served =
      !own_kernels &&
      quant::StockExpertsTypeServed(m.ffn_up_exps.type, m.ffn_up_exps.rows,
                                    m.ffn_up_exps.cols) &&
      quant::StockExpertsTypeServed(m.ffn_down_exps.type, m.ffn_down_exps.rows,
                                    m.ffn_down_exps.cols);
  if (!own_kernels && !stock_served) {
    return Fail(error_msg,
                "the routed experts store an unserved format: ffn_up_exps is " +
                    std::string(core::ToString(m.ffn_up_exps.type)) +
                    ", ffn_down_exps is " +
                    std::string(core::ToString(m.ffn_down_exps.type)) + "; " +
                    kExpertTypesText);
  }
  if (!own_kernels) {
    if (!RunStockMoe(m, tokens, prompt, error_msg)) {
      return false;
    }
  } else if (prompt) {
    // The prompt router reads the same f16 gate copy as the decode router
    // (made at load), so prompt and decode pick experts from equal scores.
    const float* gate_f32 = F32Of(m.ffn_gate_inp);
    const std::uint16_t* gate_f16 = nullptr;
    for (const auto& entry : router_fp16) {
      if (entry.first == gate_f32) {
        gate_f16 = static_cast<const std::uint16_t*>(entry.second);
        break;
      }
    }
    if (gate_f16 == nullptr) {
      return Fail(error_msg, "the router's f16 gate copy is missing");
    }
    const auto select = [&](const void* ptr) -> const void* {
      if (expert_panels.empty())
        return ptr;
      for (auto [key, value] : expert_panels)
        if (key == ptr)
          return value;
      return nullptr;
    };
    if (!rocm::MoePrefill(
            sc, gate_f16, F32Of(m.exp_probs_b), scratch.z,
            select(m.ffn_up_exps.data), select(m.ffn_down_exps.data),
            F32Of(m.ffn_routed_norm), scratch.r, tokens, config->rms_eps,
            scratch.mixed, scratch.mixed_floats * sizeof(float), nullptr,
            !expert_panels.empty(), scored, draft ? 0.0f : ExpertFloor(),
            hand_over)) {
      return Fail(error_msg, "the grouped-expert prefill failed");
    }
  } else if (!rocm::MoeRouted(scratch.z, scratch.ids, scratch.moew,
                              m.ffn_up_exps.data, m.ffn_down_exps.data,
                              F32Of(m.ffn_routed_norm), scratch.r, tokens,
                              config->rms_eps, nullptr, capture && dedup)) {
    return Fail(error_msg, "the routed expert pass failed");
  }
  StageEnter(Stage::kProjections);
  if (batch && !capture &&
      !Cast(scratch.r, scratch.fp16x, tokens, rocm::kMoeLatent, error_msg)) {
    return false;
  }
  if (!Project(m.ffn_latent_up, scratch.r,
               (batch && !capture) ? scratch.fp16x : nullptr, y, tokens,
               error_msg)) {
    return false;
  }
  if (shared_npu) {
    if (down_npu ? !shared_down_npu->Finish(scratch.shared, hidden)
                 : !Project(m.ffn_down_shexp, nullptr, npu_act, scratch.shared,
                            tokens, error_msg)) {
      return Fail(error_msg, "the shared expert did not arrive from the NPU");
    }
  }
  StageEnter(Stage::kMoe);
  if (decode_fast) {
    // The fused decode caller folds this add into the following
    // stream write+read launch (its residual argument), so no launch here.
    return true;
  }
  superroc::hip::LaunchBatchedResidualAdd(y, scratch.shared, y, tokens, hidden,
                                          nullptr);
  return CheckLaunch("the shared-expert residual launch", error_msg);
}

bool Session::Impl::RunDense(const FfnWeights& m, const float* x, float* y,
                             std::uint32_t tokens, std::string* error_msg,
                             bool capture, bool final_panel, bool x_half) {
  const std::uint32_t hidden = widths.hidden;
  const std::uint32_t ff = static_cast<std::uint32_t>(m.ffn_up.rows);
  const bool batch = tokens > 1;
  StageEnter(Stage::kProjections);
  if (batch && !capture) {
    if (!x_half && !Cast(x, scratch.fp16x, tokens, hidden, error_msg)) {
      return false;
    }
    const __half* act =
        ProjectUp(m.ffn_up, m.ffn_down, x,
                  x_half ? reinterpret_cast<const __half*>(x) : scratch.fp16x,
                  tokens, error_msg, final_panel);
    return act != nullptr && Project(m.ffn_down, scratch.ffbuf, act, y, tokens,
                                     error_msg, final_panel);
  }
  if (!Project(m.ffn_up, x, nullptr, scratch.ffbuf, tokens, error_msg,
               final_panel)) {
    return false;
  }
  StageEnter(Stage::kOther);
  if (!rocm::ClampedSquaredRelu(scratch.ffbuf,
                                static_cast<std::uint64_t>(tokens) * ff,
                                kReluClamp, nullptr)) {
    return Fail(error_msg, "the feed-forward activation failed");
  }
  StageEnter(Stage::kProjections);
  return Project(m.ffn_down, scratch.ffbuf, nullptr, y, tokens, error_msg,
                 final_panel);
}

bool Session::Impl::StoreDump(const float* streams, std::size_t stream_rows,
                              const float* a, const float* sc, const float* y,
                              std::uint32_t layer, std::string* error_msg) {
  const std::size_t hidden = widths.hidden;
  Dump next;
  next.a.resize(hidden);
  next.sc.resize(hidden);
  next.y.resize(hidden);
  next.streams.resize(stream_rows * hidden);
  if (hipMemcpy(next.a.data(), a, hidden * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(next.y.data(), y, hidden * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(next.streams.data(), streams,
                next.streams.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying a recorded block"));
  }
  if (sc == nullptr) {
    // A block without a mixture reads no second row; the reference records
    // zeros there, and so does the capture.
    std::fill(next.sc.begin(), next.sc.end(), 0.0F);
  } else if (hipMemcpy(next.sc.data(), sc, hidden * sizeof(float),
                       hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying a recorded mixture read"));
  }
  next.layer = layer;
  next.valid = true;
  dump = std::move(next);
  return true;
}

bool Session::Impl::Forward(std::span<const std::uint32_t> tokens,
                            std::uint32_t start_pos, bool keep_rows,
                            ForwardOutput* out, std::string* error_msg,
                            bool all_row_logits, bool copy_logits,
                            std::vector<std::uint32_t>* argmax_out,
                            bool device_rows, float shortlist_margin) {
  if (out == nullptr || tokens.empty()) {
    return Fail(error_msg, "the forward pass has no output or no token");
  }
  out->logits.clear();
  out->hidden.clear();
  out->rows.clear();
  if (argmax_out != nullptr) {
    argmax_out->clear();
  }
  const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
  // A small multi-row trunk pass (the verify pass) captures each
  // gated-delta-product block's projection inputs for rollback replay.
  const bool capture = all_row_logits && count >= 2 && count <= 8;
  std::uint32_t gdp_slot = 0;
  const Weights& w = *weights;
  const NemoChonkConfig& c = *config;
  const std::uint32_t hidden = widths.hidden;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (tokens[i] >= widths.vocab) {
      return Fail(error_msg, "token " + std::to_string(tokens[i]) +
                                 " is outside the vocabulary");
    }
  }
  if (!BuildWork(count, error_msg)) {
    return false;
  }
  Scratch& s = scratch;
  StageReset();
  StageEnter(Stage::kOther);

  // One embedding row per stream, written in token-major stream order: the
  // lookup sees three ids per token and fills [tokens][3][hidden] directly.
  std::vector<std::uint32_t> ids(static_cast<std::size_t>(count) * 3);
  for (std::uint32_t t = 0; t < count; ++t) {
    ids[t * 3 + 0] = tokens[t];
    ids[t * 3 + 1] = tokens[t];
    ids[t * 3 + 2] = tokens[t];
  }
  std::optional<superroc::hip::DirectStep> direct_step;
  if (count <= 16)
    direct_step.emplace(nullptr);
  if (hipMemcpy(s.ids3, ids.data(), ids.size() * sizeof(std::uint32_t),
                hipMemcpyHostToDevice) != hipSuccess) {
    return Fail(error_msg, HipError("copying the token ids"));
  }
  superroc::hip::LaunchBatchedEmbeddingLookup(
      w.token_embd.data, w.token_embd.type, s.ids3, s.streams,
      static_cast<std::size_t>(count) * 3, hidden, nullptr);
  if (!CheckLaunch("the embedding launch", error_msg)) {
    return false;
  }
  images.Inject(s.streams, start_pos, count, hidden, 3, nullptr);

  // Prompt passes over 8 rows may carry the streams as bfloat16 in the
  // first half of the same buffer; 1 to 8 rows stay F32 as today. The
  // embedding and picture rows above are F32, so pack once here.
  const bool hc_bf16 =
      HcBf16On() && count > kPrefillTokens && hidden == rocm::kHcHidden;
  if (hc_bf16 && !rocm::HcStreamsPackBf16(s.streams, count, hidden, nullptr)) {
    return Fail(error_msg, "the stream pack failed");
  }

  const float* head_row = s.hfin;
  if (!dump_layer.has_value() && (capture || !all_row_logits)) {
    // For all normal passes, every stream write is immediately followed by a
    // read of the streams it just updated (the FFN read, the next layer's
    // attention read, or the head read), so each pair runs as one fused
    // launch and the updated rows stay in registers between the two.
    const LayerWeights& first = w.layers[0];
    StageEnter(Stage::kStreams);
    if (first.ffn == NemoChonkFfnKind::kMoe) {
      if (!rocm::HcRead2(s.streams, F32Of(first.attn_hc.read.tensor),
                         F32Of(first.attn_norm.tensor), s.a,
                         F32Of(first.hc_moe_read.tensor),
                         F32Of(first.mlp.ffn_pre_exp_norm.tensor), s.sc, count,
                         hidden, c.rms_eps, nullptr, hc_bf16)) {
        return Fail(error_msg, "the stream read failed at block 0");
      }
    } else if (!rocm::HcRead(s.streams, F32Of(first.attn_hc.read.tensor),
                             F32Of(first.attn_norm.tensor), s.a, count, hidden,
                             c.rms_eps, nullptr, hc_bf16)) {
      return Fail(error_msg, "the stream read failed at block 0");
    }
    // A prompt pass that reads a row only as halves gets halves from the read
    // itself, not floats and a cast after it.
    const bool halves =
        count > kPrefillTokens && !capture && hidden == rocm::kHcHidden;
    bool a_half = false, sc_half = false;
    const auto next_read = [&](const float* mix, const float* inject,
                               const float* u_row, const float* residual,
                               std::uint32_t next_block) -> bool {
      const LayerWeights& nl = w.layers[next_block];
      a_half =
          halves && nl.mixer == NemoChonkMixerKind::kGdp && ReadsHalves(nl.gdp);
      const std::string where = "block " + std::to_string(next_block);
      if (nl.ffn == NemoChonkFfnKind::kMoe) {
        sc_half = halves;
        if (!rocm::HcWriteRead2(
                s.streams, mix, inject, u_row, F32Of(nl.attn_hc.read.tensor),
                F32Of(nl.attn_norm.tensor), s.a, F32Of(nl.hc_moe_read.tensor),
                F32Of(nl.mlp.ffn_pre_exp_norm.tensor), s.sc, count, hidden,
                c.rms_eps, nullptr, residual, a_half,
                sc_half ? s.sc_half : nullptr, hc_bf16)) {
          return Fail(error_msg, "the stream read failed at " + where);
        }
        return true;
      }
      if (!rocm::HcWriteRead(s.streams, mix, inject, u_row,
                             F32Of(nl.attn_hc.read.tensor),
                             F32Of(nl.attn_norm.tensor), s.a, count, hidden,
                             c.rms_eps, nullptr, residual, a_half, hc_bf16)) {
        return Fail(error_msg, "the stream read failed at " + where);
      }
      return true;
    };
    const auto head_read = [&](const float* mix, const float* inject,
                               const float* u_row,
                               const float* residual) -> bool {
      float* dst = s.tmp1;
      if (!rocm::HcWriteRead(s.streams, mix, inject, u_row,
                             F32Of(w.hc_head_read.tensor),
                             F32Of(w.output_norm.tensor), dst, count, hidden,
                             c.rms_eps, nullptr, residual, false, hc_bf16)) {
        return Fail(error_msg, "the head stream read failed");
      }
      head_row = dst + static_cast<std::size_t>(count - 1) * hidden;
      return true;
    };
    for (std::uint32_t b = 0; b < c.trunk_block_count; ++b) {
      const LayerWeights& l = w.layers[b];
      const std::string where = "block " + std::to_string(b);
      if (l.mixer == NemoChonkMixerKind::kGdp) {
        if (!RunGdp(l.gdp, &recurrent[b], s.a, s.y, count, gdp_slot, capture,
                    error_msg, a_half)) {
          return false;
        }
        ++gdp_slot;
      } else if (!RunDsa(l.dsa, &attention[b], s.a, s.y, count, start_pos,
                         error_msg, capture)) {
        return false;
      }
      StageEnter(Stage::kStreams);
      const bool has_next = b + 1 < c.trunk_block_count;
      // The mixer has already appended the complete KV / recurrent state.
      // In a final dense block there is no token mixing left. Only a
      // caller requesting all hidden rows can observe the earlier outputs.
      // Stay on the same FP4 panel path, including its accumulation order.
      constexpr unsigned tail = 256;
      static const bool trim_last = [] {
        const char* e = core::GetEnv("SUPERROC_NEMO_LAST_DENSE");
        return e && std::string_view(e) == "1";
      }();
      if (trim_last && !has_next && !keep_rows && !all_row_logits &&
          l.ffn == NemoChonkFfnKind::kDense && count >= 4096 &&
          count % 256 == 0 && hidden == 3072 && l.mlp.ffn_up.rows == 12288 &&
          l.mlp.ffn_down.rows == hidden && l.mlp.ffn_down.cols == 12288 &&
          !pad_rows && !dense_panels.empty() &&
          l.mlp.ffn_up.type == GgmlType::kQ4_0_ROCMFP4_FAST &&
          l.mlp.ffn_down.type == GgmlType::kQ4_0_ROCMFP4_FAST) {
        const auto packed = [&](const void* ptr) {
          for (const auto& entry : dense_panels)
            if (entry.first == ptr && entry.second)
              return true;
          return false;
        };
        if (packed(l.mlp.ffn_up.data) && packed(l.mlp.ffn_down.data)) {
          const auto skip = static_cast<std::size_t>(count - tail) * hidden;
          // Same token offset in the stream element type of this pass.
          auto* streams_tail =
              hc_bf16
                  ? reinterpret_cast<float*>(
                        reinterpret_cast<std::uint16_t*>(s.streams) + 3 * skip)
                  : s.streams + 3 * skip;
          if (!rocm::HcWriteRead(streams_tail, F32Of(l.attn_hc.mix),
                                 F32Of(l.attn_hc.write.tensor), s.y + skip,
                                 F32Of(l.ffn_hc.read.tensor),
                                 F32Of(l.mlp.ffn_norm.tensor), s.f, tail,
                                 hidden, c.rms_eps, nullptr, nullptr, false,
                                 hc_bf16))
            return Fail(error_msg, "final feed-forward tail input failed");
          if (!RunDense(l.mlp, s.f, s.u, tail, error_msg, false, true))
            return false;
          StageEnter(Stage::kStreams);
          if (!rocm::HcWriteRead(streams_tail, F32Of(l.ffn_hc.mix),
                                 F32Of(l.ffn_hc.write.tensor), s.u,
                                 F32Of(w.hc_head_read.tensor),
                                 F32Of(w.output_norm.tensor), s.tmp1, tail,
                                 hidden, c.rms_eps, nullptr, nullptr, false,
                                 hc_bf16))
            return Fail(error_msg, "final feed-forward tail output failed");
          head_row = s.tmp1 + static_cast<std::size_t>(tail - 1) * hidden;
          if (core::GetEnv("SUPERROC_NEMO_LOG_TAIL"))
            std::fprintf(stderr, "TAIL %u %u\n", count, tail);
          continue;
        }
      }
      if (l.ffn != NemoChonkFfnKind::kNone) {
        const bool f_half =
            halves && ReadsHalves(l.ffn == NemoChonkFfnKind::kMoe
                                      ? l.mlp.ffn_up_shexp.type
                                      : l.mlp.ffn_up.type);
        if (!rocm::HcWriteRead(s.streams, F32Of(l.attn_hc.mix),
                               F32Of(l.attn_hc.write.tensor), s.y,
                               F32Of(l.ffn_hc.read.tensor),
                               F32Of(l.mlp.ffn_norm.tensor), s.f, count, hidden,
                               c.rms_eps, nullptr, nullptr, f_half, hc_bf16)) {
          return Fail(error_msg,
                      "the feed-forward stream read failed at " + where);
        }
        if (l.ffn == NemoChonkFfnKind::kMoe) {
          if (!RunMoe(l.mlp, s.f, s.sc, s.u, count, error_msg, true, capture,
                      f_half, sc_half)) {
            return false;
          }
        } else if (!RunDense(l.mlp, s.f, s.u, count, error_msg, capture, false,
                             f_half)) {
          return false;
        }
        StageEnter(Stage::kStreams);
        const float* mix = F32Of(l.ffn_hc.mix);
        const float* inject = F32Of(l.ffn_hc.write.tensor);
        // The MoE shared-expert residual add is folded into this write+read
        // launch for the decode and verification paths.
        const float* residual =
            l.ffn == NemoChonkFfnKind::kMoe ? s.shared : nullptr;
        if (has_next) {
          if (!next_read(mix, inject, s.u, residual, b + 1)) {
            return false;
          }
        } else if (!head_read(mix, inject, s.u, residual)) {
          return false;
        }
      } else {
        const float* mix = F32Of(l.attn_hc.mix);
        const float* inject = F32Of(l.attn_hc.write.tensor);
        if (has_next) {
          if (!next_read(mix, inject, s.y, nullptr, b + 1)) {
            return false;
          }
        } else if (!head_read(mix, inject, s.y, nullptr)) {
          return false;
        }
      }
    }
    StageEnter(Stage::kHead);
  } else {
    for (std::uint32_t b = 0; b < c.trunk_block_count; ++b) {
      const LayerWeights& l = w.layers[b];
      const std::string where = "block " + std::to_string(b);
      // The mixture reads its pre-attention row before the attention write.
      StageEnter(Stage::kStreams);
      if (l.ffn == NemoChonkFfnKind::kMoe) {
        if (!rocm::HcRead2(s.streams, F32Of(l.attn_hc.read.tensor),
                           F32Of(l.attn_norm.tensor), s.a,
                           F32Of(l.hc_moe_read.tensor),
                           F32Of(l.mlp.ffn_pre_exp_norm.tensor), s.sc, count,
                           hidden, c.rms_eps, nullptr, hc_bf16)) {
          return Fail(error_msg, "the stream read failed at " + where);
        }
      } else if (!rocm::HcRead(s.streams, F32Of(l.attn_hc.read.tensor),
                               F32Of(l.attn_norm.tensor), s.a, count, hidden,
                               c.rms_eps, nullptr, hc_bf16)) {
        return Fail(error_msg, "the stream read failed at " + where);
      }
      if (l.mixer == NemoChonkMixerKind::kGdp) {
        if (!RunGdp(l.gdp, &recurrent[b], s.a, s.y, count, gdp_slot, capture,
                    error_msg)) {
          return false;
        }
        ++gdp_slot;
      } else if (!RunDsa(l.dsa, &attention[b], s.a, s.y, count, start_pos,
                         error_msg, capture)) {
        return false;
      }
      StageEnter(Stage::kStreams);
      if (!rocm::HcWrite(s.streams, F32Of(l.attn_hc.mix),
                         F32Of(l.attn_hc.write.tensor), s.y, count, hidden,
                         nullptr, hc_bf16)) {
        return Fail(error_msg, "the stream write failed at " + where);
      }
      if (l.ffn != NemoChonkFfnKind::kNone) {
        StageEnter(Stage::kStreams);
        if (!rocm::HcRead(s.streams, F32Of(l.ffn_hc.read.tensor),
                          F32Of(l.mlp.ffn_norm.tensor), s.f, count, hidden,
                          c.rms_eps, nullptr, hc_bf16)) {
          return Fail(error_msg,
                      "the feed-forward stream read failed at " + where);
        }
        if (l.ffn == NemoChonkFfnKind::kMoe) {
          if (!RunMoe(l.mlp, s.f, s.sc, s.u, count, error_msg, false,
                      capture)) {
            return false;
          }
        } else if (!RunDense(l.mlp, s.f, s.u, count, error_msg, capture)) {
          return false;
        }
        StageEnter(Stage::kStreams);
        if (!rocm::HcWrite(s.streams, F32Of(l.ffn_hc.mix),
                           F32Of(l.ffn_hc.write.tensor), s.u, count, hidden,
                           nullptr, hc_bf16)) {
          return Fail(error_msg,
                      "the feed-forward stream write failed at " + where);
        }
      }
      if (dump_layer.has_value() && *dump_layer == b) {
        const std::size_t at = static_cast<std::size_t>(count - 1);
        const float* sc_row =
            l.ffn == NemoChonkFfnKind::kMoe ? s.sc + at * hidden : nullptr;
        // A dump reads F32: expand the one row it needs into the head
        // staging buffer (no new allocation) when streams are bfloat16.
        const float* dump_streams = s.streams + at * 3 * hidden;
        if (hc_bf16) {
          if (!rocm::HcStreamRowUnpackBf16(s.streams, s.tmp1,
                                           static_cast<std::uint32_t>(at),
                                           hidden, nullptr)) {
            return Fail(error_msg, "the dump stream conversion failed");
          }
          dump_streams = s.tmp1;
        }
        if (!StoreDump(dump_streams, 3, s.a + at * hidden, sc_row,
                       s.y + at * hidden, b, error_msg)) {
          return false;
        }
      }
    }

    StageEnter(Stage::kHead);
    const std::size_t last_at = static_cast<std::size_t>(count - 1);
    // Same token offset in the stream element type of this pass; the head
    // reads below give F32 rows either way, once, at the end of the pass.
    const float* last =
        hc_bf16 ? reinterpret_cast<const float*>(
                      reinterpret_cast<const std::uint16_t*>(s.streams) +
                      last_at * 3 * hidden)
                : s.streams + last_at * 3 * hidden;
    if (keep_rows || all_row_logits) {
      if (!rocm::HcRead(s.streams, F32Of(w.hc_head_read.tensor),
                        F32Of(w.output_norm.tensor), s.tmp1, count, hidden,
                        c.rms_eps, nullptr, hc_bf16)) {
        return Fail(error_msg, "the head stream read failed");
      }
      head_row = s.tmp1 + last_at * hidden;
    } else if (!rocm::HcRead(last, F32Of(w.hc_head_read.tensor),
                             F32Of(w.output_norm.tensor), s.hfin, 1, hidden,
                             c.rms_eps, nullptr, hc_bf16)) {
      return Fail(error_msg, "the head stream read failed");
    }
  }
  if (all_row_logits) {
    out->rows.resize(static_cast<std::size_t>(count) * hidden);
    if (batch_readback && (count == 2 || count == 3 || FourRows(count))) {
      const std::size_t rows_floats = static_cast<std::size_t>(count) * hidden;
      const std::size_t payload_floats =
          copy_logits ? static_cast<std::size_t>(count) * widths.vocab
                      : static_cast<std::size_t>(count);
      const std::size_t need_floats = rows_floats + payload_floats;
      if (batch_pinned_floats < need_floats) {
        if (batch_pinned != nullptr) {
          (void)hipHostFree(batch_pinned);
          batch_pinned = nullptr;
          batch_pinned_floats = 0;
        }
        if (hipHostMalloc(&batch_pinned, need_floats * sizeof(float),
                          hipHostMallocDefault) == hipSuccess) {
          batch_pinned_floats = need_floats;
        } else {
          batch_pinned = nullptr;
          batch_pinned_floats = 0;
          batch_readback = false;
          (void)hipGetLastError();
        }
      }
      if (batch_pinned != nullptr) {
        if (shortlist_margin > 0 && head_fp4 && count <= 3 && hidden == 3072 &&
            widths.vocab % 128 == 0) {
          if (!rocm::NcShortHead(w.output.data, head_fp4, s.tmp1, s.logits_rows,
                                 widths.vocab, hidden, count, s.screen.top_vals,
                                 shortlist_margin))
            return Fail(error_msg, "shortlist head launch failed");
        } else if (!Project(w.output, s.tmp1, nullptr, s.logits_rows, count,
                            error_msg)) {
          return false;
        }
        if (!copy_logits && argmax_out == nullptr) {
          return Fail(error_msg, "a verify pass without logits has no argmax");
        }
        if (copy_logits) {
          out->logits.resize(static_cast<std::size_t>(count) * widths.vocab);
        } else {
          superroc::hip::LaunchBatchedGPUArgmax(
              s.logits_rows, reinterpret_cast<std::uint32_t*>(s.ids), count,
              widths.vocab,
              std::span<float>(reinterpret_cast<float*>(s.fp16x),
                               static_cast<std::size_t>(count) * hidden),
              nullptr);
          argmax_out->resize(count);
        }
        float* pinned_rows = batch_pinned;
        float* pinned_payload = batch_pinned + rows_floats;
        hipError_t copy_status =
            hipMemcpyAsync(pinned_rows, s.tmp1, rows_floats * sizeof(float),
                           hipMemcpyDeviceToHost, nullptr);
        if (copy_status == hipSuccess) {
          copy_status =
              copy_logits
                  ? hipMemcpyAsync(pinned_payload, s.logits_rows,
                                   payload_floats * sizeof(float),
                                   hipMemcpyDeviceToHost, nullptr)
                  : hipMemcpyAsync(pinned_payload,
                                   reinterpret_cast<std::uint32_t*>(s.ids),
                                   payload_floats * sizeof(std::uint32_t),
                                   hipMemcpyDeviceToHost, nullptr);
        }
        if (copy_status == hipSuccess) {
          copy_status = hipStreamSynchronize(nullptr);
        }
        if (copy_status != hipSuccess) {
          (void)hipStreamSynchronize(nullptr);
          return Fail(error_msg, HipError("copying the verify rows"));
        }
        if (!copy_logits) {
          const auto* pinned_tokens =
              reinterpret_cast<const std::uint32_t*>(pinned_payload);
          for (std::uint32_t i = 0; i < count; ++i) {
            if (pinned_tokens[i] >= widths.vocab) {
              return Fail(error_msg, "a verify row has no finite argmax");
            }
          }
        }
        std::memcpy(out->rows.data(), pinned_rows, rows_floats * sizeof(float));
        if (copy_logits) {
          std::memcpy(out->logits.data(), pinned_payload,
                      payload_floats * sizeof(float));
        } else {
          std::memcpy(argmax_out->data(), pinned_payload,
                      payload_floats * sizeof(std::uint32_t));
        }
        out->hidden.assign(
            out->rows.end() - static_cast<std::ptrdiff_t>(hidden),
            out->rows.end());
        StageClose();
        if (!StageCollect(error_msg)) {
          return false;
        }
        return true;
      }
    }
    // The weights of the output head are read once for up to eight rows, in the
    // single-token decode GEMV's arithmetic per row.
    const std::size_t vocab = widths.vocab;
    if (copy_logits)
      out->logits.resize(count * vocab);
    else if (argmax_out == nullptr)
      return Fail(error_msg, "a verify pass without logits has no argmax");
    else
      argmax_out->resize(count);
    for (std::uint32_t first = 0; first < count; first += 8) {
      const std::uint32_t rows = std::min(8U, count - first);
      if (!Project(w.output, s.tmp1 + std::size_t{first} * hidden, nullptr,
                   s.logits_rows, rows, error_msg)) {
        return false;
      }
      if (copy_logits) {
        if (hipMemcpy(out->logits.data() + first * vocab, s.logits_rows,
                      rows * vocab * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          return Fail(error_msg, HipError("copying the verify rows' logits"));
        }
        continue;
      }
      // The greedy argmax of every row stays a device result: one batched
      // kernel over the rows, then only the token ids are copied back.
      auto* dev_tokens = reinterpret_cast<std::uint32_t*>(s.ids);
      superroc::hip::LaunchBatchedGPUArgmax(
          s.logits_rows, dev_tokens, rows, widths.vocab,
          std::span<float>(reinterpret_cast<float*>(s.fp16x),
                           std::size_t{rows} * hidden),
          nullptr);
      if (hipMemcpy(argmax_out->data() + first, dev_tokens,
                    rows * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        return Fail(error_msg, HipError("copying the verify rows' argmax"));
      }
    }
    if (!copy_logits) {
      for (const std::uint32_t token : *argmax_out) {
        if (token >= widths.vocab) {
          return Fail(error_msg, "a verify row has no finite argmax");
        }
      }
    }
    if (hipMemcpy(out->rows.data(), s.tmp1, out->rows.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return Fail(error_msg, HipError("copying the verify rows"));
    }
    out->hidden.assign(out->rows.end() - static_cast<std::ptrdiff_t>(hidden),
                       out->rows.end());
    StageClose();
    if (!StageCollect(error_msg)) {
      return false;
    }
    return true;
  }
  if (!Project(w.output, head_row, nullptr, s.logits, 1, error_msg)) {
    return false;
  }
  StageClose();
  if (!StageCollect(error_msg)) {
    return false;
  }
  out->logits.resize(widths.vocab);
  out->hidden.resize(hidden);
  if (count == 1 && !keep_rows && !all_row_logits) {
    // Single-token decode: enqueue both D2H copies on the stream right behind
    // the head projection into pinned staging and wait once, instead of two
    // synchronous copies that each idle the GPU while the host wakes up.
    const std::size_t vocab_floats = static_cast<std::size_t>(widths.vocab);
    const std::size_t total_floats = vocab_floats + hidden;
    if (pinned_out_floats < total_floats) {
      if (pinned_out != nullptr) {
        (void)hipHostFree(pinned_out);
        pinned_out = nullptr;
        pinned_out_floats = 0;
      }
      if (hipHostMalloc(&pinned_out, total_floats * sizeof(float),
                        hipHostMallocDefault) != hipSuccess) {
        return Fail(error_msg,
                    HipError("allocating the pinned output staging"));
      }
      pinned_out_floats = total_floats;
    }
    float* pinned_logits = pinned_out;
    float* pinned_hidden = pinned_out + vocab_floats;
    if (hipMemcpyAsync(pinned_logits, s.logits, vocab_floats * sizeof(float),
                       hipMemcpyDeviceToHost, nullptr) != hipSuccess ||
        hipMemcpyAsync(pinned_hidden, head_row,
                       static_cast<std::size_t>(hidden) * sizeof(float),
                       hipMemcpyDeviceToHost, nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess) {
      return Fail(error_msg, HipError("copying the forward output"));
    }
    std::memcpy(out->logits.data(), pinned_logits,
                vocab_floats * sizeof(float));
    std::memcpy(out->hidden.data(), pinned_hidden,
                static_cast<std::size_t>(hidden) * sizeof(float));
    return true;
  }
  if (hipMemcpy(out->logits.data(), s.logits,
                static_cast<std::size_t>(widths.vocab) * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(out->hidden.data(), head_row,
                static_cast<std::size_t>(hidden) * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying the forward output"));
  }
  for (NpuPart* part :
       {gdp_npu.get(), shared_up_npu.get(), shared_down_npu.get()}) {
    if (std::string why; part != nullptr && !part->Settle(count, &why)) {
      return Fail(error_msg, why);
    }
  }
  if (keep_rows && !device_rows) {
    out->rows.resize(static_cast<std::size_t>(count) * hidden);
    if (hipMemcpy(out->rows.data(), s.tmp1, out->rows.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return Fail(error_msg, HipError("copying the head rows"));
    }
  }
  return true;
}

bool Session::Impl::Draft(std::span<const float> h, std::uint32_t next_token,
                          std::uint32_t start_pos, DraftOutput* out,
                          std::string* error_msg) {
  if (out == nullptr) {
    return Fail(error_msg, "the draft step has no output");
  }
  out->logits.clear();
  out->hidden.clear();
  const Weights& w = *weights;
  const NemoChonkConfig& c = *config;
  const std::uint32_t hidden = widths.hidden;
  if (c.nextn_predict_layers == 0) {
    return Fail(error_msg, "the artifact has no trailing prediction block");
  }
  if (h.size() != hidden) {
    return Fail(error_msg, "the draft input is not one hidden row");
  }
  if (next_token >= widths.vocab) {
    return Fail(error_msg, "the draft token is outside the vocabulary");
  }
  if (!BuildWork(1, error_msg)) {
    return false;
  }
  Scratch& s = scratch;
  const LayerWeights& l = w.layers[c.trunk_block_count];
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden) * sizeof(float);
  if (hipMemcpy(s.mtp_concat, h.data(), row_bytes, hipMemcpyHostToDevice) !=
      hipSuccess) {
    return Fail(error_msg, HipError("copying the draft hidden row"));
  }
  superroc::hip::LaunchEmbeddingLookup(w.token_embd.data, w.token_embd.type,
                                       next_token, s.mtp_e, hidden, nullptr);
  if (!CheckLaunch("the draft embedding launch", error_msg)) {
    return false;
  }
  superroc::hip::LaunchRMSNorm(s.mtp_e, F32Of(l.nextn_enorm.tensor),
                               s.mtp_normed, hidden, c.rms_eps, nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_concat, F32Of(l.nextn_hnorm.tensor),
                               s.mtp_hh, hidden, c.rms_eps, nullptr);
  if (!CheckLaunch("the draft norm launches", error_msg)) {
    return false;
  }
  if (hipMemcpy(s.mtp_concat, s.mtp_normed, row_bytes,
                hipMemcpyDeviceToDevice) != hipSuccess ||
      hipMemcpy(s.mtp_concat + hidden, s.mtp_hh, row_bytes,
                hipMemcpyDeviceToDevice) != hipSuccess) {
    return Fail(error_msg, HipError("copying the draft concatenation"));
  }
  if (!Project(l.nextn_eh_proj, s.mtp_concat, nullptr, s.mtp_x, 1, error_msg)) {
    return false;
  }
  superroc::hip::LaunchRMSNorm(s.mtp_x, F32Of(l.attn_norm.tensor), s.mtp_cur,
                               hidden, c.rms_eps, nullptr);
  if (!CheckLaunch("the draft attention norm launch", error_msg)) {
    return false;
  }
  if (!RunDsa(l.dsa, &attention[c.trunk_block_count], s.mtp_cur, s.mtp_y, 1,
              start_pos, error_msg)) {
    return false;
  }
  superroc::hip::LaunchResidualAdd(s.mtp_x, s.mtp_y, s.mtp_res, hidden,
                                   nullptr);
  if (!CheckLaunch("the draft attention residual launch", error_msg)) {
    return false;
  }
  superroc::hip::LaunchRMSNorm(s.mtp_res, F32Of(l.mlp.ffn_norm.tensor), s.mtp_f,
                               hidden, c.rms_eps, nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_x, F32Of(l.mlp.ffn_pre_exp_norm.tensor),
                               s.mtp_routed, hidden, c.rms_eps, nullptr);
  if (!CheckLaunch("the draft feed-forward norm launches", error_msg)) {
    return false;
  }
  // The draft block never takes the floor: its ids stay as routed.
  if (!RunMoe(l.mlp, s.mtp_f, s.mtp_routed, s.mtp_moe, 1, error_msg, false,
              false, false, false, true)) {
    return false;
  }
  superroc::hip::LaunchResidualAdd(s.mtp_res, s.mtp_moe, s.mtp_out, hidden,
                                   nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_out,
                               F32Of(l.nextn_shared_head_norm.tensor),
                               s.mtp_normed, hidden, c.rms_eps, nullptr);
  if (!CheckLaunch("the draft output launches", error_msg)) {
    return false;
  }
  if (dump_layer.has_value() && *dump_layer == c.trunk_block_count) {
    if (!StoreDump(s.mtp_normed, 1, s.mtp_cur, s.mtp_routed, s.mtp_y,
                   c.trunk_block_count, error_msg)) {
      return false;
    }
  }
  if (!Project(w.output, s.mtp_normed, nullptr, s.logits, 1, error_msg)) {
    return false;
  }
  out->logits.resize(widths.vocab);
  out->hidden.resize(hidden);
  if (hipMemcpy(out->logits.data(), s.logits,
                static_cast<std::size_t>(widths.vocab) * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(out->hidden.data(), s.mtp_normed, row_bytes,
                hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying the draft output"));
  }
  return true;
}

bool Session::Impl::SnapshotVerify(std::string* error_msg) {
  const NemoChonkConfig& c = *config;
  const std::size_t hidden = widths.hidden;
  const std::size_t conv_bytes =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * rocm::kGdpChannels *
      sizeof(float);
  const std::size_t delta_bytes = static_cast<std::size_t>(c.ssm_group_count) *
                                  (c.ssm_inner_size / c.ssm_group_count) *
                                  c.ssm_state_size * sizeof(float);
  const std::size_t stream_bytes =
      static_cast<std::size_t>(c.hyper_connection_count) * hidden *
      sizeof(float);
  std::size_t bytes = stream_bytes;
  std::uint32_t gdp_blocks = 0;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      bytes += conv_bytes + delta_bytes;
      ++gdp_blocks;
    }
  }
  if (verify_mixed == nullptr) {
    // The verify capture: up to eight rows of the three projection inputs
    // of every gated-delta-product block (mixed q|k|v row, raw beta, raw
    // alpha), fixed stride 8 rows per block.
    const std::size_t rows = 8;
    const std::size_t mixed_n =
        static_cast<std::size_t>(gdp_blocks) * rows * rocm::kGdpChannels;
    const std::size_t beta_n =
        static_cast<std::size_t>(gdp_blocks) * rows * rocm::kGdpBetaWidth;
    const std::size_t alpha_n =
        static_cast<std::size_t>(gdp_blocks) * rows * rocm::kGdpHeads;
    verify_mixed = static_cast<float*>(Add(mixed_n * sizeof(float)));
    verify_beta = static_cast<float*>(Add(beta_n * sizeof(float)));
    verify_alpha = static_cast<float*>(Add(alpha_n * sizeof(float)));
    if (verify_mixed == nullptr || verify_beta == nullptr ||
        verify_alpha == nullptr) {
      return Fail(error_msg, HipError("allocating the verify capture"));
    }
  }
  if (verify_snapshot == nullptr) {
    // Add() records the buffer in the session's owned set, so the destructor
    // frees it; the size never changes across passes.
    verify_snapshot = Add(bytes);
    if (verify_snapshot == nullptr) {
      return Fail(error_msg, HipError("allocating the verify snapshot"));
    }
  }
  if (verify_conv_ptrs == nullptr) {
    // One pointer table for the snapshot copy and restore kernels: device
    // pointers of every gated-delta-product block's two recurrent states.
    std::size_t table_entries = 0;
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsGdp(b)) {
        ++table_entries;
      }
    }
    std::vector<float*> table;
    table.reserve(2 * table_entries);
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsGdp(b)) {
        table.push_back(recurrent[b].conv);
      }
    }
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsGdp(b)) {
        table.push_back(recurrent[b].delta);
      }
    }
    const std::size_t table_bytes = table.size() * sizeof(float*);
    auto* storage = static_cast<float**>(Add(table_bytes));
    if (storage == nullptr) {
      return Fail(error_msg, HipError("allocating the verify pointer table"));
    }
    if (hipMemcpy(storage, table.data(), table_bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
      return Fail(error_msg, HipError("copying the verify pointer table"));
    }
    verify_conv_ptrs = storage;
    verify_delta_ptrs = storage + table_entries;
  }
  if (conv_bytes % 16 == 0 && delta_bytes % 16 == 0 && stream_bytes % 16 == 0 &&
      conv_bytes / 16 <= std::numeric_limits<std::uint32_t>::max() &&
      delta_bytes / 16 <= std::numeric_limits<std::uint32_t>::max() &&
      stream_bytes / 16 <= std::numeric_limits<std::uint32_t>::max()) {
    rocm::GdpSnapshotCopyLauncher(
        verify_conv_ptrs, verify_delta_ptrs, gdp_blocks, streams,
        static_cast<float*>(verify_snapshot),
        static_cast<std::uint32_t>(conv_bytes / 16),
        static_cast<std::uint32_t>(delta_bytes / 16),
        static_cast<std::uint32_t>(stream_bytes / 16), nullptr);
    return true;
  }
  auto* dst = static_cast<std::uint8_t*>(verify_snapshot);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsGdp(b)) {
      continue;
    }
    const RecurrentCache& r = recurrent[b];
    if (hipMemcpy(dst, r.conv, conv_bytes, hipMemcpyDeviceToDevice) !=
            hipSuccess ||
        hipMemcpy(dst + conv_bytes, r.delta, delta_bytes,
                  hipMemcpyDeviceToDevice) != hipSuccess) {
      return Fail(error_msg, HipError("snapshotting a recurrent state"));
    }
    dst += conv_bytes + delta_bytes;
  }
  if (hipMemcpy(dst, streams, stream_bytes, hipMemcpyDeviceToDevice) !=
      hipSuccess) {
    return Fail(error_msg, HipError("snapshotting the stream state"));
  }
  return true;
}

bool Session::Impl::RestoreVerify(std::string* error_msg) {
  const NemoChonkConfig& c = *config;
  const std::size_t hidden = widths.hidden;
  const std::size_t conv_bytes =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * rocm::kGdpChannels *
      sizeof(float);
  const std::size_t delta_bytes = static_cast<std::size_t>(c.ssm_group_count) *
                                  (c.ssm_inner_size / c.ssm_group_count) *
                                  c.ssm_state_size * sizeof(float);
  const std::size_t stream_bytes =
      static_cast<std::size_t>(c.hyper_connection_count) * hidden *
      sizeof(float);
  if (verify_conv_ptrs != nullptr && verify_delta_ptrs != nullptr &&
      conv_bytes % 16 == 0 && delta_bytes % 16 == 0 && stream_bytes % 16 == 0 &&
      conv_bytes / 16 <= std::numeric_limits<std::uint32_t>::max() &&
      delta_bytes / 16 <= std::numeric_limits<std::uint32_t>::max() &&
      stream_bytes / 16 <= std::numeric_limits<std::uint32_t>::max()) {
    std::uint32_t gdp_blocks = 0;
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsGdp(b)) {
        ++gdp_blocks;
      }
    }
    rocm::GdpSnapshotRestoreLauncher(
        verify_conv_ptrs, verify_delta_ptrs, gdp_blocks, streams,
        static_cast<const float*>(verify_snapshot),
        static_cast<std::uint32_t>(conv_bytes / 16),
        static_cast<std::uint32_t>(delta_bytes / 16),
        static_cast<std::uint32_t>(stream_bytes / 16), nullptr);
    return true;
  }
  const auto* src = static_cast<const std::uint8_t*>(verify_snapshot);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsGdp(b)) {
      continue;
    }
    RecurrentCache& r = recurrent[b];
    if (hipMemcpy(r.conv, src, conv_bytes, hipMemcpyDeviceToDevice) !=
            hipSuccess ||
        hipMemcpy(r.delta, src + conv_bytes, delta_bytes,
                  hipMemcpyDeviceToDevice) != hipSuccess) {
      return Fail(error_msg, HipError("restoring a recurrent state"));
    }
    src += conv_bytes + delta_bytes;
  }
  if (hipMemcpy(streams, src, stream_bytes, hipMemcpyDeviceToDevice) !=
      hipSuccess) {
    return Fail(error_msg, HipError("restoring the stream state"));
  }
  return true;
}

bool Session::Impl::ReplayGdp(std::uint32_t keep, std::string* error_msg) {
  const NemoChonkConfig& c = *config;
  if (verify_mixed == nullptr || verify_beta == nullptr ||
      verify_alpha == nullptr) {
    return Fail(error_msg, "the verify capture buffer is missing");
  }
  if (keep == 0 || keep > 8) {
    return Fail(error_msg,
                "the replay keeps " + std::to_string(keep) + " rows, not 1..8");
  }
  if (!BuildWork(keep, error_msg)) {
    return false;
  }
  Scratch& s = scratch;
  std::uint32_t slot = 0;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsGdp(b)) {
      continue;
    }
    const GdpWeights& g = weights->layers[b].gdp;
    RecurrentCache& r = recurrent[b];
    const std::size_t base = static_cast<std::size_t>(slot) * 8;
    const float* mixed = verify_mixed + base * rocm::kGdpChannels;
    const float* beta_raw = verify_beta + base * rocm::kGdpBetaWidth;
    const float* alpha_raw = verify_alpha + base * rocm::kGdpHeads;
    rocm::GdpConvSiluLauncher(mixed, F32Of(g.ssm_conv1d), r.conv, s.conved,
                              r.conv, static_cast<int>(keep), nullptr);
    rocm::GdpPrepLauncher(s.conved, beta_raw, alpha_raw, F32Of(g.ssm_dt),
                          F32Of(g.ssm_a), s.beta_in, s.g,
                          static_cast<int>(keep), nullptr);
    rocm::GdpRecurrentLauncher(s.conved, s.beta_in, s.g, r.delta, s.o,
                               static_cast<int>(keep), nullptr);
    ++slot;
  }
  return true;
}

bool Session::Impl::RunMtpBlock(std::uint32_t next_token,
                                std::uint32_t start_pos, const float* h_host,
                                bool h_on_device, std::string* error_msg,
                                const float* band_prior,
                                const unsigned* previous) {
  const Weights& w = *weights;
  const NemoChonkConfig& c = *config;
  const std::uint32_t hidden = widths.hidden;
  if (c.nextn_predict_layers == 0) {
    return Fail(error_msg, "the artifact has no trailing prediction block");
  }
  if (next_token >= widths.vocab) {
    return Fail(error_msg, "the draft token is outside the vocabulary");
  }
  if (!BuildWork(1, error_msg)) {
    return false;
  }
  Scratch& s = scratch;
  const LayerWeights& l = w.layers[c.trunk_block_count];
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden) * sizeof(float);
  if (!h_on_device && hipMemcpy(s.mtp_concat, h_host, row_bytes,
                                hipMemcpyHostToDevice) != hipSuccess) {
    return Fail(error_msg, HipError("copying the draft hidden row"));
  }
  // Both norms write their halves of the concatenated projection input in
  // place: the h norm reads the raw row before the token norm overwrites it.
  if (previous) {
    superroc::hip::LaunchBatchedEmbeddingLookup(w.token_embd.data,
                                                w.token_embd.type, previous,
                                                s.mtp_e, 1, hidden, nullptr);
  } else {
    superroc::hip::LaunchEmbeddingLookup(w.token_embd.data, w.token_embd.type,
                                         next_token, s.mtp_e, hidden, nullptr);
  }
  superroc::hip::LaunchRMSNorm(
      h_on_device ? s.mtp_normed : s.mtp_concat, F32Of(l.nextn_hnorm.tensor),
      s.mtp_concat + hidden, hidden, c.rms_eps, nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_e, F32Of(l.nextn_enorm.tensor),
                               s.mtp_concat, hidden, c.rms_eps, nullptr);
  if (!Project(l.nextn_eh_proj, s.mtp_concat, nullptr, s.mtp_x, 1, error_msg)) {
    return false;
  }
  superroc::hip::LaunchRMSNorm(s.mtp_x, F32Of(l.attn_norm.tensor), s.mtp_cur,
                               hidden, c.rms_eps, nullptr);
  if (!RunDsa(l.dsa, &attention[c.trunk_block_count], s.mtp_cur, s.mtp_y, 1,
              start_pos, error_msg)) {
    return false;
  }
  superroc::hip::LaunchResidualAdd(s.mtp_x, s.mtp_y, s.mtp_res, hidden,
                                   nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_res, F32Of(l.mlp.ffn_norm.tensor), s.mtp_f,
                               hidden, c.rms_eps, nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_x, F32Of(l.mlp.ffn_pre_exp_norm.tensor),
                               s.mtp_routed, hidden, c.rms_eps, nullptr);
  // The draft block never takes the floor: its ids stay as routed.
  if (!RunMoe(l.mlp, s.mtp_f, s.mtp_routed, s.mtp_moe, 1, error_msg, false,
              false, false, false, true)) {
    return false;
  }
  superroc::hip::LaunchResidualAdd(s.mtp_res, s.mtp_moe, s.mtp_out, hidden,
                                   nullptr);
  superroc::hip::LaunchRMSNorm(s.mtp_out,
                               F32Of(l.nextn_shared_head_norm.tensor),
                               s.mtp_normed, hidden, c.rms_eps, nullptr);
  if (dump_layer.has_value() && *dump_layer == c.trunk_block_count) {
    if (!StoreDump(s.mtp_normed, 1, s.mtp_cur, s.mtp_routed, s.mtp_y,
                   c.trunk_block_count, error_msg)) {
      return false;
    }
  }
  // Only proposals may use the screen. The target always evaluates the
  // full head, including for logprobs, snapshots and rejected drafts.
  if (band_prior) {
    if (!rocm::NcDraftBandLaunch(w.output.data, head_fp4, s.mtp_normed,
                                 band_prior, s.logits, w.output.rows,
                                 w.output.cols, nullptr))
      return Fail(error_msg, "MTP draft band launch failed");
    return true;
  }
  if (head_fp4) {
    if (!rocm::NcHeadScreenLaunch(
            w.output.data, head_fp4, head_err, head_norm_sum, s.mtp_normed,
            s.logits, s.screen, w.output.rows, w.output.cols, 0.0F, nullptr))
      return Fail(error_msg, "MTP screened head launch failed");
    return true;
  }
  return Project(w.output, s.mtp_normed, nullptr, s.logits, 1, error_msg);
}

Model::~Model() = default;
Session::~Session() = default;

bool Model::Init(const std::string& model_path, const ModelOptions& options,
                 std::string* error_msg) {
  std::string error;
  auto reader = GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open " + model_path + ": " + error;
    }
    return false;
  }
  auto config = ParseNemoChonkConfig(*reader, &error);
  if (!config) {
    if (error_msg != nullptr) {
      *error_msg = "cannot parse " + model_path + ": " + error;
    }
    return false;
  }
  if (config->nextn_predict_layers == 0) {
    std::fprintf(stderr,
                 "nemochonk: no trailing prediction block, drafting off\n");
  }
  auto bound = Weights::Bind(*reader, *config, &error);
  if (!bound) {
    if (error_msg != nullptr) {
      *error_msg = "cannot bind " + model_path + ": " + error;
    }
    return false;
  }
  if (const std::string problem = GeometryProblem(*config, *bound);
      !problem.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "cannot load " + model_path + ": " + problem;
    }
    return false;
  }
  if (config->context_length == 0) {
    if (error_msg != nullptr) {
      *error_msg = "cannot load " + model_path +
                   ": the artifact declares no context length";
    }
    return false;
  }
  const std::uint32_t limit =
      options.max_context == 0 ? config->context_length : options.max_context;
  if (limit > config->context_length) {
    if (error_msg != nullptr) {
      *error_msg = "cannot load " + model_path + ": the requested context " +
                   std::to_string(limit) + " exceeds the artifact's " +
                   std::to_string(config->context_length);
    }
    return false;
  }

  auto impl = std::make_unique<Impl>();
  // Checked before the long copy of the language model's weights.
  if (!options.vision_path.empty()) {
    try {
      impl->vision = std::make_shared<vision::Encoder>(options.vision_path,
                                                       config->hidden_size);
    } catch (const std::exception& e) {
      return Fail(error_msg, "cannot use the projector " + options.vision_path +
                                 ": " + e.what());
    }
  }
  impl->weights = std::move(*bound);
  impl->max_context = limit;
  const void* host_output = impl->weights.output.data;
  const std::uint64_t host_output_rows = impl->weights.output.rows;
  const std::uint64_t host_output_cols = impl->weights.output.cols;
  const GgmlType host_output_type = impl->weights.output.type;
  if (!Upload(*reader, &impl->arena, &impl->weights, &impl->names,
              &impl->report, &error)) {
    if (error_msg != nullptr) {
      *error_msg = "cannot upload " + model_path + ": " + error;
    }
    return false;
  }
  const char* dense = core::GetEnv("SUPERROC_NEMO_DENSE");
  if (dense && std::string_view(dense) == "1") {
    bool ok = true;
    ForEachBoundTensor(impl->weights, [&](const TensorRef& t) {
      if (!ok || t.type != GgmlType::kQ4_0_ROCMFP4_FAST || t.experts > 1 ||
          t.rows <= 1024 || t.rows > 65536 || t.rows % 256 || t.cols % 64)
        return;
      auto* packed = impl->arena.Add(t.rows * t.cols * sizeof(__half));
      ok = superroc::hip::PackDensePanel(t.data, packed, t.rows, t.cols);
      if (ok)
        impl->dense_panels.emplace_back(t.data, packed);
    });
    // A pure Q8 model has no FP4 panels. Keep its native path.
    if (!ok)
      return Fail(error_msg, "unable to prepare dense projection panels");
  }
  // One half copy of every mixture router per model, built once at load; the
  // single-token decode router reads it at half the bytes. The copy is only a
  // score accelerator: the decode kernel rechecks the boundary band in exact
  // F32 whenever the 10th and 11th scores are close.
  for (const LayerWeights& layer : impl->weights.layers) {
    const TensorRef& gate = layer.mlp.ffn_gate_inp;
    if (gate.empty()) {
      continue;
    }
    if (gate.type != GgmlType::kF32 || gate.rows != rocm::kMoeExperts ||
        gate.cols != rocm::kMoeRouterIn || gate.experts != 1) {
      if (error_msg != nullptr) {
        *error_msg = "cannot load " + model_path +
                     ": a mixture router gate matrix has an unsupported shape";
      }
      return false;
    }
    const std::size_t count = static_cast<std::size_t>(gate.rows) *
                              static_cast<std::size_t>(gate.cols);
    auto* copy = static_cast<__half*>(impl->arena.Add(count * sizeof(__half)));
    if (copy == nullptr ||
        !rocm::RouterToFp16(static_cast<const float*>(gate.data), copy, count,
                            nullptr)) {
      if (error_msg != nullptr) {
        *error_msg = "cannot load " + model_path +
                     ": building the half router copies failed";
      }
      return false;
    }
    impl->router_fp16.emplace_back(gate.data, copy);
    if (!impl->dense_panels.empty()) {
      // The prompt router's matrix product runs on the same tile.
      auto* packed = impl->arena.Add(count * sizeof(__half));
      if (packed == nullptr ||
          !superroc::hip::PackHalfPanel(copy, packed,
                                        static_cast<unsigned>(gate.rows),
                                        static_cast<unsigned>(gate.cols)))
        return Fail(error_msg, "unable to prepare the router panels");
      impl->dense_panels.emplace_back(gate.data, packed);
    }
    const char* panels = core::GetEnv("SUPERROC_NEMO_PANELS");
    if (panels && std::string_view(panels) == "1") {
      for (const auto* t : {&layer.mlp.ffn_up_exps, &layer.mlp.ffn_down_exps}) {
        auto* buffer =
            impl->arena.Add(rocm::kMoeExperts * rocm::kMoeUpExpertBytes);
        if (!rocm::PackExpertPanels(t->data, buffer, t->rows, t->cols, nullptr))
          return Fail(error_msg, "unable to build expert panels");
        impl->expert_panels.emplace_back(t->data, buffer);
      }
    }
  }
  if (!impl->router_fp16.empty() && hipDeviceSynchronize() != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg = "cannot load " + model_path +
                   ": converting the mixture router gate matrices failed";
    }
    return false;
  }
  // The screened head's 4-bit copy of the Q8_0 output head, built once at
  // load from the still-mapped host tensor.
  const char* screen = core::GetEnv("SUPERROC_NEMO_MTP_SCREEN");
  if (screen &&
      (std::string_view(screen) == "1" || std::string_view(screen) == "band") &&
      host_output_type == GgmlType::kQ8_0 && host_output != nullptr &&
      host_output_cols % 32 == 0) {
    std::vector<std::uint8_t> fp4;
    std::vector<float> err;
    std::vector<float> norm_sum;
    double err_mean = 0.0;
    double err_max = 0.0;
    BuildHeadFp4(host_output, host_output_rows, host_output_cols, &fp4, &err,
                 &norm_sum, &err_mean, &err_max);
    const std::size_t fp4_bytes = fp4.size();
    const std::size_t rows_bytes =
        static_cast<std::size_t>(host_output_rows) * sizeof(float);
    auto* dev_fp4 = static_cast<std::uint8_t*>(impl->arena.Add(fp4_bytes));
    auto* dev_err = static_cast<float*>(impl->arena.Add(rows_bytes));
    auto* dev_norm = static_cast<float*>(impl->arena.Add(rows_bytes));
    if (dev_fp4 == nullptr || dev_err == nullptr || dev_norm == nullptr ||
        !DevCopy(dev_fp4, fp4.data(), fp4_bytes) ||
        !DevCopy(dev_err, err.data(), rows_bytes) ||
        !DevCopy(dev_norm, norm_sum.data(), rows_bytes) ||
        hipDeviceSynchronize() != hipSuccess) {
      if (error_msg != nullptr) {
        *error_msg = "cannot load " + model_path +
                     ": building the screened head copy failed";
      }
      return false;
    }
    impl->head_fp4 = dev_fp4;
    impl->head_err = dev_err;
    impl->head_norm_sum = dev_norm;
  }
  // The tower is resident before any session is sized.
  if (impl->vision != nullptr) {
    try {
      impl->vision->Upload();
    } catch (const std::exception& e) {
      return Fail(error_msg, "cannot upload the projector " +
                                 options.vision_path + ": " + e.what());
    }
  }
  impl_ = std::move(impl);
  return true;
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  auto model = std::shared_ptr<Model>(new Model());
  if (!model->Init(model_path, options, error_msg)) {
    return nullptr;
  }
  return model;
}

std::shared_ptr<Session> Model::CreateSession(std::uint32_t max_context,
                                              std::string* error_msg) {
  if (impl_ == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the model is not loaded";
    }
    return nullptr;
  }
  const NemoChonkConfig& c = impl_->weights.config;
  std::uint32_t limit = max_context == 0 ? impl_->max_context : max_context;
  if (limit == 0 || limit > impl_->max_context) {
    if (error_msg != nullptr) {
      *error_msg = "the requested context " + std::to_string(limit) +
                   " is outside 1.." + std::to_string(impl_->max_context);
    }
    return nullptr;
  }
  auto state = std::make_unique<Session::Impl>();
  std::string error;
  if (!state->Allocate(c, limit, &error)) {
    if (error_msg != nullptr) {
      *error_msg = "cannot allocate the sequence state: " + error;
    }
    return nullptr;
  }
  state->model = shared_from_this();
  state->head_fp4 = impl_->head_fp4;
  state->head_err = impl_->head_err;
  state->head_norm_sum = impl_->head_norm_sum;
  state->weights = &impl_->weights;
  state->config = &impl_->weights.config;
  state->router_fp16 = impl_->router_fp16;
  state->expert_panels = impl_->expert_panels;
  state->dense_panels = impl_->dense_panels;
  Widths& widths = state->widths;
  widths.hidden = c.hidden_size;
  widths.vocab = static_cast<std::uint32_t>(impl_->weights.token_embd.rows);
  widths.block_count = c.block_count;
  for (const LayerWeights& layer : impl_->weights.layers) {
    widths.dense_ff = std::max(
        widths.dense_ff, static_cast<std::uint32_t>(layer.mlp.ffn_up.rows));
    widths.shared_ff =
        std::max(widths.shared_ff,
                 static_cast<std::uint32_t>(layer.mlp.ffn_up_shexp.rows));
  }
  auto session = std::shared_ptr<Session>(new Session());
  session->max_context_ = limit;
  state->widest_pass = limit;
  state->StartNpu();
  session->impl_ = std::move(state);
  return session;
}

const NemoChonkConfig& Model::config() const noexcept {
  return impl_->weights.config;
}

const LoadReport& Model::load_report() const noexcept {
  return impl_->report;
}

std::uint32_t Model::MaxContext() const noexcept {
  return impl_->max_context;
}

std::size_t Model::ResidentBytes() const noexcept {
  return impl_->arena.bytes +
         (impl_->vision != nullptr ? impl_->vision->ResidentBytes() : 0);
}

const std::shared_ptr<vision::Encoder>& Model::vision() const noexcept {
  return impl_->vision;
}

namespace {

/// SUPERROC_NEMO_WORK_MIB in bytes; 0 without it.
std::uint64_t WorkLimitBytes() {
  static const std::uint64_t limit = [] {
    const char* mib = core::GetEnv("SUPERROC_NEMO_WORK_MIB");
    return mib ? std::strtoull(mib, nullptr, 10) << 20 : 0ULL;
  }();
  return limit;
}

std::uint64_t FreeWorkBytes() {
  std::size_t device = 0, total = 0;
  if (hipMemGetInfo(&device, &total) != hipSuccess)
    device = 0;
  if (superroc::hip::RequiresLocalVram())
    return device;
  // Unified memory: the driver's own figure does not see other programs.
  int current = 0;
  char bus[64] = {};
  if (device == 0 || hipGetDevice(&current) != hipSuccess ||
      hipDeviceGetPCIBusId(bus, sizeof(bus), current) != hipSuccess)
    return core::HostAvailableBytes();
  return core::SharedMemoryFreeBytes(device, bus)
      .value_or(core::HostAvailableBytes());
}

}  // namespace

bool Session::ReservePass(std::uint32_t rows, std::string* error_msg) {
  Impl& p = *impl_;
  p.widest_pass = std::clamp(rows, 1U, max_context_);
  std::uint32_t first = std::min(p.widest_pass, kFirstWorkRows);
  if (p.widest_pass > first) {
    Scratch probe;
    const std::uint32_t wide = std::min(p.widest_pass, kWideWorkRows);
    const std::size_t need = BuildScratch(nullptr, wide, p.widths, &probe);
    if (WideWorkAtStart(need, FreeWorkBytes(), WorkLimitBytes()))
      first = wide;
  }
  if (p.BuildWork(first, error_msg))
    return true;
  return first > kFirstWorkRows && p.BuildWork(kFirstWorkRows, error_msg);
}

std::uint32_t Session::FitPass(std::uint32_t rows, std::string* error_msg) {
  Impl& p = *impl_;
  if (rows > kFirstWorkRows) {
    Scratch probe;
    const std::size_t need = BuildScratch(
        nullptr, WorkRoomRows(rows, p.widest_pass), p.widths, &probe);
    rows = PassRowsInMemory(rows, need, p.work_bytes,
                            need > p.work_bytes ? FreeWorkBytes() : 0,
                            WorkLimitBytes());
  }
  if (p.BuildWork(rows, error_msg))
    return rows;
  if (rows > kFirstWorkRows && p.BuildWork(kFirstWorkRows, error_msg))
    return kFirstWorkRows;
  return 0;
}

std::size_t Session::WorkBytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->work_bytes;
}

void Session::SetImages(std::shared_ptr<const vision::Prompt> prompt) {
  impl_->images.Configure(std::move(prompt), impl_->model->vision());
}

bool Session::PrepareImages(std::uint32_t position,
                            std::chrono::milliseconds slice) {
  return impl_->images.Prepare(position, slice);
}

std::size_t Session::ImagePassTokens(std::size_t offset,
                                     std::size_t tokens) const {
  return impl_->images.PassTokens(offset, tokens);
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  impl_->images.SetCancellationCheck(std::move(check));
}

std::size_t Session::AllocatedBytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->bytes;
}

namespace {

/// Sessions are saved as one little-endian image: this header, then the
/// streams, then the sparse blocks' rows in block order, then the
/// delta-rule blocks' state in block order. Every byte count is checked on
/// restore against the geometry the image names.
constexpr std::uint32_t kSessionImageMagic = 0x434E5253U;  // "SRNC"
constexpr std::uint32_t kSessionImageVersion = 1U;

struct SessionImageHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::uint32_t position;
  std::uint32_t mtp_rows;
  std::uint32_t block_count;
  std::uint32_t hidden;
  std::uint32_t max_context;
  std::uint32_t reserved;
  std::uint64_t streams_bytes;
  std::uint64_t attention_bytes;
  std::uint64_t recurrent_bytes;
  std::uint64_t total_bytes;
};

static_assert(sizeof(SessionImageHeader) % 8 == 0, "header stays aligned");

/// The session's section sizes for `position` and `mtp_rows`.
struct SessionSections {
  std::uint64_t streams{0};
  std::uint64_t attention{0};
  std::uint64_t recurrent{0};
};

SessionSections SessionSectionBytes(const NemoChonkConfig& c,
                                    std::uint64_t position,
                                    std::uint64_t mtp_rows) {
  SessionSections s;
  const std::uint64_t hidden = c.hidden_size;
  s.streams = static_cast<std::uint64_t>(c.hyper_connection_count) * hidden *
              sizeof(float);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      const std::uint64_t channels =
          static_cast<std::uint64_t>(rocm::kGdpChannels);
      const std::uint64_t heads = c.ssm_group_count;
      const std::uint64_t key_dim = c.ssm_state_size;
      const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
      s.recurrent += (c.ssm_conv_kernel - 1) * channels * sizeof(float);
      s.recurrent += heads * value_dim * key_dim * sizeof(float);
    } else {
      const std::uint64_t rows = b == c.trunk_block_count ? mtp_rows : position;
      s.attention += rows *
                     (static_cast<std::uint64_t>(c.key_length) +
                      static_cast<std::uint64_t>(c.value_length) +
                      static_cast<std::uint64_t>(c.indexer_key_length)) *
                     sizeof(__half);
    }
  }
  return s;
}

}  // namespace

std::size_t Model::StateBytesForContext(std::uint32_t max_context) const {
  if (impl_ == nullptr)
    return 0;
  const SessionSections sections =
      SessionSectionBytes(impl_->weights.config, max_context, max_context);
  return static_cast<std::size_t>(sizeof(SessionImageHeader) +
                                  sections.streams + sections.attention +
                                  sections.recurrent);
}

std::size_t Model::SessionBytes(const Session& session) const {
  const Session::Impl* s = session.impl_.get();
  if (s == nullptr || s->model.get() != this || s->config == nullptr) {
    throw std::invalid_argument(
        "SessionBytes: the session belongs to another model");
  }
  const SessionSections sections =
      SessionSectionBytes(*s->config, session.position_, session.mtp_rows_);
  return static_cast<std::size_t>(sizeof(SessionImageHeader) +
                                  sections.streams + sections.attention +
                                  sections.recurrent);
}

void Model::SaveSession(const Session& session,
                        std::span<std::uint8_t> image) const {
  SaveImage(session, image, nullptr, nullptr, 0);
}

void SharedRows::Expand(std::span<const std::uint8_t> src,
                        std::span<std::uint8_t> dst) const {
  if (dst.size() != src.size() + Bytes())
    throw std::invalid_argument("invalid expanded session size");
  std::size_t at = 0;
  std::size_t shared = 0;
  for (const auto& part : slices) {
    if (!prefix || part.at < at || part.at > src.size() ||
        part.bytes > Bytes() - shared)
      throw std::invalid_argument("invalid shared session range");
    std::memcpy(dst.data() + at + shared, src.data() + at, part.at - at);
    at = part.at;
    std::memcpy(dst.data() + at + shared, prefix->data.data() + shared,
                part.bytes);
    shared += part.bytes;
  }
  if (shared != Bytes())
    throw std::invalid_argument("missing shared session range");
  std::memcpy(dst.data() + at + shared, src.data() + at, src.size() - at);
}

void Model::AppendSession(const Session& session,
                          std::vector<std::uint8_t>& payload,
                          SharedRows& parts) const {
  const auto size = SessionBytes(session);
  const auto offset = payload.size();
  const auto* s = session.impl_.get();
  const auto* flag = core::GetEnv("SUPERROC_NEMO_SHARE_PREFIX");
  std::shared_ptr<SharedRows::Prefix> fresh;
  parts = {};
  // Trunk writes append at position. MTP can rewind independently,
  // and recurrent state changes on every token. Always save both in full.
  const bool share = !(flag && flag[0] == '0' && !flag[1]);
  if (share && session.position_ >= 4096 && !s->verify_open) {
    parts.prefix = s->live_prefix.lock();
    if (!parts.prefix || parts.prefix->count > session.position_ ||
        session.position_ - parts.prefix->count >= 8192) {
      try {
        fresh = std::make_shared<SharedRows::Prefix>();
        fresh->count = session.position_;
        fresh->data.resize(
            SessionSectionBytes(*s->config, fresh->count, 0).attention);
        parts.prefix = fresh;
      } catch (const std::bad_alloc&) {
        fresh.reset();
        parts.prefix.reset();
      }
    }
  }
  payload.resize(offset + size - parts.Bytes());
  SaveImage(session, std::span(payload).subspan(offset), &parts, fresh.get(),
            offset);
  if (fresh)
    s->live_prefix = fresh;
}

void Model::SaveImage(const Session& session, std::span<std::uint8_t> image,
                      SharedRows* parts, SharedRows::Prefix* fresh,
                      std::size_t offset) const {
  const std::size_t need = SessionBytes(session);
  const std::size_t shared = parts ? parts->Bytes() : 0;
  if (image.size() != need - shared) {
    throw std::invalid_argument("SaveSession: the image is not " +
                                std::to_string(need) + " bytes");
  }
  const Session::Impl* s = session.impl_.get();
  const NemoChonkConfig& c = *s->config;
  const SessionSections sections =
      SessionSectionBytes(c, session.position_, session.mtp_rows_);
  SessionImageHeader header{};
  header.magic = kSessionImageMagic;
  header.version = kSessionImageVersion;
  header.position = session.position_;
  header.mtp_rows = session.mtp_rows_;
  header.block_count = c.block_count;
  header.hidden = c.hidden_size;
  header.max_context = session.max_context_;
  header.streams_bytes = sections.streams;
  header.attention_bytes = sections.attention;
  header.recurrent_bytes = sections.recurrent;
  header.total_bytes = static_cast<std::uint64_t>(need);
  std::memcpy(image.data(), &header, sizeof header);

  std::size_t at = sizeof header;
  std::size_t cached = 0;
  const auto put = [&](const void* src, std::size_t bytes,
                       std::size_t width = 0) {
    if (shared && width) {
      const auto skip = parts->prefix->count * width;
      if (skip > bytes || skip > shared - cached)
        throw std::invalid_argument("invalid shared attention rows");
      if (fresh && hipMemcpy(fresh->data.data() + cached, src, skip,
                             hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("attention prefix capture failed");
      parts->slices.push_back({offset + at, skip});
      cached += skip;
      bytes -= skip;
      src = static_cast<const std::uint8_t*>(src) + skip;
    }
    if (bytes == 0) {
      return;
    }
    const hipError_t status =
        hipMemcpy(image.data() + at, src, bytes, hipMemcpyDeviceToHost);
    if (status != hipSuccess) {
      throw std::runtime_error(std::string("SaveSession: ") +
                               hipGetErrorString(status));
    }
    at += bytes;
  };
  put(s->streams, static_cast<std::size_t>(sections.streams));
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      continue;
    }
    const Session::Impl::AttentionCache& cache = s->attention[b];
    const std::uint64_t rows =
        b == c.trunk_block_count ? session.mtp_rows_ : session.position_;
    const auto plane = [&](const void* src, std::size_t dim) {
      const auto width = dim * sizeof(__half);
      put(src, rows * width, b == c.trunk_block_count ? 0 : width);
    };
    plane(cache.k, c.key_length);
    plane(cache.v, c.value_length);
    plane(cache.indexer, c.indexer_key_length);
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsGdp(b)) {
      continue;
    }
    const Session::Impl::RecurrentCache& cache = s->recurrent[b];
    const std::uint64_t channels =
        static_cast<std::uint64_t>(rocm::kGdpChannels);
    const std::uint64_t heads = c.ssm_group_count;
    const std::uint64_t key_dim = c.ssm_state_size;
    const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
    put(cache.conv, static_cast<std::size_t>((c.ssm_conv_kernel - 1) *
                                             channels * sizeof(float)));
    put(cache.delta,
        static_cast<std::size_t>(heads * value_dim * key_dim * sizeof(float)));
  }
  if (at != image.size() || cached != shared) {
    throw std::runtime_error("SaveSession: the sections do not add up");
  }
}

void Model::RestoreSession(Session& session,
                           std::span<const std::uint8_t> image) const {
  Session::Impl* s = session.impl_.get();
  if (s == nullptr || s->model.get() != this || s->config == nullptr) {
    throw std::invalid_argument(
        "RestoreSession: the session belongs to another model");
  }
  if (image.size() < sizeof(SessionImageHeader)) {
    throw std::invalid_argument("RestoreSession: the image is too short");
  }
  SessionImageHeader header{};
  std::memcpy(&header, image.data(), sizeof header);
  if (header.magic != kSessionImageMagic) {
    throw std::invalid_argument("RestoreSession: not a session image");
  }
  if (header.version != kSessionImageVersion) {
    throw std::invalid_argument("RestoreSession: unsupported image version " +
                                std::to_string(header.version));
  }
  const NemoChonkConfig& c = *s->config;
  if (header.block_count != c.block_count || header.hidden != c.hidden_size ||
      header.max_context != session.max_context_) {
    throw std::invalid_argument(
        "RestoreSession: the image is not this model and session's geometry");
  }
  if (header.position > session.max_context_ ||
      header.mtp_rows > session.max_context_) {
    throw std::invalid_argument(
        "RestoreSession: the image runs past the "
        "session's context");
  }
  const SessionSections sections =
      SessionSectionBytes(c, header.position, header.mtp_rows);
  if (header.streams_bytes != sections.streams ||
      header.attention_bytes != sections.attention ||
      header.recurrent_bytes != sections.recurrent ||
      header.total_bytes != image.size()) {
    throw std::invalid_argument(
        "RestoreSession: the image's byte counts do "
        "not match its position");
  }

  session.Reset();
  std::size_t at = sizeof header;
  const auto get = [&](void* dst, std::size_t bytes) {
    if (bytes == 0) {
      return;
    }
    const hipError_t status =
        hipMemcpy(dst, image.data() + at, bytes, hipMemcpyHostToDevice);
    if (status != hipSuccess) {
      throw std::runtime_error(std::string("RestoreSession: ") +
                               hipGetErrorString(status));
    }
    at += bytes;
  };
  s->prior_position = 0;
  get(s->streams, static_cast<std::size_t>(sections.streams));
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      continue;
    }
    const Session::Impl::AttentionCache& cache = s->attention[b];
    const std::uint64_t rows =
        b == c.trunk_block_count ? header.mtp_rows : header.position;
    get(cache.k,
        static_cast<std::size_t>(rows * c.key_length * sizeof(__half)));
    get(cache.v,
        static_cast<std::size_t>(rows * c.value_length * sizeof(__half)));
    get(cache.indexer,
        static_cast<std::size_t>(rows * c.indexer_key_length * sizeof(__half)));
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsGdp(b)) {
      continue;
    }
    const Session::Impl::RecurrentCache& cache = s->recurrent[b];
    const std::uint64_t channels =
        static_cast<std::uint64_t>(rocm::kGdpChannels);
    const std::uint64_t heads = c.ssm_group_count;
    const std::uint64_t key_dim = c.ssm_state_size;
    const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
    get(cache.conv, static_cast<std::size_t>((c.ssm_conv_kernel - 1) *
                                             channels * sizeof(float)));
    get(cache.delta,
        static_cast<std::size_t>(heads * value_dim * key_dim * sizeof(float)));
  }
  if (at != image.size()) {
    throw std::runtime_error("RestoreSession: the sections do not add up");
  }
  session.position_ = header.position;
  session.mtp_rows_ = header.mtp_rows;
}

void Session::Reset() {
  if (impl_ == nullptr) {
    return;
  }
  std::string ignored;
  (void)impl_->Clear(&ignored);
  impl_->live_prefix.reset();
  position_ = 0;
  mtp_rows_ = 0;
}

bool Session::Forward(std::span<const std::uint32_t> tokens, ForwardOutput* out,
                      bool keep_rows, std::string* error_msg) {
  if (impl_ == nullptr || impl_->model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "the forward pass covers no token";
    }
    return false;
  }
  const std::uint32_t remaining = max_context_ - position_;
  if (tokens.size() > static_cast<std::size_t>(remaining)) {
    if (error_msg != nullptr) {
      *error_msg = "the forward pass needs " + std::to_string(tokens.size()) +
                   " positions but only " + std::to_string(remaining) +
                   " remain";
    }
    return false;
  }
  std::string error;
  bool ok = false;
  try {
    ok = impl_->Forward(tokens, position_, keep_rows, out, &error);
  } catch (const std::exception& e) {
    error = e.what();
    ok = false;
  }
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  position_ += static_cast<std::uint32_t>(tokens.size());
  return true;
}

void Session::SetDumpLayer(std::uint32_t layer) {
  if (impl_ == nullptr) {
    return;
  }
  impl_->dump_layer = layer;
  impl_->dump = Session::Impl::Dump{};
}

void Session::SetStageTiming(bool enabled) {
  if (impl_ == nullptr) {
    return;
  }
  impl_->stage_timing = enabled;
  if (!enabled) {
    impl_->StageReset();
  }
}

StageTimes Session::LastStageTimes() const {
  return impl_ == nullptr ? StageTimes{} : impl_->stage_times;
}

bool Session::DumpLayer(std::uint32_t layer, const std::string& dir,
                        std::string* error_msg) const {
  if (impl_ == nullptr || !impl_->dump.valid || impl_->dump.layer != layer) {
    if (error_msg != nullptr) {
      *error_msg = "block " + std::to_string(layer) + " has no recorded block";
    }
    return false;
  }
  std::string prefix = dir;
  if (!prefix.empty() && prefix.back() != '/') {
    prefix += '/';
  }
  prefix += "layer_" + std::to_string(layer) + "_";
  const Session::Impl::Dump& dump = impl_->dump;
  struct Output {
    const char* suffix;
    const std::vector<float>* data;
  };
  const Output outputs[] = {{"a.bin", &dump.a},
                            {"sc.bin", &dump.sc},
                            {"y.bin", &dump.y},
                            {"streams.bin", &dump.streams}};
  for (const Output& output : outputs) {
    const std::string path = prefix + output.suffix;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
      if (error_msg != nullptr) {
        *error_msg = "cannot open " + path;
      }
      return false;
    }
    const auto bytes =
        static_cast<std::streamsize>(output.data->size() * sizeof(float));
    file.write(reinterpret_cast<const char*>(output.data->data()), bytes);
    if (!file) {
      if (error_msg != nullptr) {
        *error_msg = "cannot write " + path;
      }
      return false;
    }
  }
  return true;
}

// Priming needs only the trailing block's KV and index keys. No queries,
// attention output, experts or vocabulary projection are consumed here.
// All buffers are borrowed from the completed trunk pass.
bool Session::ForwardPrimed(std::span<const std::uint32_t> tokens,
                            ForwardOutput* out,
                            const std::function<void()>& on_logits,
                            std::string* error_msg) {
  if (!impl_ || !impl_->model || impl_->verify_open || tokens.empty() ||
      tokens.size() > max_context_ - position_ || !out)
    return Fail(error_msg, "invalid prompt prime state or size");
  const std::uint32_t first = position_;
  if (!impl_->Forward(tokens, position_, true, out, error_msg, false, true,
                      nullptr, true))
    return false;
  position_ += static_cast<std::uint32_t>(tokens.size());
  if (on_logits)
    on_logits();
  return PrimeImpl({}, tokens.subspan(1), first + 1, true, error_msg);
}

bool Session::PrimeMtp(std::span<const float> rows,
                       std::span<const std::uint32_t> tokens,
                       std::string* error_msg, std::uint32_t token_position) {
  return PrimeImpl(rows, tokens, token_position, false, error_msg);
}

bool Session::PrimeImpl(std::span<const float> rows,
                        std::span<const std::uint32_t> tokens,
                        std::uint32_t token_position, bool from_forward,
                        std::string* error_msg) {
  if (!impl_ || impl_->verify_open ||
      tokens.size() > max_context_ - mtp_rows_ ||
      (from_forward ? impl_->scratch_tokens != tokens.size() + 1
                    : tokens.size() * impl_->widths.hidden != rows.size())) {
    return Fail(error_msg, "invalid MTP prime shape, capacity or state");
  }
  if (tokens.empty())
    return true;
  if (impl_->config != nullptr && impl_->config->nextn_predict_layers == 0) {
    return Fail(error_msg, "the artifact has no trailing prediction block");
  }
  auto& p = *impl_;
  const auto n = static_cast<std::uint32_t>(tokens.size());
  const auto h = p.widths.hidden;
  for (auto token : tokens) {
    if (token >= p.widths.vocab)
      return Fail(error_msg, "invalid prime token");
  }
  // Rebuilding the scratch layout for n instead of n+1 would move tmp1.
  // Keep the existing layout until the prompt rows have been consumed.
  if (!from_forward && !p.BuildWork(n, error_msg))
    return false;
  const auto& w = *p.weights;
  const auto& c = *p.config;
  const auto& l = w.layers[c.trunk_block_count];
  auto& s = p.scratch;
  auto& cache = p.attention[c.trunk_block_count];
  const auto& d = l.dsa;
  if (s.fp16_width < 2 * h ||
      hipMemcpy(s.ids3, tokens.data(), tokens.size_bytes(),
                hipMemcpyHostToDevice) != hipSuccess ||
      (!from_forward && hipMemcpy(s.a, rows.data(), rows.size_bytes(),
                                  hipMemcpyHostToDevice) != hipSuccess)) {
    return Fail(error_msg, "MTP prime upload failed");
  }
  superroc::hip::LaunchBatchedEmbeddingLookup(
      w.token_embd.data, w.token_embd.type, s.ids3, s.sc, n, h, nullptr);
  p.images.Inject(s.sc, token_position, n, h, 1, nullptr);
  superroc::hip::LaunchBatchedRMSNorm(s.sc, F32Of(l.nextn_enorm.tensor), s.y,
                                      nullptr, n, h, c.rms_eps, nullptr);
  superroc::hip::LaunchBatchedRMSNorm(from_forward ? s.tmp1 : s.a,
                                      F32Of(l.nextn_hnorm.tensor), s.f, nullptr,
                                      n, h, c.rms_eps, nullptr);
  const auto pitch = h * sizeof(float);
  if (hipMemcpy2DAsync(s.streams, pitch * 2, s.y, pitch, pitch, n,
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess ||
      hipMemcpy2DAsync(s.streams + h, pitch * 2, s.f, pitch, pitch, n,
                       hipMemcpyDeviceToDevice, nullptr) != hipSuccess) {
    return Fail(error_msg, "MTP prime interleave failed");
  }
  if (!p.Cast(s.streams, s.fp16x, n, 2 * h, error_msg) ||
      !p.Project(l.nextn_eh_proj, s.streams, s.fp16x, s.u, n, error_msg))
    return false;
  superroc::hip::LaunchBatchedRMSNorm(s.u, F32Of(l.attn_norm.tensor), s.a,
                                      nullptr, n, h, c.rms_eps, nullptr);
  if (!p.Cast(s.a, s.fp16x, n, h, error_msg) ||
      !p.Project(d.attn_k, s.a, s.fp16x, s.kdsa, n, error_msg) ||
      !p.Project(d.attn_v, s.a, s.fp16x, s.vdsa, n, error_msg) ||
      !p.Project(d.indexer_attn_k, s.a, s.fp16x, s.kraw, n, error_msg))
    return false;
  if (!rocm::DsaIndexerKey(s.kraw, F32Of(d.indexer_k_norm),
                           F32Of(d.indexer_k_norm_bias), cache.indexer, n,
                           mtp_rows_, c.layer_norm_eps, nullptr) ||
      !rocm::DsaKvAppend(s.kdsa, s.vdsa, cache.k, cache.v, n, mtp_rows_,
                         nullptr) ||
      hipStreamSynchronize(nullptr) != hipSuccess)
    return Fail(error_msg, "MTP cache append failed");
  mtp_rows_ += n;
  return true;
}

bool Session::Draft(std::span<const float> h, std::uint32_t next_token,
                    DraftOutput* out, std::string* error_msg) {
  if (impl_ == nullptr || impl_->model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (mtp_rows_ >= max_context_) {
    if (error_msg != nullptr) {
      *error_msg = "the prediction block's cache holds " +
                   std::to_string(mtp_rows_) + " rows, the whole context";
    }
    return false;
  }
  std::string error;
  bool ok = false;
  try {
    ok = impl_->Draft(h, next_token, mtp_rows_, out, &error);
  } catch (const std::exception& e) {
    error = e.what();
    ok = false;
  }
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  ++mtp_rows_;
  return true;
}

void Session::RollbackMtp(std::uint32_t rows) noexcept {
  if (rows < mtp_rows_) {
    mtp_rows_ = rows;
  }
}

bool Session::DraftChain(std::span<const float> h, std::uint32_t next_token,
                         std::uint32_t depth, DraftChainOutput* out,
                         std::string* error_msg) {
  if (impl_ == nullptr || impl_->model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (out == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the draft chain has no output";
    }
    return false;
  }
  out->steps.clear();
  out->tokens.clear();
  if (depth == 0) {
    if (error_msg != nullptr) {
      *error_msg = "the draft chain drafts no token";
    }
    return false;
  }
  const std::uint64_t room =
      static_cast<std::uint64_t>(max_context_) - mtp_rows_;
  if (depth > room) {
    if (error_msg != nullptr) {
      *error_msg = "the prediction block's cache holds " +
                   std::to_string(mtp_rows_) + " rows and the chain needs " +
                   std::to_string(depth) + " more, over the whole context";
    }
    return false;
  }
  out->tokens.push_back(next_token);
  std::vector<float> h_row(h.begin(), h.end());
  std::uint32_t token = next_token;
  for (std::uint32_t step = 0; step < depth; ++step) {
    DraftOutput step_out;
    if (!Draft(h_row, token, &step_out, error_msg)) {
      return false;
    }
    std::uint32_t picked = 0;
    if (!ArgmaxOf(step_out.logits, &picked, error_msg)) {
      return false;
    }
    out->tokens.push_back(picked);
    h_row = step_out.hidden;
    out->steps.push_back(std::move(step_out));
    token = picked;
  }
  return true;
}

bool Session::DraftChainTokens(std::span<const float> h,
                               std::uint32_t next_token, std::uint32_t depth,
                               std::vector<std::uint32_t>* tokens,
                               std::string* error_msg,
                               std::span<const float> prior,
                               std::uint32_t* alternate, bool reuse_prior,
                               LeafProposal* proposal) {
  if (proposal)
    *proposal = {};
  bool reuse_device_prior = reuse_prior;
  if (reuse_device_prior && (!impl_ || !impl_->prior_row || !position_ ||
                             impl_->prior_position != position_)) {
    // A host prior lets sampled MTP fall back after reset, restore or a
    // plain step. An empty host span keeps the greedy stale-prior failure.
    if (impl_ && impl_->model && prior.size() == impl_->widths.vocab)
      reuse_device_prior = false;
    else
      return Fail(error_msg, "draft prior is stale");
  }
  if (alternate)
    *alternate = ~0u;
  if (impl_ == nullptr || impl_->model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (tokens == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the draft chain has no token output";
    }
    return false;
  }
  tokens->clear();
  if (depth == 0) {
    if (error_msg != nullptr) {
      *error_msg = "the draft chain drafts no token";
    }
    return false;
  }
  const std::uint64_t room =
      static_cast<std::uint64_t>(max_context_) - mtp_rows_;
  if (depth > room) {
    if (error_msg != nullptr) {
      *error_msg = "the prediction block's cache holds " +
                   std::to_string(mtp_rows_) + " rows and the chain needs " +
                   std::to_string(depth) + " more, over the whole context";
    }
    return false;
  }
  const std::uint32_t hidden = impl_->widths.hidden;
  if (h.size() != hidden) {
    if (error_msg != nullptr) {
      *error_msg = "the draft input is not one hidden row";
    }
    return false;
  }
  tokens->push_back(next_token);
  std::uint32_t token = next_token;
  std::string error;
  bool ok = false;
  try {
    const char* mode = core::GetEnv("SUPERROC_NEMO_MTP_SCREEN");
    const auto vocab = impl_->widths.vocab;
    const bool band =
        impl_->head_fp4 && mode && std::string_view(mode) == "band" &&
        (reuse_device_prior || prior.size() == vocab) &&
        vocab > rocm::kNcDraftPrefix && vocab % 32 == 0 && hidden % 1024 == 0;
    if (!impl_->BuildWork(1, error_msg))
      return false;
    auto& work = impl_->scratch;
    // The target row matrix is unused until verification. It stays
    // disjoint from the draft head, its workspace and the input prior.
    if (depth > (8ull * vocab * sizeof(float)) / sizeof(rocm::DraftPick))
      return Fail(error_msg, "draft chain exceeds pick storage");
    auto* picks = reinterpret_cast<rocm::DraftPick*>(work.logits_rows);
    std::vector<rocm::DraftPick> host(depth);
    const auto* band_prior =
        !band ? nullptr
              : (reuse_device_prior ? impl_->prior_row : work.screen.screen);
    if (band && !reuse_device_prior &&
        hipMemcpyAsync(work.screen.screen, prior.data(), prior.size_bytes(),
                       hipMemcpyHostToDevice, nullptr) != hipSuccess)
      return Fail(error_msg, "could not stage MTP prior");
    // A width decision after the whole chain is too late to save draft work.
    // Read each small pick only when selecting depth on this round.
    const char* gate = core::GetEnv("SUPERROC_NEMO_EARLY_GAP");
    const unsigned early = band && depth > 1 && gate && gate[0] >= '1' &&
                                   gate[0] <= '9' && !gate[1]
                               ? gate[0] - '0'
                               : 0;
    for (unsigned step = 0; step < depth; ++step) {
      if (!impl_->RunMtpBlock(token, mtp_rows_ + step, h.data(), step > 0,
                              error_msg, band_prior,
                              step ? &picks[step - 1].id : nullptr) ||
          !rocm::NcDraftPick(work.logits, vocab, band, picks + step, nullptr,
                             proposal != nullptr))
        return Fail(error_msg, "draft block or selection failed");
      if (early) {
        if (hipMemcpy(&host[step], picks + step, sizeof(*picks),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return Fail(error_msg, "could not read early draft gap");
        if (host[step].gap < early) {
          host.resize(step + 1);
          break;
        }
      }
    }
    if (!early && hipMemcpy(host.data(), picks, depth * sizeof(*picks),
                            hipMemcpyDeviceToHost) != hipSuccess)
      return Fail(error_msg, "could not fetch draft chain");
    const char* limit = core::GetEnv("SUPERROC_NEMO_CHAIN_GAP");
    // The draft-only filter controls how many candidates reach verification.
    const bool full = limit && std::string_view(limit) == "0";
    const bool relaxed = limit && std::string_view(limit) == "1";
    float gap = INFINITY;
    for (const auto& pick : host) {
      if (pick.id >= vocab || !(pick.gap >= 0))
        return Fail(error_msg, "invalid draft scores");
      tokens->push_back(pick.id);
      gap = std::min(gap, pick.gap);
      if (band && !full &&
          gap < (relaxed ? 1.0F : (tokens->size() == 2 ? 2.0F : 3.0F)))
        break;
    }
    // The leaf has no drafted descendants. Its input, hence the MTP cache,
    // is independent of which of these two output tokens we propose.
    if (proposal && tokens->size() >= 2) {
      const auto& leaf = host[tokens->size() - 2];
      static_assert(sizeof(leaf.ids) == sizeof(proposal->ids));
      proposal->valid = true;
      for (unsigned i = 0; i < 16; ++i) {
        const auto id = leaf.ids[i];
        if (id >= vocab || !std::isfinite(leaf.scores[i]) ||
            std::find(leaf.ids, leaf.ids + i, id) != leaf.ids + i) {
          proposal->valid = false;
          break;
        }
        proposal->ids[i] = id;
        proposal->scores[i] = leaf.scores[i];
      }
    }
    if (alternate && band && tokens->size() < 8 &&
        position_ + tokens->size() < std::min(max_context_, rocm::kDsaTopK)) {
      const auto& leaf = host[tokens->size() - 2];
      // A third target row is expensive. Spend it only on near ties.
      // Leave the fixed tree available for equivalence tests.
      const char* policy = core::GetEnv("SUPERROC_NEMO_TREE");
      const bool selective = policy && std::string_view(policy) == "selective";
      if ((!selective || leaf.gap <= 0.25F) && leaf.sibling != leaf.id &&
          leaf.sibling < vocab)
        *alternate = leaf.sibling;
    }
    mtp_rows_ += tokens->size() - 1;
    ok = true;
  } catch (const std::exception& e) {
    error = e.what();
    ok = false;
  }
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  return true;
}

bool Session::Verify(std::span<const std::uint32_t> tokens, VerifyOutput* out,
                     std::string* error_msg, bool copy_logits, bool fork_leaf,
                     float shortlist_margin) {
  if (fork_leaf &&
      (tokens.size() < 3 || position_ + tokens.size() > rocm::kDsaTopK))
    return Fail(error_msg, "invalid verification fork");
  if (impl_ == nullptr || impl_->model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (out == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the verify pass has no output";
    }
    return false;
  }
  out->logits.clear();
  out->rows.clear();
  out->argmax.clear();
  if (tokens.empty() || tokens.size() > kVerifyRows ||
      (fork_leaf && tokens.size() > kSmallVerifyRows)) {
    if (error_msg != nullptr) {
      *error_msg = "the verify pass covers " + std::to_string(tokens.size()) +
                   " rows, not 1.." + std::to_string(kVerifyRows);
    }
    return false;
  }
  const std::uint64_t remaining =
      static_cast<std::uint64_t>(max_context_) - position_;
  if (tokens.size() > remaining) {
    if (error_msg != nullptr) {
      *error_msg = "the verify pass needs " + std::to_string(tokens.size()) +
                   " positions but only " + std::to_string(remaining) +
                   " remain";
    }
    return false;
  }
  for (std::uint32_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] >= impl_->widths.vocab) {
      if (error_msg != nullptr) {
        *error_msg = "verify token " + std::to_string(tokens[i]) +
                     " is outside the vocabulary";
      }
      return false;
    }
  }
  impl_->fork_leaf = fork_leaf;
  if (!impl_->SnapshotVerify(error_msg)) {
    return false;
  }
  ForwardOutput pass;
  std::string error;
  bool ok = false;
  try {
    ok = impl_->Forward(tokens, position_, false, &pass, &error,
                        /*all_row_logits=*/true, copy_logits,
                        copy_logits ? nullptr : &out->argmax, false,
                        shortlist_margin);
  } catch (const std::exception& e) {
    if (error_msg != nullptr) {
      *error_msg = e.what();
    }
    return false;
  }
  if (!ok) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  out->logits = std::move(pass.logits);
  out->rows = std::move(pass.rows);
  impl_->verify_tokens.assign(tokens.begin(), tokens.end());
  impl_->verify_start = position_;
  impl_->verify_open = true;
  return true;
}

bool Session::ReadPrior(std::vector<float>* out) const {
  if (!impl_ || !out || !impl_->prior_row || !position_ ||
      impl_->prior_position != position_)
    return false;
  out->resize(impl_->widths.vocab);
  return hipMemcpy(out->data(), impl_->prior_row, out->size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess;
}

bool Session::HeadRow(std::span<const float> row, std::vector<float>* out,
                      std::string* error_msg) const {
  if (impl_ == nullptr || impl_->model == nullptr || out == nullptr ||
      impl_->verify_open || position_ == 0 ||
      row.size() != impl_->widths.hidden)
    return Fail(error_msg, "no head row to score");
  const Scratch& s = impl_->scratch;
  if (hipMemcpy(s.hfin, row.data(), row.size_bytes(), hipMemcpyHostToDevice) !=
      hipSuccess)
    return Fail(error_msg, HipError("copying the head row"));
  if (!impl_->Project(impl_->weights->output, s.hfin, nullptr, s.logits, 1,
                      error_msg))
    return false;
  out->resize(impl_->widths.vocab);
  if (hipMemcpy(out->data(), s.logits, out->size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return Fail(error_msg, HipError("copying the head row's logits"));
  return true;
}

bool Session::HeadRows(std::span<const float> rows, std::vector<float>* out,
                       std::string* error_msg) const {
  const std::size_t hidden = impl_ == nullptr ? 0 : impl_->widths.hidden;
  if (hidden == 0 || impl_->model == nullptr || out == nullptr ||
      impl_->verify_open || position_ == 0 || rows.empty() ||
      rows.size() % hidden != 0 || rows.size() > kSmallVerifyRows * hidden) {
    return Fail(error_msg, "no head rows to score");
  }
  const auto count = static_cast<std::uint32_t>(rows.size() / hidden);
  const Scratch& s = impl_->scratch;
  if (hipMemcpy(s.tmp1, rows.data(), rows.size_bytes(),
                hipMemcpyHostToDevice) != hipSuccess) {
    return Fail(error_msg, HipError("copying the head rows"));
  }
  if (!impl_->Project(impl_->weights->output, s.tmp1, nullptr, s.logits_rows,
                      count, error_msg)) {
    return false;
  }
  out->resize(static_cast<std::size_t>(count) * impl_->widths.vocab);
  if (hipMemcpy(out->data(), s.logits_rows, out->size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return Fail(error_msg, HipError("copying the head rows' logits"));
  }
  return true;
}

bool Session::CommitVerify(std::uint32_t accepted, std::string* error_msg,
                           bool alternate, bool retain_prior) {
  if (impl_ == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "the session is not attached to a model";
    }
    return false;
  }
  if (!impl_->verify_open) {
    if (error_msg != nullptr) {
      *error_msg = "no verify pass is open";
    }
    return false;
  }
  const std::uint32_t count =
      static_cast<std::uint32_t>(impl_->verify_tokens.size());
  const unsigned path = count - impl_->fork_leaf;
  if (alternate && (!impl_->fork_leaf || accepted + 1 != path))
    return Fail(error_msg, "invalid alternate leaf");
  if (accepted >= path) {
    if (error_msg != nullptr) {
      *error_msg = "the verify pass kept " + std::to_string(accepted) +
                   " drafts of " + std::to_string(count - 1);
    }
    return false;
  }
  const std::uint32_t start = impl_->verify_start;
  const std::uint32_t keep = accepted + 1;
  impl_->prior_position = 0;
  if (retain_prior) {
    const size_t vocab = impl_->widths.vocab;
    if (!impl_->prior_row)
      impl_->prior_row = static_cast<float*>(impl_->Add(vocab * sizeof(float)));
    const unsigned row = alternate ? path : accepted;
    // A long pass projected its rows in blocks: this one again.
    if (count > kSmallVerifyRows && impl_->prior_row) {
      if (!impl_->Project(impl_->weights->output,
                          impl_->scratch.tmp1 + row * impl_->widths.hidden,
                          nullptr, impl_->scratch.logits_rows, 1, error_msg))
        return false;
    }
    if (count < 2 || !impl_->prior_row ||
        hipMemcpyAsync(impl_->prior_row,
                       impl_->scratch.logits_rows +
                           (count > kSmallVerifyRows ? 0 : row * vocab),
                       vocab * sizeof(float), hipMemcpyDeviceToDevice,
                       nullptr) != hipSuccess)
      return Fail(error_msg, "retaining verified distribution failed");
    impl_->prior_position = start + keep;
  }
  if (alternate) {
    // Promote the alternate KV and captured recurrence inputs, then
    // replay the selected prefix from the pre-pass snapshot.
    auto promote = [](auto* rows, size_t i, size_t width) {
      return hipMemcpyAsync(rows + i * width, rows + (i + 1) * width,
                            width * sizeof(*rows), hipMemcpyDeviceToDevice,
                            nullptr) == hipSuccess;
    };
    unsigned slot = 0;
    for (unsigned b = 0; b < impl_->config->trunk_block_count; ++b) {
      if (impl_->config->IsGdp(b)) {
        const size_t i = 8 * slot++ + accepted;
        if (!promote(impl_->verify_mixed, i, rocm::kGdpChannels) ||
            !promote(impl_->verify_beta, i, rocm::kGdpBetaWidth) ||
            !promote(impl_->verify_alpha, i, rocm::kGdpHeads))
          return Fail(error_msg, "alternate recurrence copy failed");
      } else {
        auto& kv = impl_->attention[b];
        const auto i = start + accepted;
        if (!promote(kv.k, i, rocm::kDsaHeadDim) ||
            !promote(kv.v, i, rocm::kDsaHeadDim) ||
            !promote(kv.indexer, i, rocm::kDsaIndexerDim))
          return Fail(error_msg, "alternate cache copy failed");
      }
    }
  }
  if (keep < path || alternate) {
    // Drafts were rejected: roll the recurrent states and the streams back
    // to the pre-pass snapshot and re-advance the recurrent states over the
    // kept rows from the inputs the verify pass captured. The trunk's KV and
    // indexer rows are position-indexed, so the rows past the kept ones are
    // retired by resetting the position; the kept rows stay as the pass
    // wrote them.
    if (!impl_->RestoreVerify(error_msg)) {
      return false;
    }
    if (count > kSmallVerifyRows) {
      // Only a small pass keeps the inputs of its rows. The kept rows of a long
      // one run again, which writes the same cache rows once more.
      ForwardOutput again;
      std::string error;
      if (!impl_->Forward(std::span(impl_->verify_tokens).first(keep), start,
                          false, &again, &error)) {
        if (error_msg != nullptr)
          *error_msg = error;
        return false;
      }
    } else if (!impl_->ReplayGdp(keep, error_msg)) {
      return false;
    }
  }
  position_ = start + keep;
  // The prediction block's cache: undo the rejected drafts' rows (an
  // all-accepted pass leaves the counter where the chain left it).
  const std::uint32_t mtp_target = start + accepted;
  if (mtp_rows_ > mtp_target) {
    mtp_rows_ = mtp_target;
  }
  impl_->fork_leaf = false;
  impl_->verify_open = false;
  impl_->verify_tokens.clear();
  return true;
}

}  // namespace superroc::models::nemochonk
