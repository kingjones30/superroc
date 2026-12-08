// Inkling 2: dense-projection inventory + launcher microbench.
//
// For each dense projection of the prompt pass: weight type (from the loaded
// model), M/N/K at the Q5 bench width (M=512 rows), which launcher today's
// PrefillDenseGemm dispatches it to, and hipEvent ms + achieved TFLOPS for
// the current launcher and for each SPEC candidate:
//   gemm.hpp:182 LaunchBatchedQuantGEMM (bf16 activation, direct),
//   gemm.hpp:259 LaunchBatchedQuantGEMMPreQuantized (q8_1 activation,
//             quantized once and shared),
//   ops/prefill_fp16.hpp:23 LaunchBatchedQuantGEMMFp16 (fp16 activation).
// Numerics vs the current path are reported (max abs diff + rel), gates for
// the fast path itself come later. Report-only: exit 0 when every attempted
// shape prints a table line.
//   argv[1] / SUPERROC_INK_GGUF      the Q8_0 model file (required)
//   argv[2] / SUPERROC_INK_GGUF_FP4   the FP4-FAST model file (optional)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_proj_bench_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
constexpr std::uint32_t kRows = 512;
hipStream_t g_stream = nullptr;

const char* OnlyFilter() {
  const char* v = std::getenv("Q5_ONLY");
  return (v != nullptr) ? v : "";
}

struct HipEventTimer {
  hipEvent_t start{nullptr};
  hipEvent_t stop{nullptr};
  HipEventTimer() {
    if (hipEventCreate(&start) != hipSuccess ||
        hipEventCreate(&stop) != hipSuccess) {
      throw std::runtime_error("hipEventCreate failed");
    }
  }
  ~HipEventTimer() {
    if (start != nullptr) {
      (void)hipEventDestroy(start);
    }
    if (stop != nullptr) {
      (void)hipEventDestroy(stop);
    }
  }
};

float TimeIt(int iters, const std::function<void()>& fn) {
  HipEventTimer timer;
  // Warmup (not timed).
  for (int i = 0; i < 2; ++i) {
    fn();
  }
  (void)hipStreamSynchronize(g_stream);
  std::vector<float> samples;
  for (int i = 0; i < iters; ++i) {
    (void)hipEventRecord(timer.start, g_stream);
    fn();
    (void)hipEventRecord(timer.stop, g_stream);
    (void)hipEventSynchronize(timer.stop);
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, timer.start, timer.stop);
    samples.push_back(ms);
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

const char* CurrentLauncher(superroc::core::GgmlType type) {
  using superroc::core::GgmlType;
  if (type == GgmlType::kQ8_0) {
    return "LaunchBatchedQuantGEMMFp32";
  }
  if (type == GgmlType::kF32) {
    return "LaunchBatchedGEMM(fp32)";
  }
  if (type == GgmlType::kF16 || type == GgmlType::kBF16) {
    return "LaunchBatchedGEMM(bf16)";
  }
  return "LaunchBatchedQuantGEMMFp32(fallback)";
}

void FillFp32(float* d_x, std::size_t n) {
  std::mt19937 rng(20261122);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> h(n);
  for (auto& v : h) {
    v = dist(rng);
  }
  if (hipMemcpy(d_x, h.data(), n * sizeof(float), hipMemcpyHostToDevice) !=
      hipSuccess) {
    throw std::runtime_error("H2D activation copy failed");
  }
}

void* DevAlloc(std::size_t bytes) {
  void* p = nullptr;
  if (bytes == 0) {
    return nullptr;
  }
  if (hipMalloc(&p, bytes) != hipSuccess) {
    throw std::runtime_error("hipMalloc failed");
  }
  return p;
}

// Max |cand - ref| and rel over n.
void DiffStats(const float* d_ref, const float* d_cand, std::size_t n,
               float* max_abs, float* rel) {
  std::vector<float> h_ref(n), h_cand(n);
  if (hipMemcpy(h_ref.data(), d_ref, n * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(h_cand.data(), d_cand, n * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    throw std::runtime_error("D2H diff copy failed");
  }
  double num = 0.0;
  double den = 0.0;
  float mx = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    const float d = std::fabs(h_cand[i] - h_ref[i]);
    mx = std::max(mx, d);
    num += static_cast<double>(d) * d;
    den += static_cast<double>(h_ref[i]) * h_ref[i];
  }
  *max_abs = mx;
  *rel = static_cast<float>(std::sqrt(num / std::max(den, 1e-30)));
}

/// True when a weight blob holds at least the m_out x k_in matrix its type
/// encodes. The dense launchers read that whole matrix: a tensor the file
/// does not bind (no data, zero bytes) or binds smaller must not reach the
/// GPU, where the kernel would read from address zero or past the blob and
/// fault the device. A type without a known encoded size only needs data.
bool BlobCoversShape(superroc::core::GgmlType type, const void* w_data,
                     std::size_t w_bytes, std::size_t m_out, std::size_t k_in) {
  if (w_data == nullptr || w_bytes == 0 || m_out == 0 || k_in == 0) {
    return false;
  }
  const std::size_t need =
      superroc::quant::EncodedSizeBytes(type, m_out * k_in);
  return need == 0 || w_bytes >= need;
}

void BenchShape(const std::string& tag, const char* proj,
                superroc::core::GgmlType type, const void* w_data,
                std::size_t w_bytes, std::size_t m_out, std::size_t k_in) {
  using superroc::core::GgmlType;
  using superroc::hip::LaunchBatchedGEMM;
  using superroc::hip::LaunchBatchedQuantGEMM;
  using superroc::hip::LaunchBatchedQuantGEMMFp16;
  using superroc::hip::LaunchBatchedQuantGEMMFp32;
  using superroc::hip::LaunchBatchedQuantGEMMPreQuantized;
  using superroc::hip::LaunchFloatToBfloat16;
  using superroc::hip::LaunchFloatToFp16;
  using superroc::hip::LaunchQuantizeActivationQ8_1FromFp32;
  using superroc::hip::QuantizedActivationBytes;
  const std::uint32_t n = kRows;
  const double flops = 2.0 * n * m_out * k_in;
  const auto tflops = [&](float ms) {
    return flops / std::max<double>(ms / 1000.0, 1e-9) / 1e12;
  };
  const std::string only = OnlyFilter();
  if (!only.empty() && std::string(proj).find(only) == std::string::npos) {
    return;
  }
  const int iters = (flops > 4e10) ? 3 : 10;
  if (!BlobCoversShape(type, w_data, w_bytes, m_out, k_in)) {
    std::cout << "proj " << tag << " " << proj
              << " type=" << superroc::core::ToString(type) << " N=" << m_out
              << " K=" << k_in << " SKIP (tensor not bound for this shape:"
              << " bytes=" << w_bytes << ")\n";
    return;
  }

  float* d_x =
      static_cast<float*>(DevAlloc(static_cast<std::size_t>(n) * k_in * 4));
  float* d_ref =
      static_cast<float*>(DevAlloc(static_cast<std::size_t>(n) * m_out * 4));
  float* d_y =
      static_cast<float*>(DevAlloc(static_cast<std::size_t>(n) * m_out * 4));
  void* d_w = DevAlloc(w_bytes);
  if (hipMemcpy(d_w, w_data, w_bytes, hipMemcpyHostToDevice) != hipSuccess) {
    throw std::runtime_error(std::string("H2D weight copy failed for ") + proj);
  }
  FillFp32(d_x, static_cast<std::size_t>(n) * k_in);
  // Auxiliary activation buffers (kept alive across candidates).
  void* d_bf16 = DevAlloc(static_cast<std::size_t>(n) * k_in * 2);
  void* d_fp16 = DevAlloc(static_cast<std::size_t>(n) * k_in * 2);
  void* d_q8 = DevAlloc(QuantizedActivationBytes(n, k_in));

  std::cout << "proj " << tag << " " << proj
            << " type=" << superroc::core::ToString(type) << " M=" << n
            << " N=" << m_out << " K=" << k_in << " gflop=" << flops / 1e9
            << " current=" << CurrentLauncher(type) << "\n";

  // (a) current path.
  {
    float ms = 0.0F;
    try {
      if (type == GgmlType::kQ8_0) {
        ms = TimeIt(iters, [&] {
          LaunchBatchedQuantGEMMFp32(type, d_w, d_x, d_ref, n, m_out, k_in,
                                     g_stream);
        });
      } else if (type == GgmlType::kF32) {
        ms = TimeIt(iters, [&] {
          LaunchBatchedGEMM(d_w, false, d_x, d_ref, n, m_out, k_in, g_stream);
        });
      } else if (type == GgmlType::kBF16) {
        ms = TimeIt(iters, [&] {
          LaunchBatchedGEMM(d_w, true, d_x, d_ref, n, m_out, k_in, g_stream);
        });
      } else {
        // Any other type (the ROCmFP4 blobs among them) is NOT a dense BF16
        // matrix: the dense kernel would read m_out*k_in*2 bytes from a
        // smaller blob and fault the GPU (two resets on 2026-11-22, each of
        // which killed the live seats). Report and skip.
        std::cout << "  current SKIP (type " << superroc::core::ToString(type)
                  << " has no dense bench path)\n";
        ms = -1.0F;
      }
      if (ms >= 0.0F) {
        std::cout << "  current ms=" << ms << " tflops=" << tflops(ms) << "\n";
      }
    } catch (const std::exception& e) {
      std::cout << "  current THREW " << e.what() << "\n";
      g_fail = 1;
    }
  }
  if (type != GgmlType::kQ8_0) {
    std::cout << "  candidates SKIP (non-Q8_0 weight)\n";
  } else {
    // (b) direct bf16-activation WMMA path.
    try {
      const float cms = TimeIt(iters, [&] {
        LaunchFloatToBfloat16(d_x, d_bf16, static_cast<std::size_t>(n) * k_in,
                              g_stream);
      });
      const float ms = TimeIt(iters, [&] {
        LaunchBatchedQuantGEMM(type, d_w, d_bf16, d_y, n, m_out, k_in,
                               g_stream);
      });
      float mx = 0.0F;
      float rel = 0.0F;
      DiffStats(d_ref, d_y, static_cast<std::size_t>(n) * m_out, &mx, &rel);
      std::cout << "  quant_bf16 convert_ms=" << cms << " gemm_ms=" << ms
                << " tflops=" << tflops(ms) << " maxdiff=" << mx
                << " rel=" << rel << "\n";
    } catch (const std::exception& e) {
      std::cout << "  quant_bf16 THREW " << e.what() << "\n";
    }
    // (c) pre-quantized path: one quantize shared by all rows, then GEMM.
    try {
      const float qms = TimeIt(iters, [&] {
        LaunchQuantizeActivationQ8_1FromFp32(d_x, d_q8, n, k_in, nullptr);
      });
      const float ms = TimeIt(iters, [&] {
        LaunchBatchedQuantGEMMPreQuantized(type, d_w, d_q8, d_y, n, m_out, k_in,
                                           g_stream);
      });
      float mx = 0.0F;
      float rel = 0.0F;
      DiffStats(d_ref, d_y, static_cast<std::size_t>(n) * m_out, &mx, &rel);
      std::cout << "  prequant quant_ms=" << qms << " gemm_ms=" << ms
                << " tflops=" << tflops(ms) << " maxdiff=" << mx
                << " rel=" << rel << "\n";
    } catch (const std::exception& e) {
      std::cout << "  prequant THREW " << e.what() << "\n";
    }
    // (d) fp16-activation path.
    try {
      const float fms = TimeIt(iters, [&] {
        LaunchFloatToFp16(d_x, d_fp16, static_cast<std::size_t>(n) * k_in,
                          g_stream);
      });
      const float ms = TimeIt(iters, [&] {
        LaunchBatchedQuantGEMMFp16(type, d_w, d_fp16, d_y, n, m_out, k_in,
                                   g_stream);
      });
      float mx = 0.0F;
      float rel = 0.0F;
      DiffStats(d_ref, d_y, static_cast<std::size_t>(n) * m_out, &mx, &rel);
      std::cout << "  fp16 convert_ms=" << fms << " gemm_ms=" << ms
                << " tflops=" << tflops(ms) << " maxdiff=" << mx
                << " rel=" << rel << "\n";
    } catch (const std::exception& e) {
      std::cout << "  fp16 THREW " << e.what() << "\n";
    }
  }
  (void)hipFree(d_x);
  (void)hipFree(d_ref);
  (void)hipFree(d_y);
  (void)hipFree(d_w);
  (void)hipFree(d_bf16);
  (void)hipFree(d_fp16);
  (void)hipFree(d_q8);
}

void InventoryFile(const std::string& tag, const std::string& model_path) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(model_path.c_str(), &error);
  if (owner == nullptr) {
    std::cout << "FAIL proj " << tag << ": " << error << "\n";
    g_fail = 1;
    return;
  }
  auto model = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  if (model == nullptr) {
    std::cout << "FAIL proj " << tag << ": " << error << "\n";
    g_fail = 1;
    return;
  }
  const auto& weights = model->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t rel = static_cast<std::size_t>(config.relative_dims) *
                          config.num_attention_heads;
  const std::size_t heads = config.num_attention_heads;
  const std::size_t gate_rank = config.loop_gate_rank;
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  std::cout << "model " << tag << " layers=" << config.num_layers
            << " hidden=" << hidden << " attn=" << attn << " kv=" << kv
            << " rel=" << rel << " heads=" << heads
            << " gate_rank=" << gate_rank << " conv_width=" << config.conv_width
            << " vocab=" << vocab << "\n";
  if (config.num_layers < 6) {
    std::cout << "FAIL proj " << tag << ": fewer than 6 layers\n";
    g_fail = 1;
    return;
  }
  const auto& swa = weights.layers[0];
  const auto& full = weights.layers[5];
  const std::size_t conv_tap =
      static_cast<std::size_t>(config.conv_width) * config.num_key_value_heads;
  BenchShape(tag, "attn_q", swa.attn_q.type, swa.attn_q.data,
             swa.attn_q.EncodedSizeBytes(), attn, hidden);
  BenchShape(tag, "attn_k", swa.attn_k.type, swa.attn_k.data,
             swa.attn_k.EncodedSizeBytes(), kv, hidden);
  BenchShape(tag, "attn_v", swa.attn_v.type, swa.attn_v.data,
             swa.attn_v.EncodedSizeBytes(), kv, hidden);
  BenchShape(tag, "attn_rel", swa.attn_rel.type, swa.attn_rel.data,
             swa.attn_rel.EncodedSizeBytes(), rel, hidden);
  BenchShape(tag, "attn_sink_proj", swa.attn_sink_proj.type,
             swa.attn_sink_proj.data, swa.attn_sink_proj.EncodedSizeBytes(),
             heads, hidden);
  BenchShape(tag, "attn_gate", swa.attn_gate.type, swa.attn_gate.data,
             swa.attn_gate.EncodedSizeBytes(), attn, hidden);
  BenchShape(tag, "attn_output", swa.attn_output.type, swa.attn_output.data,
             swa.attn_output.EncodedSizeBytes(), hidden, attn);
  BenchShape(tag, "attn_k_conv_proj", full.attn_k_conv_proj.type,
             full.attn_k_conv_proj.data,
             full.attn_k_conv_proj.EncodedSizeBytes(), conv_tap, hidden);
  BenchShape(tag, "attn_v_conv_proj", full.attn_v_conv_proj.type,
             full.attn_v_conv_proj.data,
             full.attn_v_conv_proj.EncodedSizeBytes(), conv_tap, hidden);
  BenchShape(tag, "output", weights.output.type, weights.output.data,
             weights.output.EncodedSizeBytes(), vocab, hidden);
  BenchShape(tag, "loop_ctrl_down0", swa.loop_ctrl_down[0].type,
             swa.loop_ctrl_down[0].data,
             swa.loop_ctrl_down[0].EncodedSizeBytes(), gate_rank, 2 * hidden);
  BenchShape(tag, "loop_ctrl_gain0", swa.loop_ctrl_gain[0].type,
             swa.loop_ctrl_gain[0].data,
             swa.loop_ctrl_gain[0].EncodedSizeBytes(), hidden, gate_rank);
  BenchShape(tag, "loop_ctrl_forget0", swa.loop_ctrl_forget[0].type,
             swa.loop_ctrl_forget[0].data,
             swa.loop_ctrl_forget[0].EncodedSizeBytes(), hidden, gate_rank);
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* q8_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  const char* fp4_env =
      argc > 2 ? argv[2] : std::getenv("SUPERROC_INK_GGUF_FP4");
  try {
    // The guard itself, before any device work: an unbound tensor, a blob
    // four bytes short and a blob of the exact size.
    {
      using superroc::core::GgmlType;
      const float probe = 0.0F;
      const std::size_t exact = std::size_t{64} * 4608 * sizeof(float);
      if (BlobCoversShape(GgmlType::kF32, nullptr, exact, 64, 4608) ||
          BlobCoversShape(GgmlType::kF32, &probe, 0, 64, 4608) ||
          BlobCoversShape(GgmlType::kF32, &probe, exact - 4, 64, 4608) ||
          !BlobCoversShape(GgmlType::kF32, &probe, exact, 64, 4608)) {
        std::cerr << "FAIL inkling2_proj_bench_test: blob guard\n";
        return 1;
      }
    }
    if (q8_env == nullptr || q8_env[0] == '\0') {
      std::cout << "SKIP inkling2_proj_bench_test: SUPERROC_INK_GGUF unset\n";
      return 77;
    }
    if (hipStreamCreate(&g_stream) != hipSuccess) {
      throw std::runtime_error("hipStreamCreate failed");
    }
    InventoryFile("q8_0", q8_env);
    if (fp4_env != nullptr && fp4_env[0] != '\0') {
      InventoryFile("fp4_fast", fp4_env);
    } else {
      std::cout << "SKIP proj fp4_fast: SUPERROC_INK_GGUF_FP4 is unset\n";
    }
    (void)hipStreamDestroy(g_stream);
    g_stream = nullptr;
    std::cout << "INKLING2_Q5_PROJ " << (g_fail == 0 ? "PASS" : "FAIL") << "\n";
    return g_fail == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_proj_bench_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
