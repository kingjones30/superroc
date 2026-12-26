// Fused router against LaunchInkling2MoeRoute.
// Synthetic shapes (including n_expert == 256, and a throw at 257), then the
// router inputs of the 3 greedy prompts. The test sets
// SUPERROC_INK_ROUTER_FUSED=0 so the live route is the old kernel; the
// capture runs the fused kernel beside it. Exit 0 pass, 1 fail, 77 when
// SUPERROC_INK_GGUF is unset after the synthetic checks have passed.
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/model_config.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_router_fused_test built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;
using superroc::tokenization::TokenId;

int g_fails = 0;

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cout << "FAIL " << message << "\n";
    ++g_fails;
  }
}

struct DevMem {
  void* p = nullptr;
  explicit DevMem(std::size_t bytes) {
    HIP_CHECK(hipMalloc(&p, bytes == 0 ? 4 : bytes));
  }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  template<class T>
  T* as() {
    return static_cast<T*>(p);
  }
};

superroc::core::ModelConfig InklingConfig(std::uint32_t experts) {
  superroc::core::ModelConfig config;
  config.inkling2 = true;
  config.is_moe = true;
  config.moe_sigmoid_bias = true;
  config.attn_sinks = true;
  config.is_text_only = true;
  config.num_layers = 24;
  config.hidden_size = 2304;
  config.head_dim = 128;
  config.intermediate_size = 1152;
  config.num_attention_heads = 24;
  config.num_key_value_heads = 8;
  config.vocab_size = 201024;
  config.vocab_size_unpadded = 200058;
  config.expert_count = experts;
  config.expert_used_count = 8;
  config.expert_feed_forward_length = 1152;
  config.expert_shared_feed_forward_length = 0;
  config.expert_weights_scale = 8.0F;
  config.situ_beta = 1.0F;
  config.situ_linear_beta = 1.0F;
  config.loop_start = 6;
  config.loop_end = 18;
  config.loop_count = 3;
  config.loop_gate_rank = 64;
  config.loop_varying = false;
  config.mix_block_size = 6;
  config.swa_window = 1024;
  config.relative_dims = 16;
  config.relative_extent = 1024;
  config.relative_clip = 1.0F;
  config.qk_clip = 1.0F;
  config.log_scale_alpha = 0.0F;
  config.log_scale_floor = 1.0F;
  config.conv_width = 4;
  config.context_length = 1024;
  config.final_softcap = 30.0F;
  config.rotary_dim = 0;
  return config;
}

bool ThrewShape(std::uint32_t n_expert, std::uint32_t n_used, bool fused) {
  try {
    if (fused) {
      superroc::hip::LaunchInkling2MoeRouteFused(
          nullptr, nullptr, nullptr, nullptr, nullptr, 4, n_expert, n_used,
          8.0F, 1.0e-20F, nullptr);
    } else {
      superroc::hip::LaunchInkling2MoeRoute(nullptr, nullptr, nullptr, nullptr,
                                            nullptr, 4, n_expert, n_used, 8.0F,
                                            1.0e-20F, nullptr);
    }
  } catch (const std::runtime_error& ex) {
    const std::string text(ex.what());
    return text.find("inkling2 router:") != std::string::npos;
  }
  return false;
}

void CheckCase(const char* name, const std::vector<float>& x,
               const std::vector<float>& gate, const std::vector<float>* bias,
               std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
               float w_scale, int repeats) {
  DevMem d_x(x.size() * sizeof(float));
  DevMem d_gate(gate.size() * sizeof(float));
  DevMem d_bias(bias != nullptr ? bias->size() * sizeof(float) : 0);
  DevMem d_ids_ref(n_used * sizeof(int));
  DevMem d_ids_fused(n_used * sizeof(int));
  DevMem d_w_ref(n_used * sizeof(float));
  DevMem d_w_fused(n_used * sizeof(float));
  HIP_CHECK(hipMemcpy(d_x.as<float>(), x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate.as<float>(), gate.data(),
                      gate.size() * sizeof(float), hipMemcpyHostToDevice));
  const float* bias_ptr = nullptr;
  if (bias != nullptr) {
    HIP_CHECK(hipMemcpy(d_bias.as<float>(), bias->data(),
                        bias->size() * sizeof(float), hipMemcpyHostToDevice));
    bias_ptr = d_bias.as<float>();
  }
  int id_bad = 0;
  int bit_bad = 0;
  double max_rel = 0.0;
  double max_abs = 0.0;
  for (int rep = 0; rep < repeats; ++rep) {
    superroc::hip::LaunchInkling2MoeRoute(
        d_x.as<float>(), d_gate.as<float>(), bias_ptr, d_ids_ref.as<int>(),
        d_w_ref.as<float>(), k, n_expert, n_used, w_scale, 1.0e-20F, nullptr);
    superroc::hip::LaunchInkling2MoeRouteFused(
        d_x.as<float>(), d_gate.as<float>(), bias_ptr, d_ids_fused.as<int>(),
        d_w_fused.as<float>(), k, n_expert, n_used, w_scale, 1.0e-20F, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int> ids_ref(n_used), ids_fused(n_used);
    std::vector<float> w_ref(n_used), w_fused(n_used);
    HIP_CHECK(hipMemcpy(ids_ref.data(), d_ids_ref.as<int>(),
                        n_used * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(ids_fused.data(), d_ids_fused.as<int>(),
                        n_used * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(w_ref.data(), d_w_ref.as<float>(),
                        n_used * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(w_fused.data(), d_w_fused.as<float>(),
                        n_used * sizeof(float), hipMemcpyDeviceToHost));
    for (std::uint32_t u = 0; u < n_used; ++u) {
      if (ids_ref[u] != ids_fused[u]) {
        ++id_bad;
      }
      const double abs = std::fabs(static_cast<double>(w_fused[u]) - w_ref[u]);
      const double rel =
          abs / std::max(std::fabs(static_cast<double>(w_ref[u])), 1.0e-12);
      max_abs = std::max(max_abs, abs);
      max_rel = std::max(max_rel, OrInf(rel));
      if (w_ref[u] != w_fused[u]) {
        ++bit_bad;
      }
    }
  }
  const bool ok = id_bad == 0 && max_rel <= 1.0e-5;
  std::cout << (ok ? "PASS " : "FAIL ") << "synthetic " << name
            << " repeats=" << repeats << " id_mismatch=" << id_bad
            << " bit_mismatch=" << bit_bad << " max_abs=" << max_abs
            << " max_rel=" << max_rel << "\n";
  if (!ok) {
    ++g_fails;
  }
}

void Fill(std::mt19937& rng, std::vector<float>* values, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& value : *values) {
    value = dist(rng);
  }
}

void RunSynthetic() {
  const bool valid128 = InklingConfig(128).IsValidQwen();
  const bool valid256 = InklingConfig(256).IsValidQwen();
  const bool valid257 = InklingConfig(257).IsValidQwen();
  std::cout << "INKFUSE_U2A config experts=128 valid=" << (valid128 ? 1 : 0)
            << " experts=256 valid=" << (valid256 ? 1 : 0)
            << " experts=257 valid=" << (valid257 ? 1 : 0) << "\n";
  Expect(valid128 && valid256 && !valid257,
         "IsValidQwen expert_count cap (128 and 256 pass, 257 fails)");

  const bool threw_fused = ThrewShape(257, 8, true);
  const bool threw_ref = ThrewShape(257, 8, false);
  const bool threw_used = ThrewShape(4, 5, true);
  std::cout << "INKFUSE_U2A shape fused_257=" << (threw_fused ? 1 : 0)
            << " ref_257=" << (threw_ref ? 1 : 0)
            << " used_gt_expert=" << (threw_used ? 1 : 0) << "\n";
  Expect(threw_fused && threw_ref && threw_used,
         "launch throws above 256 experts and when n_used > n_expert");

  std::mt19937 rng(1);
  {
    constexpr std::uint32_t k = 2304;
    constexpr std::uint32_t n_expert = 128;
    constexpr std::uint32_t n_used = 8;
    std::vector<float> x(k), gate(static_cast<std::size_t>(n_expert) * k),
        bias(n_expert);
    Fill(rng, &x, -0.5F, 0.5F);
    Fill(rng, &gate, -0.05F, 0.05F);
    Fill(rng, &bias, -0.2F, 0.2F);
    CheckCase("k2304_e128", x, gate, &bias, k, n_expert, n_used, 8.0F, 20);
  }
  {
    constexpr std::uint32_t k = 32;
    constexpr std::uint32_t n_expert = 256;
    constexpr std::uint32_t n_used = 4;
    std::vector<float> x(k), gate(static_cast<std::size_t>(n_expert) * k),
        bias(n_expert);
    Fill(rng, &x, -1.0F, 1.0F);
    Fill(rng, &gate, -0.1F, 0.1F);
    Fill(rng, &bias, -0.5F, 0.5F);
    CheckCase("k32_e256", x, gate, &bias, k, n_expert, n_used, 8.0F, 3);
  }
  {
    constexpr std::uint32_t k = 100;
    constexpr std::uint32_t n_expert = 5;
    constexpr std::uint32_t n_used = 2;
    std::vector<float> x(k), gate(static_cast<std::size_t>(n_expert) * k);
    Fill(rng, &x, -1.0F, 1.0F);
    Fill(rng, &gate, -0.2F, 0.2F);
    CheckCase("k100_e5_nobias", x, gate, nullptr, k, n_expert, n_used, 8.0F, 2);
  }
  {
    // Identical rows on experts 2 and 5. Equal bias keeps the lower id.
    constexpr std::uint32_t k = 8;
    constexpr std::uint32_t n_expert = 6;
    constexpr std::uint32_t n_used = 2;
    std::vector<float> x(k, 0.0F), gate(n_expert * k, 0.0F),
        bias(n_expert, 0.0F);
    x[0] = 1.0F;
    gate[2 * k] = 1.0F;
    gate[5 * k] = 1.0F;
    CheckCase("tie_lower_id", x, gate, &bias, k, n_expert, n_used, 8.0F, 1);
    bias[5] = 1.0F;
    CheckCase("tie_bias_breaks", x, gate, &bias, k, n_expert, n_used, 8.0F, 1);
  }
}

std::vector<TokenId> Tokenize(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    const std::string& prompt) {
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(prompt, options);
}

double Median(const double* values, int n) {
  std::vector<double> sorted(values, values + n);
  std::sort(sorted.begin(), sorted.end());
  return sorted[n / 2];
}

int main() {
  unsetenv("SUPERROC_INK_DUMP");
  unsetenv("SUPERROC_INK_DUMP_ALL");
  unsetenv("SUPERROC_INK_PROFILE");
  setenv("SUPERROC_INK_ROUTER_FUSED", "0", 1);
  try {
    RunSynthetic();
    if (g_fails != 0) {
      std::cout << "INKFUSE_U2A FAIL synthetic\n";
      return 1;
    }
    if (const char* k1 = std::getenv("SUPERROC_INK_ROUTER_K1");
        k1 != nullptr && std::strcmp(k1, "1") == 0) {
      superroc::hip::InkRouterKernelBenchResult kb;
      const bool ok = superroc::hip::Inkling2RouterKernelBench(nullptr, &kb);
      Expect(ok && kb.launches == 200 && kb.gemv_us > 0.0 && kb.topk_us > 0.0,
             "kernel bench median");
      std::printf(
          "INKPROJ_K1 gemv_us=%.4f topk_us=%.4f gemv_gbps=%.4f bytes=1179648 "
          "launches=%d gemv_pair=%.4f,%.4f topk_pair=%.4f,%.4f "
          "gemv_minmax=%.4f,%.4f topk_minmax=%.4f,%.4f\n",
          kb.gemv_us, kb.topk_us, kb.gemv_gbps, kb.launches, kb.gemv_us_lo,
          kb.gemv_us_hi, kb.topk_us_lo, kb.topk_us_hi, kb.gemv_us_min,
          kb.gemv_us_max, kb.topk_us_min, kb.topk_us_max);
      std::fflush(stdout);
      if (g_fails != 0) {
        std::cout << "INKPROJ_K1 FAIL\n";
        return 1;
      }
      std::cout << "INKPROJ_K1 PASS\n";
      return 0;
    }
    superroc::hip::InkRouterTopKBitsResult bits;
    const bool bits_ok =
        superroc::hip::Inkling2RouterTopKSameBits(nullptr, &bits);
    Expect(bits_ok && bits.rows == 10000 && bits.id_mismatch == 0 &&
               bits.bit_mismatch == 0,
           "one-wave topk ids and weight bits on 10000 rows");
    if (g_fails != 0) {
      std::cout << "INKPROJ_K4 FAIL\n";
      return 1;
    }
    std::cout << "INKPROJ_K4 PASS\n";
    const char* model = std::getenv("SUPERROC_INK_GGUF");
    if (model == nullptr || model[0] == '\0' || !fs::exists(model)) {
      std::cout
          << "SKIP inkling2_router_fused_test: SUPERROC_INK_GGUF is unset\n";
      return 77;
    }
    int gen = 48;
    if (const char* gen_env = std::getenv("SUPERROC_INK_ROUTER_GEN");
        gen_env != nullptr && gen_env[0] != '\0') {
      gen = std::atoi(gen_env);
    }
    if (gen < 0) {
      gen = 0;
    }
    constexpr const char* kIds[] = {"g1", "g2", "g3"};
    constexpr const char* kPrompts[] = {
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.9<|end_message|><|message_user|><|content_text|>Write a Python "
        "function that returns the n-th Fibonacci number iteratively, with a "
        "docstring.<|end_message|>",
        "<|message_system|><|content_text|>You are a helpful coding "
        "assistant.<|end_message|><|message_system|><|content_text|>Thinking "
        "effort level: 0.9<|end_message|><|message_user|><|content_text|>"
        "Explain how a hash map handles collisions in three "
        "sentences.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.9<|end_message|><|message_user|><|content_text|>A train leaves at "
        "9:15 and travels 210 km at 84 km/h. When does it arrive? Show the "
        "steps briefly.<|end_message|>",
    };
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model, &error);
    Expect(owner != nullptr, error.empty() ? "open gguf" : error);
    if (owner == nullptr) {
      return 1;
    }
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error.empty() ? "load model" : error);
    if (shared == nullptr) {
      return 1;
    }
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    constexpr int kContext = 2048;
    auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                           kContext, policy);
    Expect(executor != nullptr, error.empty() ? "executor" : error);
    if (executor == nullptr) {
      return 1;
    }
    const auto& config = executor->GetConfig();
    Expect(config.inkling2, "model is not inkling2");
    std::cout << "INKFUSE_U2A model experts=" << config.expert_count
              << " used=" << config.expert_used_count
              << " hidden=" << config.hidden_size
              << " w_scale=" << config.expert_weights_scale << " gen=" << gen
              << "\n";
    superroc::hip::Inkling2RouterCaptureBegin(131072);
    const auto& tokenizer = executor->GetTokenizer();
    for (int p = 0; p < 3; ++p) {
      superroc::hip::Inkling2RouterCaptureSetTag(p);
      const auto tokens = Tokenize(tokenizer, kPrompts[p]);
      if (static_cast<int>(tokens.size()) + gen >= kContext) {
        throw std::runtime_error("prompt plus generation exceeds context");
      }
      executor->Reset();
      TokenId next = executor->ForwardPromptBatch(tokens, 0, true);
      for (int step = 1; step < gen; ++step) {
        next = executor->ForwardToken(
            next, static_cast<std::uint32_t>(tokens.size() + step - 1), true);
      }
      std::cout << "INKFUSE_U2A ran " << kIds[p]
                << " prompt_tokens=" << tokens.size() << " gen=" << gen << "\n";
      (void)next;
    }
    superroc::hip::Inkling2RouterCaptureEnd(nullptr);
    const auto view = superroc::hip::Inkling2RouterCaptureView();
    std::cout << "INKFUSE_U2A capture calls=" << view.count
              << " overflow=" << view.overflow
              << " shape_mismatch=" << view.shape_mismatch
              << " bench_n=" << view.bench_n << " k=" << view.k
              << " n_expert=" << view.n_expert << " n_used=" << view.n_used
              << " w_scale=" << view.w_scale << " norm_eps=" << view.norm_eps
              << "\n";
    Expect(view.overflow == 0, "capture overflowed");
    Expect(view.shape_mismatch == 0, "capture shape mismatch");
    Expect(view.count > 0, "capture recorded no calls");
    int id_bad = 0;
    int bit_bad = 0;
    int per_id[3] = {};
    int per_calls[3] = {};
    double per_rel[3] = {};
    double max_rel = 0.0;
    double max_abs = 0.0;
    int shown = 0;
    for (int i = 0; i < view.count; ++i) {
      const auto& call = view.calls[i];
      const int tag = call.tag >= 0 && call.tag < 3 ? call.tag : 0;
      per_calls[tag] += 1;
      for (std::uint32_t u = 0; u < view.n_used; ++u) {
        if (call.ids_ref[u] != call.ids_fused[u]) {
          ++id_bad;
          ++per_id[tag];
          if (shown < 8) {
            std::cout << "  id mismatch tag=" << call.tag
                      << " slot=" << call.slot << " u=" << u
                      << " ref=" << call.ids_ref[u]
                      << " fused=" << call.ids_fused[u] << "\n";
            ++shown;
          }
        }
        const double abs =
            std::fabs(static_cast<double>(call.w_fused[u]) - call.w_ref[u]);
        const double rel =
            abs /
            std::max(std::fabs(static_cast<double>(call.w_ref[u])), 1.0e-12);
        max_abs = std::max(max_abs, abs);
        max_rel = std::max(max_rel, OrInf(rel));
        per_rel[tag] = std::max(per_rel[tag], OrInf(rel));
        if (call.w_ref[u] != call.w_fused[u]) {
          ++bit_bad;
        }
      }
    }
    for (int p = 0; p < 3; ++p) {
      std::cout << "INKFUSE_U2A prompt " << kIds[p] << " calls=" << per_calls[p]
                << " id_mismatch=" << per_id[p] << " max_rel=" << per_rel[p]
                << "\n";
    }
    std::cout << "INKFUSE_U2A gate calls=" << view.count
              << " id_mismatch=" << id_bad << " bit_mismatch=" << bit_bad
              << " max_abs=" << max_abs << " max_rel=" << max_rel << "\n";
    Expect(id_bad == 0, "expert ids differ on greedy-prompt router inputs");
    Expect(max_rel <= 1.0e-5, "weight rel exceeds 1e-5");

    superroc::hip::InkRouterBenchResult bench;
    const bool benched =
        superroc::hip::Inkling2RouterBench(48, 5, &bench, nullptr);
    Expect(benched, "bench did not run");
    if (benched) {
      for (int t = 0; t < bench.trials; ++t) {
        std::cout << "INKFUSE_U2A BENCH trial=" << t
                  << " fused_ms=" << bench.fused_ms[t]
                  << " ref_ms=" << bench.ref_ms[t] << "\n";
      }
      const double fused_med = Median(bench.fused_ms, bench.trials);
      const double ref_med = Median(bench.ref_ms, bench.trials);
      std::cout << "INKFUSE_U2A BENCH n=" << bench.n
                << " median_fused_ms=" << fused_med
                << " median_ref_ms=" << ref_med << " goal_ms=1.5\n";
      Expect(fused_med <= 1.5, "48 fused calls median above 1.5 ms");
    }
    superroc::hip::Inkling2RouterCaptureShutdown();
  } catch (const std::exception& ex) {
    std::cout << "FAIL inkling2_router_fused_test: " << ex.what() << "\n";
    superroc::hip::Inkling2RouterCaptureShutdown();
    return 1;
  }
  if (g_fails != 0) {
    std::cout << "INKFUSE_U2A FAIL\n";
    return 1;
  }
  std::cout << "INKFUSE_U2A PASS\n";
  return 0;
}

#endif
