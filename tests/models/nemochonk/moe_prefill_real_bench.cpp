// Real-routing bench (SPEC step 8a): the synthetic bench's random router
// weights (scale 0.05) with a random bias of scale 0.5 let the bias dominate
// the sigmoid scores, so most tokens pick the same few experts, which then
// sit in the last-level cache. This bench uses the REAL router weights
// (ffn_gate_inp) and bias (exp_probs_b) and the REAL expert weights of
// layers 3, 20 and 36 read from the model file, with unit-RMS activation
// rows (the scale the router and the latent stream see after the norms).
// For T = 512 / 2048 / 4096 it prints, per layer, the number of distinct
// experts hit and the max tokens per expert, then times the whole layer and
// every stage with the three layers' weights rotating between timed runs
// (no cache reuse). T = 4096 is one chunk. At T = 2048 it also checks the
// prompt router's selected ids and weights against the decode router's
// f16 math on the same f16 gate copy (SPEC step 9) and lists any token
// where they differ with its two scores. Run from a GPU ticket with the
// model path as argv[1] (or $NEMOCHONK_MODEL).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "src/models/nemochonk/kernels/rocm/moe_prefill.hpp"
#include "tests/models/nemochonk/moe_prefill_decode_ref.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace nc = superroc::models::nemochonk::rocm;
namespace ref = superroc::models::nemochonk::rocm::moe_prefill_test;
namespace {

constexpr float kRmsEps = 1e-5f;
constexpr std::uint32_t kMaxTokens = 4096;
constexpr std::uint32_t kLayerIds[3] = {3, 20, 36};

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

/// Random rows normalised to unit RMS.
std::vector<float> MakeUnitRmsRows(std::size_t count, std::uint32_t seed,
                                   std::uint32_t row) {
  std::vector<float> values(count);
  std::uint32_t state = seed;
  for (float& value : values) {
    value = static_cast<float>(static_cast<int>(NextRandom(&state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  for (std::size_t at = 0; at + row <= count; at += row) {
    float* begin = values.data() + at;
    double ss = 0.0;
    for (std::uint32_t i = 0; i < row; ++i) {
      ss += static_cast<double>(begin[i]) * static_cast<double>(begin[i]);
    }
    if (ss > 0.0) {
      const float scale =
          static_cast<float>(std::sqrt(static_cast<double>(row) / ss));
      for (std::uint32_t i = 0; i < row; ++i) {
        begin[i] *= scale;
      }
    }
  }
  return values;
}

template<typename Fn>
double TimeUs(Fn&& launch, int iterations) {
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  CheckHip(hipEventCreate(&start), "event create");
  CheckHip(hipEventCreate(&stop), "event create");
  CheckHip(hipEventRecord(start), "event record");
  for (int i = 0; i < iterations; ++i) {
    launch();
  }
  CheckHip(hipEventRecord(stop), "event record");
  CheckHip(hipEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  CheckHip(hipEventElapsedTime(&ms, start, stop), "event elapsed");
  CheckHip(hipEventDestroy(start), "event destroy");
  CheckHip(hipEventDestroy(stop), "event destroy");
  return static_cast<double>(ms) * 1000.0 / iterations;
}

/// The four tensors one routed layer needs, validated against the shapes
/// the loader binds (innermost dimension first).
struct LayerTensors {
  const float* gate;         ///< [512][3072] F32 (dims 3072, 512)
  const float* bias;         ///< [512] F32
  const std::uint8_t* up;    ///< [512] experts, MXFP4 768 -> 4096
  const std::uint8_t* down;  ///< [512] experts, MXFP4 4096 -> 768
};

bool FindLayer(const superroc::core::GgufReader& reader, std::uint32_t layer,
               LayerTensors* out) {
  using superroc::core::GgmlType;
  char name[64];
  const auto info_of = [&](const char* suffix) {
    std::snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix);
    return reader.FindTensor(name);
  };
  const auto* gate = info_of("ffn_gate_inp.weight");
  const auto* bias = info_of("exp_probs_b.bias");
  const auto* up = info_of("ffn_up_exps.weight");
  const auto* down = info_of("ffn_down_exps.weight");
  if (gate == nullptr || bias == nullptr || up == nullptr || down == nullptr) {
    std::printf("moe_prefill real bench: layer %u tensors missing\n", layer);
    return false;
  }
  const bool ok =
      gate->type == GgmlType::kF32 &&
      gate->dimensions ==
          std::vector<std::uint64_t>{nc::kMoeRouterIn, nc::kMoeExperts} &&
      gate->size_bytes == nc::kMoeExperts * nc::kMoeRouterIn * sizeof(float) &&
      bias->type == GgmlType::kF32 &&
      bias->dimensions == std::vector<std::uint64_t>{nc::kMoeExperts} &&
      bias->size_bytes == nc::kMoeExperts * sizeof(float) &&
      up->type == GgmlType::kMXFP4 &&
      up->dimensions == std::vector<std::uint64_t>{nc::kMoeLatent,
                                                   nc::kMoeExpertHidden,
                                                   nc::kMoeExperts} &&
      up->size_bytes == nc::kMoeExperts * nc::kMoeUpExpertBytes &&
      down->type == GgmlType::kMXFP4 &&
      down->dimensions == std::vector<std::uint64_t>{nc::kMoeExpertHidden,
                                                     nc::kMoeLatent,
                                                     nc::kMoeExperts} &&
      down->size_bytes == nc::kMoeExperts * nc::kMoeDownExpertBytes;
  if (!ok) {
    std::printf(
        "moe_prefill real bench: layer %u unexpected tensor"
        " type/shape\n",
        layer);
    return false;
  }
  out->gate = static_cast<const float*>(gate->data);
  out->bias = static_cast<const float*>(bias->data);
  out->up = static_cast<const std::uint8_t*>(up->data);
  out->down = static_cast<const std::uint8_t*>(down->data);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* model_path = argc > 1 ? argv[1] : std::getenv("NEMOCHONK_MODEL");
  if (model_path == nullptr || model_path[0] == '\0') {
    std::printf("moe_prefill real bench: no model path\n");
    return 2;
  }
  std::string open_error;
  const auto reader =
      superroc::core::GgufReader::OpenFile(model_path, &open_error);
  if (!reader) {
    std::printf("moe_prefill real bench: open failed: %s\n",
                open_error.c_str());
    return 2;
  }

  LayerTensors layers[3];
  for (int l = 0; l < 3; ++l) {
    if (!FindLayer(*reader, kLayerIds[l], &layers[l])) {
      return 2;
    }
  }

  const std::size_t gate_bytes =
      nc::kMoeExperts * nc::kMoeRouterIn * sizeof(float);
  const std::size_t bias_bytes = nc::kMoeExperts * sizeof(float);
  const std::size_t up_bytes = nc::kMoeExperts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = nc::kMoeExperts * nc::kMoeDownExpertBytes;

  float* dgate[3] = {nullptr, nullptr, nullptr};
  std::uint16_t* dgate_f16[3] = {nullptr, nullptr, nullptr};
  float* dbias[3] = {nullptr, nullptr, nullptr};
  std::uint8_t* dup[3] = {nullptr, nullptr, nullptr};
  std::uint8_t* ddown[3] = {nullptr, nullptr, nullptr};
  for (int l = 0; l < 3; ++l) {
    CheckHip(hipMalloc(&dgate[l], gate_bytes), "malloc gate");
    CheckHip(hipMalloc(&dgate_f16[l], gate_bytes / 2), "malloc gate f16");
    CheckHip(hipMalloc(&dbias[l], bias_bytes), "malloc bias");
    CheckHip(hipMalloc(&dup[l], up_bytes), "malloc up");
    CheckHip(hipMalloc(&ddown[l], down_bytes), "malloc down");
    CheckHip(
        hipMemcpy(dgate[l], layers[l].gate, gate_bytes, hipMemcpyHostToDevice),
        "copy gate");
    CheckHip(
        hipMemcpy(dbias[l], layers[l].bias, bias_bytes, hipMemcpyHostToDevice),
        "copy bias");
    CheckHip(hipMemcpy(dup[l], layers[l].up, up_bytes, hipMemcpyHostToDevice),
             "copy up");
    CheckHip(
        hipMemcpy(ddown[l], layers[l].down, down_bytes, hipMemcpyHostToDevice),
        "copy down");
    // The engine rounds the gate to f16 once at load; the same copy feeds
    // the prompt router and the decode router.
    if (!nc::MoePrefillGateToF16(dgate[l], dgate_f16[l], nullptr)) {
      std::printf("moe_prefill real bench: gate f16 round failed\n");
      return 2;
    }
  }
  CheckHip(hipDeviceSynchronize(), "sync gate f16");

  const std::vector<float> sc =
      MakeUnitRmsRows(static_cast<std::size_t>(kMaxTokens) * nc::kMoeRouterIn,
                      0x51ed270bu, nc::kMoeRouterIn);
  const std::vector<float> z =
      MakeUnitRmsRows(static_cast<std::size_t>(kMaxTokens) * nc::kMoeLatent,
                      0x2545f491u, nc::kMoeLatent);
  const std::vector<float> norm(nc::kMoeLatent, 1.0f);

  float* dsc = nullptr;
  float* dz = nullptr;
  float* dnorm = nullptr;
  float* dout = nullptr;
  void* dwork = nullptr;
  CheckHip(hipMalloc(&dsc, sc.size() * sizeof(float)), "malloc sc");
  CheckHip(hipMalloc(&dz, z.size() * sizeof(float)), "malloc z");
  CheckHip(hipMalloc(&dnorm, norm.size() * sizeof(float)), "malloc norm");
  CheckHip(hipMalloc(&dout, static_cast<std::size_t>(kMaxTokens) *
                                nc::kMoeLatent * sizeof(float)),
           "malloc out");
  const std::size_t work_bytes = nc::MoePrefillWorkBytes(kMaxTokens);
  CheckHip(hipMalloc(&dwork, work_bytes), "malloc work");
  CheckHip(hipMemcpy(dsc, sc.data(), sc.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy sc");
  CheckHip(
      hipMemcpy(dz, z.data(), z.size() * sizeof(float), hipMemcpyHostToDevice),
      "copy z");
  CheckHip(hipMemcpy(dnorm, norm.data(), norm.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy norm");

  // SPEC step 9 buffers: the decode router's f16 math as the reference.
  float* dref_prob = nullptr;
  float* dref_score = nullptr;
  std::int32_t* dref_ids = nullptr;
  float* dref_weights = nullptr;
  CheckHip(hipMalloc(&dref_prob, static_cast<std::size_t>(kMaxTokens) *
                                     nc::kMoeExperts * sizeof(float)),
           "malloc ref prob");
  CheckHip(hipMalloc(&dref_score, static_cast<std::size_t>(kMaxTokens) *
                                      nc::kMoeExperts * sizeof(float)),
           "malloc ref score");
  CheckHip(hipMalloc(&dref_ids, static_cast<std::size_t>(kMaxTokens) *
                                    nc::kMoeTopK * sizeof(std::int32_t)),
           "malloc ref ids");
  CheckHip(hipMalloc(&dref_weights, static_cast<std::size_t>(kMaxTokens) *
                                        nc::kMoeTopK * sizeof(float)),
           "malloc ref weights");

  std::size_t unequal = 0;
  for (const std::uint32_t tokens : {512U, 1024U, 1536U, 2048U, 3072U, 4096U}) {
    const nc::MoePrefillWork w = nc::MoePrefillMakeWork(dwork, tokens);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) *
                                  nc::kMoeTopK);
    std::vector<float> weights(static_cast<std::size_t>(tokens) * nc::kMoeTopK);
    std::vector<std::int32_t> counts(nc::kMoeExperts, 0);
    for (int l = 0; l < 3; ++l) {
      if (!nc::MoePrefillResetFallbacks(nullptr)) {
        std::printf("moe_prefill real bench: fallback reset failed\n");
        return 2;
      }
      const bool ran =
          nc::MoePrefillRouter(dsc, dgate_f16[l], dbias[l], w.logits, w.ids,
                               w.weights, tokens, nullptr);
      CheckHip(hipDeviceSynchronize(), "sync router");
      const std::uint32_t fallbacks = nc::MoePrefillReadFallbacks();
      if (!ran) {
        std::printf("moe_prefill real bench: router launch failed\n");
        return 2;
      }
      CheckHip(hipMemcpy(ids.data(), w.ids, ids.size() * sizeof(std::int32_t),
                         hipMemcpyDeviceToHost),
               "read ids");
      std::fill(counts.begin(), counts.end(), 0);
      for (const std::int32_t e : ids) {
        if (e >= 0 && e < static_cast<std::int32_t>(nc::kMoeExperts)) {
          ++counts[static_cast<std::size_t>(e)];
        }
      }
      const std::size_t distinct = std::count_if(
          counts.begin(), counts.end(), [](std::int32_t c) { return c > 0; });
      const std::int32_t max_tokens =
          *std::max_element(counts.begin(), counts.end());
      std::printf(
          "moe_prefill real routing T=%u layer %u: distinct %zu, max"
          " tokens/expert %d, fallback tokens %u\n",
          tokens, kLayerIds[l], distinct, max_tokens, fallbacks);

      if (tokens != 2048U) {
        continue;
      }
      // SPEC step 9: ids and weights vs the decode router's f16 math.
      const bool ref_ran = ref::MoeDecodeF16Router(
          dsc, dgate_f16[l], dbias[l], dref_prob, dref_score, dref_ids,
          dref_weights, tokens, nullptr);
      CheckHip(hipDeviceSynchronize(), "sync reference router");
      if (!ref_ran) {
        std::printf("moe_prefill real bench: reference router failed\n");
        return 2;
      }
      std::vector<std::int32_t> ref_ids(ids.size());
      std::vector<float> ref_weights(weights.size());
      std::vector<float> ref_score(static_cast<std::size_t>(tokens) *
                                   nc::kMoeExperts);
      CheckHip(hipMemcpy(ref_ids.data(), dref_ids,
                         ref_ids.size() * sizeof(std::int32_t),
                         hipMemcpyDeviceToHost),
               "read reference ids");
      CheckHip(
          hipMemcpy(ref_weights.data(), dref_weights,
                    ref_weights.size() * sizeof(float), hipMemcpyDeviceToHost),
          "read reference weights");
      CheckHip(
          hipMemcpy(ref_score.data(), dref_score,
                    ref_score.size() * sizeof(float), hipMemcpyDeviceToHost),
          "read reference scores");
      CheckHip(hipMemcpy(weights.data(), w.weights,
                         weights.size() * sizeof(float), hipMemcpyDeviceToHost),
               "read weights");
      std::uint32_t identical = 0;
      std::uint32_t differing = 0;
      double weight_rel = 0.0;
      for (std::uint32_t t = 0; t < tokens; ++t) {
        bool same = true;
        for (std::uint32_t k = 0; k < nc::kMoeTopK; ++k) {
          const std::size_t at = static_cast<std::size_t>(t) * nc::kMoeTopK + k;
          if (ids[at] != ref_ids[at]) {
            same = false;
            ++differing;
            if (differing <= 50) {
              const std::int32_t p = ids[at];
              const std::int32_t r = ref_ids[at];
              const float p_score =
                  ref_score[static_cast<std::size_t>(t) * nc::kMoeExperts +
                            static_cast<std::size_t>(p)];
              const float r_score =
                  ref_score[static_cast<std::size_t>(t) * nc::kMoeExperts +
                            static_cast<std::size_t>(r)];
              std::printf(
                  "moe_prefill router diff T=%u layer %u token %u slot %u:"
                  " prefill %d score %.6f vs decode %d score %.6f\n",
                  tokens, kLayerIds[l], t, k, p, p_score, r, r_score);
            }
          }
          const double a = static_cast<double>(weights[at]);
          const double b = static_cast<double>(ref_weights[at]);
          weight_rel = std::max(weight_rel, OrInf(std::fabs(a - b)));
        }
        if (same) {
          ++identical;
        }
      }
      std::printf(
          "moe_prefill router vs decode-f16 T=%u layer %u: ids identical"
          " %u/%u; weights max abs diff %.3e\n",
          tokens, kLayerIds[l], identical, tokens, weight_rel);
    }

    int spin = 0;
    const double layer_us = TimeUs(
        [&] {
          const int l = spin++ % 3;
          (void)nc::MoePrefill(dsc, dgate_f16[l], dbias[l], dz, dup[l],
                               ddown[l], dnorm, dout, tokens, kRmsEps, dwork,
                               work_bytes, nullptr);
        },
        20);
    CheckHip(hipDeviceSynchronize(), "sync layer");

    const double router_us = TimeUs(
        [&] {
          const int l = spin++ % 3;
          (void)nc::MoePrefillRouter(dsc, dgate_f16[l], dbias[l], w.logits,
                                     w.ids, w.weights, tokens, nullptr);
        },
        10);
    const double gemm_us = TimeUs(
        [&] {
          const int l = spin++ % 3;
          (void)nc::MoePrefillRouterGemm(dsc, dgate_f16[l], w.logits, tokens,
                                         nullptr);
        },
        10);
    const double sort_us = TimeUs(
        [&] { (void)nc::MoePrefillSort(w.ids, tokens, w, nullptr); }, 10);
    const double quant_us =
        TimeUs([&] { (void)nc::MoePrefillQuant(dz, w, tokens, nullptr); }, 10);
    double up_us = 0.0, down_us = 0.0;
    const auto time_up = [&](bool rows) {
      return TimeUs(
          [&] {
            const int l = spin++ % 3;
            (void)nc::MoePrefillExpertsUp(dup[l], w, tokens, nullptr, false,
                                          rows);
          },
          10);
    };
    const auto time_down = [&](bool rows) {
      return TimeUs(
          [&] {
            const int l = spin++ % 3;
            (void)nc::MoePrefillExpertsDown(ddown[l], w, tokens, nullptr, false,
                                            rows);
          },
          10);
    };
    // Both forms of the two products: times in the order old new new old, and
    // the bytes of one layer (dead pairs are never written, so both start from
    // the same filling).
    double times[2][2] = {};
    for (const int form : {0, 1, 1, 0}) {
      times[form][0] += time_up(form != 0) / 2;
      times[form][1] += time_down(form != 0) / 2;
    }
    up_us = times[0][0];
    down_us = times[0][1];
    std::printf(
        "moe_prefill weights in registers T=%u: up %.1f -> %.1f us, down %.1f"
        " -> %.1f us\n",
        tokens, times[0][0], times[1][0], times[0][1], times[1][1]);
    {
      const std::size_t qh_bytes = static_cast<std::size_t>(
          reinterpret_cast<const std::uint8_t*>(w.down_out) - w.qh);
      const std::size_t down_bytes = static_cast<std::size_t>(tokens) *
                                     nc::kMoeTopK *
                                     (nc::kMoeLatent + nc::kMoeLatent / 32 * 2);
      std::vector<std::uint8_t> got[2][2];
      for (int form = 0; form < 2; ++form) {
        CheckHip(hipMemset(w.qh, 0x5A, qh_bytes), "fill up outputs");
        CheckHip(hipMemset(w.down_out, 0x5A, down_bytes), "fill down outputs");
        (void)nc::MoePrefillExpertsUp(dup[0], w, tokens, nullptr, false,
                                      form != 0);
        (void)nc::MoePrefillExpertsDown(ddown[0], w, tokens, nullptr, false,
                                        form != 0);
        got[form][0].resize(qh_bytes);
        got[form][1].resize(down_bytes);
        CheckHip(hipMemcpy(got[form][0].data(), w.qh, qh_bytes,
                           hipMemcpyDeviceToHost),
                 "read up outputs");
        CheckHip(hipMemcpy(got[form][1].data(), w.down_out, down_bytes,
                           hipMemcpyDeviceToHost),
                 "read down outputs");
      }
      for (int part = 0; part < 2; ++part) {
        std::size_t differ = 0, written = 0;
        for (std::size_t i = 0; i < got[0][part].size(); ++i) {
          differ += got[0][part][i] != got[1][part][i];
          written += got[0][part][i] != 0x5A;
        }
        std::printf(
            "moe_prefill weights in registers T=%u %s: %zu of %zu bytes"
            " written, %zu differ\n",
            tokens, part == 0 ? "up" : "down", written, got[0][part].size(),
            differ);
        unequal += differ;
      }
    }
    const double combine_us = TimeUs(
        [&] {
          (void)nc::MoePrefillCombine(w, dnorm, dout, tokens, kRmsEps, nullptr);
        },
        10);
    std::printf("moe_prefill real layer T=%u (3 layers rotating): %.1f us\n",
                tokens, layer_us);
    std::printf(
        "moe_prefill real router split T=%u: gemm %.1f us, topk %.1f us\n",
        tokens, gemm_us, router_us - gemm_us);
    std::printf(
        "moe_prefill real stages T=%u: router %.1f us, sort %.1f us, quant"
        " %.1f us, up %.1f us, down %.1f us, combine %.1f us, sum %.1f us\n",
        tokens, router_us, sort_us, quant_us, up_us, down_us, combine_us,
        router_us + sort_us + quant_us + up_us + down_us + combine_us);
  }

  for (int l = 0; l < 3; ++l) {
    (void)hipFree(dgate[l]);
    (void)hipFree(dgate_f16[l]);
    (void)hipFree(dbias[l]);
    (void)hipFree(dup[l]);
    (void)hipFree(ddown[l]);
  }
  (void)hipFree(dref_prob);
  (void)hipFree(dref_score);
  (void)hipFree(dref_ids);
  (void)hipFree(dref_weights);
  (void)hipFree(dsc);
  (void)hipFree(dz);
  (void)hipFree(dnorm);
  (void)hipFree(dout);
  (void)hipFree(dwork);
  // The two forms must write the same bytes.
  return unequal == 0 ? 0 : 1;
}
