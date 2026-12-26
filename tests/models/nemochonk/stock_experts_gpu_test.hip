// Stock routed-expert helper: random weights in the stock formats run
// through the device helper and checked against a host reference that
// decodes through ggml_dequant.hpp. Relative error must stay under 2e-3.
// Then both settings of SUPERROC_STOCK_EXPERTS_FORMS on the layer shapes of
// stock files, bit for bit; `bench` times one layer step under each.
// GPU label: compiled but not run here.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/stock_experts.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

constexpr std::uint32_t kIn = 256;
constexpr std::uint32_t kFf = 512;
constexpr std::uint32_t kExperts = 8;
constexpr std::uint32_t kSlots = 4;
constexpr std::uint32_t kRowsList[] = {1, 5, 64, 700, 1500};
constexpr std::uint32_t kMaxRows = 1500;
constexpr float kSituBeta = 2.0F;
constexpr float kSituLinearBeta = 1.0F;

std::uint64_t g_state = 0x12345678u;

std::uint32_t Next() {
  g_state = g_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<std::uint32_t>(g_state >> 33);
}

void FillRandom(std::vector<std::uint8_t>* bytes) {
  for (auto& b : *bytes) {
    b = static_cast<std::uint8_t>(Next());
  }
}

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}

std::uint16_t HalfBits(float v) {
  const __half h = __float2half(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// Random bytes are valid codes for every format here, but the scale fields
// must hold what a real file holds: small finite scales. Random scale bits
// give weights up to 2^127 (or NaN), which overflow the F16 rows on the
// device and the F32 reference alike, so nothing would be compared. factor
// multiplies the Q-family scales; the MXFP4/NVFP4 scales are powers of two
// and only admit factor 1.
void RealisticScales(superroc::core::GgmlType type,
                     std::vector<std::uint8_t>* bytes, float factor) {
  using superroc::core::GgmlType;
  namespace q = superroc::quant;
  std::uint8_t* p = bytes->data();
  const std::size_t n = bytes->size();
  switch (type) {
    case GgmlType::kMXFP4:
      Check(factor == 1.0F, "mxfp4 scales admit only factor 1");
      for (std::size_t i = 0; i + sizeof(q::block_mxfp4) <= n;
           i += sizeof(q::block_mxfp4)) {
        p[i + offsetof(q::block_mxfp4, e)] =
            static_cast<std::uint8_t>(121 + Next() % 4);
      }
      break;
    case GgmlType::kNVFP4:
      Check(factor == 1.0F, "nvfp4 scales admit only factor 1");
      for (std::size_t i = 0; i + sizeof(q::block_nvfp4) <= n;
           i += sizeof(q::block_nvfp4)) {
        for (int k = 0; k < 4; ++k) {
          p[i + offsetof(q::block_nvfp4, d) + k] =
              static_cast<std::uint8_t>(((1 + Next() % 3) << 3) | (Next() & 7));
        }
      }
      break;
    case GgmlType::kQ8_0:
      for (std::size_t i = 0; i + sizeof(q::block_q8_0) <= n;
           i += sizeof(q::block_q8_0)) {
        const std::uint16_t d = HalfBits(2e-4F * (1 + Next() % 4) * factor);
        std::memcpy(p + i + offsetof(q::block_q8_0, d), &d, sizeof(d));
      }
      break;
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K: {
      const std::size_t bs = type == GgmlType::kQ4_K ? sizeof(q::block_q4_K)
                                                     : sizeof(q::block_q5_K);
      for (std::size_t i = 0; i + bs <= n; i += bs) {
        const std::uint16_t d = HalfBits(5e-5F * (1 + Next() % 4) * factor);
        const std::uint16_t m = HalfBits(5e-5F * (1 + Next() % 4) * factor);
        std::memcpy(p + i, &d, sizeof(d));      // d is the first field
        std::memcpy(p + i + 2, &m, sizeof(m));  // dmin the second
      }
      break;
    }
    case GgmlType::kQ6_K:
      for (std::size_t i = 0; i + sizeof(q::block_q6_K) <= n;
           i += sizeof(q::block_q6_K)) {
        const std::uint16_t d = HalfBits(2e-5F * (1 + Next() % 4) * factor);
        std::memcpy(p + i + offsetof(q::block_q6_K, d), &d, sizeof(d));
      }
      break;
    default:
      Check(false, "no realistic-scale rule for this format");
      break;
  }
}

float ClampedRelu(float x) {
  const float c = 16.0F * std::tanh(x / 16.0F);
  return c > 0.0F ? c * c : 0.0F;
}

float SituAct(float g, float u, float beta, float lb) {
  const float act = beta * std::tanh(g / beta) / (1.0F + std::exp(-g));
  const float lin = lb > 0.0F ? lb * std::tanh(u / lb) : u;
  return act * lin;
}

float Silu(float x) {
  return x / (1.0F + std::exp(-x));
}

void Dequant(superroc::core::GgmlType type, const void* src, float* dst,
             std::size_t k) {
  using superroc::core::GgmlType;
  switch (type) {
    case GgmlType::kQ4_K:
      superroc::quant::DequantizeQ4_K(src, dst, k);
      break;
    case GgmlType::kQ5_K:
      superroc::quant::DequantizeQ5_K(src, dst, k);
      break;
    case GgmlType::kQ6_K:
      superroc::quant::DequantizeQ6_K(src, dst, k);
      break;
    case GgmlType::kMXFP4:
      superroc::quant::DequantizeMXFP4(src, dst, k);
      break;
    case GgmlType::kNVFP4:
      superroc::quant::DequantizeNVFP4(src, dst, k);
      break;
    default:
      superroc::quant::DequantizeQ8_0(src, dst, k);
      break;
  }
  // The device multiplies each decoded weight after one rounding to F16.
  // With large inputs the products cancel, so the reference must hold the
  // same rounded weights or the comparison measures that rounding instead.
  for (std::size_t i = 0; i < k; ++i) {
    dst[i] = __half2float(__float2half(dst[i]));
  }
}

// One (activation, up type, down type, scales on/off) case over every listed
// row count. The reference weights are decoded once per expert, not per row.
// x_scale multiplies every input; the big cases use 3000 with weight scales
// 20 times today's.
void RunCase(superroc::quant::StockActivation activation,
             superroc::core::GgmlType up_type,
             superroc::core::GgmlType down_type, bool scaled,
             float x_scale = 1.0F) {
  using superroc::core::GgmlType;
  using superroc::quant::StockActivation;
  const bool merged = activation == StockActivation::kMergedSitu;
  const bool swiglu = activation == StockActivation::kSwiGlu;
  const float weight_factor = x_scale > 1.0F ? 20.0F : 1.0F;
  const std::uint32_t up_rows = merged ? 2 * kFf : kFf;
  const std::size_t up_row_bytes =
      superroc::quant::EncodedSizeBytes(up_type, kIn);
  const std::size_t gate_row_bytes = up_row_bytes;
  const std::size_t down_row_bytes =
      superroc::quant::EncodedSizeBytes(down_type, kFf);
  std::vector<std::uint8_t> up(up_row_bytes * up_rows * kExperts);
  std::vector<std::uint8_t> gate(swiglu ? gate_row_bytes * kFf * kExperts : 0);
  std::vector<std::uint8_t> down(down_row_bytes * kIn * kExperts);
  FillRandom(&up);
  RealisticScales(up_type, &up, weight_factor);
  if (swiglu) {
    FillRandom(&gate);
    RealisticScales(up_type, &gate, weight_factor);
  }
  FillRandom(&down);
  RealisticScales(down_type, &down, weight_factor);
  std::vector<float> up_scales(kExperts, 0.0F);
  std::vector<float> down_scales(kExperts, 0.0F);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    up_scales[e] = 0.5F + (Next() % 1000) / 1000.0F;
    down_scales[e] = 0.5F + (Next() % 1000) / 1000.0F;
  }

  void* up_dev = nullptr;
  void* gate_dev = nullptr;
  void* down_dev = nullptr;
  void* up_sc_dev = nullptr;
  void* down_sc_dev = nullptr;
  Check(hipMalloc(&up_dev, up.size()) == hipSuccess, "up alloc");
  if (swiglu) {
    Check(hipMalloc(&gate_dev, gate.size()) == hipSuccess, "gate alloc");
  }
  Check(hipMalloc(&down_dev, down.size()) == hipSuccess, "down alloc");
  Check(hipMemcpy(up_dev, up.data(), up.size(), hipMemcpyHostToDevice) ==
            hipSuccess,
        "up upload");
  if (swiglu) {
    Check(hipMemcpy(gate_dev, gate.data(), gate.size(),
                    hipMemcpyHostToDevice) == hipSuccess,
          "gate upload");
  }
  Check(hipMemcpy(down_dev, down.data(), down.size(), hipMemcpyHostToDevice) ==
            hipSuccess,
        "down upload");
  if (scaled) {
    Check(hipMalloc(&up_sc_dev, up_scales.size() * sizeof(float)) == hipSuccess,
          "up scale alloc");
    Check(hipMalloc(&down_sc_dev, down_scales.size() * sizeof(float)) ==
              hipSuccess,
          "down scale alloc");
    Check(
        hipMemcpy(up_sc_dev, up_scales.data(), up_scales.size() * sizeof(float),
                  hipMemcpyHostToDevice) == hipSuccess,
        "up scale upload");
    Check(hipMemcpy(down_sc_dev, down_scales.data(),
                    down_scales.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "down scale upload");
  }
  if (g_failures != 0) {
    return;
  }

  // Host reference weights, decoded once per expert.
  std::vector<float> up_ref(kExperts * up_rows * kIn, 0.0F);
  std::vector<float> gate_ref(kExperts * kFf * kIn, 0.0F);
  std::vector<float> down_ref(kExperts * kIn * kFf, 0.0F);
  // Holds one decoded row of either matrix: kIn values (up, gate) or kFf
  // (down).
  std::vector<float> row_buf(std::max(kIn, kFf), 0.0F);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    for (std::uint32_t j = 0; j < up_rows; ++j) {
      Dequant(up_type,
              up.data() +
                  (static_cast<std::size_t>(e) * up_rows + j) * up_row_bytes,
              row_buf.data(), kIn);
      std::copy_n(
          row_buf.data(), kIn,
          up_ref.data() + (static_cast<std::size_t>(e) * up_rows + j) * kIn);
    }
    if (swiglu) {
      for (std::uint32_t j = 0; j < kFf; ++j) {
        Dequant(up_type,
                gate.data() +
                    (static_cast<std::size_t>(e) * kFf + j) * gate_row_bytes,
                row_buf.data(), kIn);
        std::copy_n(
            row_buf.data(), kIn,
            gate_ref.data() + (static_cast<std::size_t>(e) * kFf + j) * kIn);
      }
    }
    for (std::uint32_t i = 0; i < kIn; ++i) {
      Dequant(down_type,
              down.data() +
                  (static_cast<std::size_t>(e) * kIn + i) * down_row_bytes,
              row_buf.data(), kFf);
      std::copy_n(
          row_buf.data(), kFf,
          down_ref.data() + (static_cast<std::size_t>(e) * kIn + i) * kFf);
    }
  }

  superroc::quant::StockExpertsHandle handle;
  std::string error;
  Check(superroc::quant::StockExpertsInit(&handle, kMaxRows, kSlots, kExperts,
                                          kIn, up_rows, kIn, kFf, merged,
                                          nullptr, &error, swiglu),
        error.c_str());
  if (g_failures != 0) {
    return;
  }

  std::vector<float> up_row(kIn);
  std::vector<float> down_row(kFf);
  std::vector<float> xh_buf(kMaxRows * kIn);
  float ref_mid_max = 0.0F;
  for (const std::uint32_t rows : kRowsList) {
    std::vector<std::int32_t> ids(rows * kSlots);
    std::vector<float> weights(rows * kSlots);
    std::vector<float> x(rows * kIn);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      ids[i] = static_cast<std::int32_t>(Next() % kExperts);
      weights[i] = (Next() % 1000) / 1000.0F;
    }
    for (auto& v : x) {
      v = (((Next() % 2000) / 1000.0F) - 1.0F) * x_scale;
    }
    // The device rounds each input row the way ScaleCastKernel does: the
    // row's largest |x| picks e >= 0 with max * 2^-e <= 64, then x * 2^-e
    // goes to half and back, times 2^e.
    for (std::uint32_t r = 0; r < rows; ++r) {
      float row_max = 0.0F;
      for (std::uint32_t k = 0; k < kIn; ++k) {
        row_max = std::max(row_max, std::fabs(x[r * kIn + k]));
      }
      int e = 0;
      if (row_max > 0.0F && std::isfinite(row_max)) {
        float t = row_max;
        while (t > 64.0F) {
          t *= 0.5F;
          ++e;
        }
      }
      const float inv = std::ldexp(1.0F, -e);
      const float fwd = std::ldexp(1.0F, e);
      for (std::uint32_t k = 0; k < kIn; ++k) {
        xh_buf[r * kIn + k] =
            __half2float(__float2half(x[r * kIn + k] * inv)) * fwd;
      }
    }
    void* x_dev = nullptr;
    void* out_dev = nullptr;
    Check(hipMalloc(&x_dev, x.size() * sizeof(float)) == hipSuccess, "x alloc");
    Check(hipMalloc(&out_dev, rows * kIn * sizeof(float)) == hipSuccess,
          "out alloc");
    Check(hipMemcpy(x_dev, x.data(), x.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "x upload");
    if (g_failures != 0) {
      return;
    }
    superroc::quant::StockExpertsRunArgs args;
    args.up.data = up_dev;
    args.up.type = up_type;
    args.up.rows = up_rows;
    args.up.cols = kIn;
    if (swiglu) {
      args.gate.data = gate_dev;
      args.gate.type = up_type;
      args.gate.rows = kFf;
      args.gate.cols = kIn;
    }
    args.down.data = down_dev;
    args.down.type = down_type;
    args.down.rows = kIn;
    args.down.cols = kFf;
    args.ids_host = ids.data();
    args.weights_host = weights.data();
    args.rows_device = static_cast<const float*>(x_dev);
    args.rows = rows;
    args.slots = kSlots;
    args.n_experts = kExperts;
    args.up_scales_device =
        scaled ? static_cast<const float*>(up_sc_dev) : nullptr;
    args.down_scales_device =
        scaled ? static_cast<const float*>(down_sc_dev) : nullptr;
    args.out_device = static_cast<float*>(out_dev);
    args.activation = activation;
    if (merged) {
      args.situ.beta = kSituBeta;
      args.situ.linear_beta = kSituLinearBeta;
    }
    args.stream = nullptr;
    Check(superroc::quant::StockExpertsRun(&handle, args, &error),
          error.c_str());
    std::vector<float> out(rows * kIn, 0.0F);
    Check(hipMemcpy(out.data(), out_dev, out.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "out download");
    Check(hipDeviceSynchronize() == hipSuccess, "sync");
    // Host reference through the published decoders: up rows, the
    // activation, down rows, then the weighted sum, with the per-expert
    // scales applied to each projection's output rows as on device.
    std::vector<float> ref(rows * kIn, 0.0F);
    std::vector<float> act(kFf);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        const std::int32_t e = ids[r * kSlots + s];
        const float w = weights[r * kSlots + s];
        const float* xh = xh_buf.data() + r * kIn;
        if (merged) {
          const float* m = up_ref.data() + e * up_rows * kIn;
          for (std::uint32_t j = 0; j < kFf; ++j) {
            float g = 0.0F;
            float u = 0.0F;
            for (std::uint32_t k = 0; k < kIn; ++k) {
              g += m[j * kIn + k] * xh[k];
              u += m[(kFf + j) * kIn + k] * xh[k];
            }
            if (scaled) {
              g *= up_scales[e];
              u *= up_scales[e];
            }
            act[j] = SituAct(g, u, kSituBeta, kSituLinearBeta);
          }
        } else if (swiglu) {
          const float* urows = up_ref.data() + e * kFf * kIn;
          const float* grows = gate_ref.data() + e * kFf * kIn;
          for (std::uint32_t j = 0; j < kFf; ++j) {
            float g = 0.0F;
            float u = 0.0F;
            for (std::uint32_t k = 0; k < kIn; ++k) {
              g += grows[j * kIn + k] * xh[k];
              u += urows[j * kIn + k] * xh[k];
            }
            if (scaled) {
              g *= up_scales[e];
              u *= up_scales[e];
            }
            act[j] = Silu(g) * u;
          }
        } else {
          const float* urows = up_ref.data() + e * kFf * kIn;
          for (std::uint32_t j = 0; j < kFf; ++j) {
            float acc = 0.0F;
            for (std::uint32_t k = 0; k < kIn; ++k) {
              acc += urows[j * kIn + k] * xh[k];
            }
            if (scaled) {
              acc *= up_scales[e];
            }
            act[j] = ClampedRelu(acc);
          }
        }
        for (std::uint32_t j = 0; j < kFf; ++j) {
          ref_mid_max = std::max(ref_mid_max, std::fabs(act[j]));
        }
        const float* drows = down_ref.data() + e * kIn * kFf;
        for (std::uint32_t i = 0; i < kIn; ++i) {
          float acc = 0.0F;
          for (std::uint32_t k = 0; k < kFf; ++k) {
            acc += drows[i * kFf + k] * act[k];
          }
          if (scaled) {
            acc *= down_scales[e];
          }
          ref[r * kIn + i] += w * acc;
        }
      }
    }
    float max_ref = 0.0F;
    float max_diff = 0.0F;
    for (std::size_t i = 0; i < out.size(); ++i) {
      max_ref = std::max(max_ref, std::fabs(ref[i]));
      max_diff = std::max(max_diff, OrInf(std::fabs(out[i] - ref[i])));
    }
    // A comparison only counts when both sides are finite and not all zero.
    bool finite = std::isfinite(max_ref) && max_ref > 1e-4F;
    for (std::size_t i = 0; finite && i < out.size(); ++i) {
      finite = std::isfinite(out[i]) && std::isfinite(ref[i]);
    }
    Check(finite, "non-finite or all-zero rows: the case compares nothing");
    const float rel = max_diff / std::max(max_ref, 1e-6F);
    char what[192];
    std::snprintf(what, sizeof(what),
                  "case act=%d up=%d down=%d scaled=%d rows=%u rel=%.5f",
                  static_cast<int>(activation), static_cast<int>(up_type),
                  static_cast<int>(down_type), scaled ? 1 : 0, rows, rel);
    Check(rel < 2e-3F, what);
    hipFree(x_dev);
    hipFree(out_dev);
    if (g_failures != 0) {
      return;
    }
  }
  std::printf(
      "case act=%d up=%d down=%d scaled=%d x_scale=%.1f ref_mid_max=%g\n",
      static_cast<int>(activation), static_cast<int>(up_type),
      static_cast<int>(down_type), scaled ? 1 : 0, static_cast<double>(x_scale),
      static_cast<double>(ref_mid_max));
  if (swiglu && x_scale > 1.0F) {
    Check(ref_mid_max > 65504.0F,
          "swiglu big case proves nothing: ref mid below half max");
  }
  superroc::quant::StockExpertsDestroy(&handle);
  hipFree(up_dev);
  if (gate_dev != nullptr) {
    hipFree(gate_dev);
  }
  hipFree(down_dev);
  if (up_sc_dev != nullptr) {
    hipFree(up_sc_dev);
  }
  if (down_sc_dev != nullptr) {
    hipFree(down_sc_dev);
  }
}

/// A stock file's expert layer: what one step of the shared path costs.
struct LayerShape {
  const char* name;
  superroc::quant::StockActivation activation;
  superroc::core::GgmlType up_type, down_type;
  std::uint32_t hidden, ff, experts, slots;
};

/// One layer's weights and scratch, and steps with fresh random routing.
struct LayerRig {
  LayerShape shape;
  void* up{nullptr};
  void* gate{nullptr};
  void* down{nullptr};
  void* x{nullptr};
  void* ids{nullptr};
  void* weights{nullptr};
  void* out{nullptr};
  superroc::quant::StockExpertsHandle handle;
  std::uint32_t max_rows{0};
  static constexpr std::uint32_t kSets = 16;

  bool Build(const LayerShape& s, std::uint32_t rows) {
    using superroc::quant::EncodedSizeBytes;
    using superroc::quant::StockActivation;
    shape = s;
    max_rows = rows;
    const bool swiglu = s.activation == StockActivation::kSwiGlu;
    const auto matrix = [&](void** dev, superroc::core::GgmlType type,
                            std::size_t m, std::size_t k) {
      std::vector<std::uint8_t> bytes(EncodedSizeBytes(type, k) * m *
                                      s.experts);
      FillRandom(&bytes);
      RealisticScales(type, &bytes, 1.0F);
      return hipMalloc(dev, bytes.size()) == hipSuccess &&
             hipMemcpy(*dev, bytes.data(), bytes.size(),
                       hipMemcpyHostToDevice) == hipSuccess;
    };
    if (!matrix(&up, s.up_type, s.ff, s.hidden) ||
        (swiglu && !matrix(&gate, s.up_type, s.ff, s.hidden)) ||
        !matrix(&down, s.down_type, s.hidden, s.ff)) {
      return false;
    }
    std::vector<float> xs(static_cast<std::size_t>(rows) * s.hidden);
    for (auto& v : xs) {
      v = ((Next() % 2000) / 1000.0F) - 1.0F;
    }
    const std::size_t n = static_cast<std::size_t>(rows) * s.slots;
    std::vector<std::int32_t> route(n * kSets);
    std::vector<float> w(n * kSets);
    for (std::size_t i = 0; i < route.size(); ++i) {
      // The slots of a row hold different experts.
      const std::size_t first = i - i % s.slots;
      std::int32_t e = 0;
      do {
        e = static_cast<std::int32_t>(Next() % s.experts);
      } while (std::find(route.begin() + first, route.begin() + i, e) !=
               route.begin() + i);
      route[i] = e;
      w[i] = 0.05F + (Next() % 1000) / 1000.0F;
    }
    const auto put = [](void** dev, const void* host, std::size_t bytes) {
      return hipMalloc(dev, bytes) == hipSuccess &&
             hipMemcpy(*dev, host, bytes, hipMemcpyHostToDevice) == hipSuccess;
    };
    std::string error;
    const bool ok = put(&x, xs.data(), xs.size() * 4) &&
                    put(&ids, route.data(), route.size() * 4) &&
                    put(&weights, w.data(), w.size() * 4) &&
                    hipMalloc(&out, xs.size() * 4) == hipSuccess &&
                    superroc::quant::StockExpertsInit(
                        &handle, rows, s.slots, s.experts, s.hidden, s.ff,
                        s.hidden, s.ff, false, nullptr, &error, swiglu);
    if (!ok) {
      std::printf("layer %s: no scratch %s\n", s.name, error.c_str());
    }
    return ok;
  }

  bool Step(std::uint32_t rows, std::uint32_t set) {
    superroc::quant::StockExpertsRunArgs a;
    a.up = {up, shape.up_type, shape.ff, shape.hidden};
    if (gate != nullptr) {
      a.gate = {gate, shape.up_type, shape.ff, shape.hidden};
    }
    a.down = {down, shape.down_type, shape.hidden, shape.ff};
    const std::size_t at =
        static_cast<std::size_t>(set % kSets) * max_rows * shape.slots;
    a.ids_device = static_cast<const std::int32_t*>(ids) + at;
    a.weights_device = static_cast<const float*>(weights) + at;
    a.rows_device = static_cast<const float*>(x);
    a.rows = rows;
    a.slots = shape.slots;
    a.n_experts = shape.experts;
    a.out_device = static_cast<float*>(out);
    a.activation = shape.activation;
    std::string error;
    const bool ok = superroc::quant::StockExpertsRun(&handle, a, &error);
    if (!ok) {
      std::printf("layer %s: %s\n", shape.name, error.c_str());
    }
    return ok;
  }

  void Free() {
    superroc::quant::StockExpertsDestroy(&handle);
    for (void** p : {&up, &gate, &down, &x, &ids, &weights, &out}) {
      if (*p != nullptr) {
        (void)hipFree(*p);
        *p = nullptr;
      }
    }
  }
};

constexpr LayerShape kLayers[] = {
    {"swiglu-512", superroc::quant::StockActivation::kSwiGlu,
     superroc::core::GgmlType::kQ4_K, superroc::core::GgmlType::kQ4_K, 2048,
     512, 256, 6},
    {"swiglu-1536-q6", superroc::quant::StockActivation::kSwiGlu,
     superroc::core::GgmlType::kQ4_K, superroc::core::GgmlType::kQ6_K, 2048,
     1536, 64, 4},
    {"swiglu-1536-q5", superroc::quant::StockActivation::kSwiGlu,
     superroc::core::GgmlType::kQ5_K, superroc::core::GgmlType::kQ5_K, 2048,
     1536, 64, 4},
    {"relu-4096-mxfp4", superroc::quant::StockActivation::kClampedRelu,
     superroc::core::GgmlType::kMXFP4, superroc::core::GgmlType::kMXFP4, 768,
     4096, 128, 10}};
/// Rows of 4 * 256 + 128 values.
constexpr LayerShape kUnevenLayer = {
    "relu-1152-nvfp4",
    superroc::quant::StockActivation::kClampedRelu,
    superroc::core::GgmlType::kNVFP4,
    superroc::core::GgmlType::kNVFP4,
    1152,
    1152,
    128,
    8};

/// The register kernels may read 256 values from any multiple of 256 inside a
/// row, so every buffer they take rows from has that much room behind the last
/// one. 64 rows of 1152 values fill whole pages: a rounded-up size cannot hide
/// missing room.
void RowRoom() {
  constexpr std::uint32_t kRows = 64, kSlots = 4, kWidth = 1152;
  const auto room = [](void* p, std::size_t rows, const char* what) {
    hipDeviceptr_t base = nullptr;
    std::size_t bytes = 0;
    const std::size_t want = (rows * kWidth + 256) * 2;
    const bool found =
        p != nullptr && hipMemGetAddressRange(&base, &bytes, p) == hipSuccess;
    std::printf("row room: %zu bytes allocated, %zu needed\n", bytes, want);
    Check(found && base == p && bytes >= want, what);
  };
  for (const bool merged : {false, true}) {
    superroc::quant::StockExpertsHandle handle;
    std::string error;
    Check(superroc::quant::StockExpertsInit(
              &handle, kRows, kSlots, 8, kWidth, merged ? 2 * kWidth : kWidth,
              kWidth, kWidth, merged, nullptr, &error),
          "scratch");
    room(handle.x_half, kRows, "no room behind the input rows");
    room(merged ? handle.pack_half : handle.mid_half, kRows * kSlots,
         "no room behind the rows of the down projection");
    superroc::quant::StockExpertsDestroy(&handle);
  }
}

/// The measured forms on exact lists (SUPERROC_STOCK_EXPERTS_FORMS=1) against
/// the 64-row tile kernel on padded lists: the same output bits, at reply,
/// draft-check and prompt widths.
void FormIdentity() {
  constexpr std::uint32_t kRows = 700;
  std::vector<LayerShape> shapes(std::begin(kLayers), std::end(kLayers));
  shapes.push_back(kUnevenLayer);
  for (const LayerShape& shape : shapes) {
    LayerRig rig;
    if (!rig.Build(shape, kRows)) {
      Check(false, "layer rig");
      return;
    }
    for (const std::uint32_t rows : {1U, 2U, 5U, 17U, 100U, 700U}) {
      const std::size_t n = static_cast<std::size_t>(rows) * shape.hidden;
      std::vector<float> sides[2];
      for (int on = 0; on < 2; ++on) {
        superroc_kq_set_forms(on);
        const std::vector<float> poison(n, -12345.0F);
        Check(hipMemcpy(rig.out, poison.data(), n * 4, hipMemcpyHostToDevice) ==
                      hipSuccess &&
                  rig.Step(rows, rows) && hipDeviceSynchronize() == hipSuccess,
              "step");
        sides[on].resize(n);
        Check(hipMemcpy(sides[on].data(), rig.out, n * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "back");
      }
      superroc_kq_set_forms(-1);
      std::size_t live = 0;
      for (const float v : sides[0]) {
        live += std::isfinite(v) && v != 0.0F && v != -12345.0F;
      }
      Check(live * 10 > n * 9, "the reference step has no values");
      Check(std::memcmp(sides[0].data(), sides[1].data(), n * 4) == 0,
            shape.name);
    }
    std::printf("layer %s: both settings gave the same bits\n", shape.name);
    rig.Free();
  }
}

/// bench [ROUNDS]: microseconds per layer step, from the call to an idle
/// device: padded lists on the 64-row tile kernel, exact lists on each form
/// and on the measured choice. The arms run in mirrored order; the first
/// round is not used.
int BenchLayers(int rounds) {
  constexpr std::uint32_t kRows = 512;
  constexpr const char* kNames[] = {"padded", "tile64", "reg64",
                                    "reg32",  "tile16", "choice"};
  constexpr int kArms = 6;
  for (const LayerShape& shape : kLayers) {
    LayerRig rig;
    if (!rig.Build(shape, kRows)) {
      return EXIT_FAILURE;
    }
    for (const std::uint32_t rows : {1U, 2U, 3U, 5U, 9U, 17U, 128U, 512U}) {
      std::vector<double> us[kArms];
      const auto time_arm = [&](int arm) {
        superroc_kq_set_forms(arm != 0);
        superroc_kq_force_form(arm == kArms - 1 ? -1 : arm - 1);
        const std::uint32_t steps = rows < 100 ? 48 : 8;
        bool ok = rig.Step(rows, 0) && hipDeviceSynchronize() == hipSuccess;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t i = 1; ok && i <= steps; ++i) {
          ok = rig.Step(rows, i);
        }
        (void)hipDeviceSynchronize();
        const double t = std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - t0)
                             .count() /
                         steps;
        superroc_kq_force_form(-1);
        superroc_kq_set_forms(-1);
        return ok ? t : 1e9;
      };
      for (int r = 0; r <= rounds; ++r) {
        for (int i = 0; i < kArms; ++i) {
          const int arm = r % 2 == 0 ? i : kArms - 1 - i;
          const double t = time_arm(arm);
          if (r > 0) {
            us[arm].push_back(t);
          }
        }
      }
      std::printf("LAYER %s rows %2u:", shape.name, rows);
      for (int arm = 0; arm < kArms; ++arm) {
        auto& v = us[arm];
        std::sort(v.begin(), v.end());
        std::printf(" | %s %6.1f (%.1f-%.1f)", kNames[arm], v[v.size() / 2],
                    v.front(), v.back());
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    rig.Free();
  }
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    return BenchLayers(argc > 2 ? std::max(1, std::atoi(argv[2])) : 6);
  }
  using superroc::core::GgmlType;
  using superroc::quant::StockActivation;
  RunCase(StockActivation::kClampedRelu, GgmlType::kMXFP4, GgmlType::kMXFP4,
          false);
  RunCase(StockActivation::kClampedRelu, GgmlType::kNVFP4, GgmlType::kNVFP4,
          false);
  RunCase(StockActivation::kClampedRelu, GgmlType::kQ5_K, GgmlType::kQ5_K,
          false);
  RunCase(StockActivation::kClampedRelu, GgmlType::kQ8_0, GgmlType::kQ8_0,
          false);
  RunCase(StockActivation::kClampedRelu, GgmlType::kNVFP4, GgmlType::kQ8_0,
          true);
  RunCase(StockActivation::kMergedSitu, GgmlType::kQ5_K, GgmlType::kQ5_K,
          false);
  RunCase(StockActivation::kMergedSitu, GgmlType::kQ4_K, GgmlType::kQ6_K, true);
  RunCase(StockActivation::kSwiGlu, GgmlType::kQ8_0, GgmlType::kQ8_0, false);
  RunCase(StockActivation::kSwiGlu, GgmlType::kQ4_K, GgmlType::kQ6_K, false);
  RunCase(StockActivation::kSwiGlu, GgmlType::kQ5_K, GgmlType::kQ5_K, true);
  RunCase(StockActivation::kClampedRelu, GgmlType::kQ8_0, GgmlType::kQ8_0,
          false, 3000.0F);
  RunCase(StockActivation::kMergedSitu, GgmlType::kQ5_K, GgmlType::kQ5_K, false,
          3000.0F);
  RunCase(StockActivation::kSwiGlu, GgmlType::kQ8_0, GgmlType::kQ8_0, false,
          3000.0F);
  RowRoom();
  FormIdentity();
  if (g_failures != 0) {
    std::printf("%d failure(s)\n", g_failures);
    return EXIT_FAILURE;
  }
  std::printf("stock_experts_gpu_test: ALL OK\n");
  return EXIT_SUCCESS;
}
