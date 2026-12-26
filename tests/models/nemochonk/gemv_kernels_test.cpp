// Single-token projection GEMVs (Q8_0 and single-scale 4-bit type 101)
// against a host dequantize-and-dot reference (f64 accumulators, relative
// error <= 1e-5), plus fused launches against the separate launches they
// replace.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/kernels/rocm/gemv.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace rocm = superroc::models::nemochonk::rocm;
using superroc::core::GgmlType;

namespace {

constexpr std::size_t kBlockElems = 32;
constexpr std::size_t kQ8BlockBytes = 34;
constexpr std::size_t kFp4BlockBytes = 17;
// Relative error bar of the step: f32 accumulate against the f64 reference.
constexpr double kTol = 1e-5;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }
  void Upload(const std::vector<T>& host) {
    if (host.size() != count_) {
      throw std::runtime_error("upload size mismatch");
    }
    CheckHip(hipMemcpy(data_, host.data(), bytes(), hipMemcpyHostToDevice),
             "hipMemcpy H2D");
  }
  std::vector<T> Download() const {
    std::vector<T> host(count_);
    CheckHip(hipMemcpy(host.data(), data_, bytes(), hipMemcpyDeviceToHost),
             "hipMemcpy D2H");
    return host;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

// Exact binary fractions representable in half, as (bits, value), near the
// scale of real Q8_0 block scales.
constexpr std::uint16_t kHalfBits[] = {0x1400, 0x1800, 0x1B00, 0x1C00,
                                       0x1E00, 0x2000, 0x2100, 0x2400};
constexpr float kHalfValues[] = {0.0009765625F, 0.001953125F, 0.00341796875F,
                                 0.00390625F,   0.005859375F, 0.0078125F,
                                 0.009765625F,  0.015625F};

// One decoded 4-bit code from a nibble.
int Fp4Code(std::uint8_t nibble) {
  constexpr int kSets[3][8] = {{0, 1, 2, 3, 4, 6, 8, 10},
                               {1, 3, 5, 7, 10, 12, 16, 20},
                               {0, 1, 2, 3, 4, 5, 6, 8}};
  const int mag = kSets[superroc::core::CurrentFp4Steps() - 1][nibble & 7];
  return (nibble & 8) != 0 ? -mag : mag;
}

double Fp4Scale(std::uint8_t e) {
  if (e > 0x7e) {
    return 0.0;
  }
  // A scale byte of the second and the third set is worth a quarter.
  const double unit = superroc::core::CurrentFp4Steps() == 1 ? 1.0 : 0.25;
  const int exp = (e >> 3) & 0xF;
  const int man = e & 7;
  if (exp == 0) {
    return unit * static_cast<double>(man) / 1024.0;
  }
  const std::uint32_t bits = (static_cast<std::uint32_t>(exp + 119) << 23) |
                             (static_cast<std::uint32_t>(man) << 20);
  float value = 0.0F;
  std::memcpy(&value, &bits, 4);
  return unit * static_cast<double>(value);
}

struct HostMatrix {
  GgmlType type{GgmlType::kQ8_0};
  std::uint64_t rows{0};
  std::uint64_t cols{0};
  std::vector<std::uint8_t> weights;
  std::vector<float> x;
  std::vector<float> ref;
};

HostMatrix MakeMatrix(GgmlType type, std::uint64_t rows, std::uint64_t cols,
                      std::uint32_t seed) {
  if ((cols % kBlockElems) != 0) {
    throw std::runtime_error("test shape cols not a multiple of 32");
  }
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  HostMatrix m;
  m.type = type;
  m.rows = rows;
  m.cols = cols;
  const std::size_t num_blocks = static_cast<std::size_t>(cols / kBlockElems);
  const bool q8 = type == GgmlType::kQ8_0;
  const std::size_t block_bytes = q8 ? kQ8BlockBytes : kFp4BlockBytes;
  m.weights.resize(static_cast<std::size_t>(rows) * num_blocks * block_bytes);
  m.x.resize(static_cast<std::size_t>(cols));
  for (float& v : m.x) {
    v = static_cast<float>(normal(rng));
  }
  m.ref.assign(static_cast<std::size_t>(rows), 0.0);
  for (std::uint64_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    for (std::size_t b = 0; b < num_blocks; ++b) {
      std::uint8_t* blk =
          m.weights.data() +
          (static_cast<std::size_t>(r) * num_blocks + b) * block_bytes;
      const float* xb = m.x.data() + b * kBlockElems;
      if (q8) {
        const std::size_t k = rng() % 8;
        const std::uint16_t bits = kHalfBits[k];
        blk[0] = static_cast<std::uint8_t>(bits & 0xFF);
        blk[1] = static_cast<std::uint8_t>(bits >> 8);
        double dot = 0.0;
        for (std::size_t i = 0; i < kBlockElems; ++i) {
          const std::int8_t q =
              static_cast<std::int8_t>(static_cast<int>(rng() % 129) - 64);
          blk[2 + i] = static_cast<std::uint8_t>(q);
          dot += static_cast<double>(q) * static_cast<double>(xb[i]);
        }
        acc += static_cast<double>(kHalfValues[k]) * dot;
      } else {
        for (std::size_t j = 0; j < 16; ++j) {
          blk[j] = static_cast<std::uint8_t>(byte_dist(rng));
        }
        // Cover subnormal, normal, and out-of-range scale bytes.
        std::uint8_t e = 0;
        switch (rng() % 8) {
          case 0:
            e = 0;
            break;
          case 1:
            e = static_cast<std::uint8_t>(1 + rng() % 7);
            break;
          case 2:
            e = 0x7f;
            break;
          default: {
            const unsigned exp = 1U + rng() % 4U;
            e = static_cast<std::uint8_t>((exp << 3U) | (rng() % 8U));
            break;
          }
        }
        blk[16] = e;
        const double scale = Fp4Scale(e);
        double lo_dot = 0.0;
        double hi_dot = 0.0;
        for (std::size_t j = 0; j < 16; ++j) {
          lo_dot += static_cast<double>(Fp4Code(blk[j] & 0xF)) *
                    static_cast<double>(xb[j]);
          hi_dot += static_cast<double>(Fp4Code(blk[j] >> 4)) *
                    static_cast<double>(xb[16 + j]);
        }
        acc += scale * (lo_dot + hi_dot);
      }
    }
    m.ref[static_cast<std::size_t>(r)] = acc;
  }
  return m;
}

void CheckOutput(const std::vector<float>& y, const std::vector<float>& ref,
                 const std::string& label) {
  if (y.size() != ref.size()) {
    throw std::runtime_error(label + ": output size mismatch");
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double got = static_cast<double>(y[i]);
    const double want = ref[i];
    const double denom = std::max(1.0, std::abs(want));
    worst = std::max(worst, OrInf(std::abs(got - want) / denom));
  }
  if (!(worst <= kTol)) {
    throw std::runtime_error(label + ": worst relative error " +
                             std::to_string(worst) + " > " +
                             std::to_string(kTol));
  }
  std::printf("ok %-34s worst_rel=%.3e\n", label.c_str(), worst);
}

void RunSingle(GgmlType type, std::uint64_t rows, std::uint64_t cols,
               std::uint32_t seed, const std::string& label) {
  HostMatrix m = MakeMatrix(type, rows, cols, seed);
  HipBuffer<std::uint8_t> w(m.weights.size());
  HipBuffer<float> x(static_cast<std::size_t>(cols));
  HipBuffer<float> y(static_cast<std::size_t>(rows));
  w.Upload(m.weights);
  x.Upload(m.x);
  rocm::NcGemvMatrix mat{};
  mat.weights = w.get();
  mat.x = x.get();
  mat.y = y.get();
  mat.rows = rows;
  mat.cols = cols;
  mat.type = type;
  if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
    throw std::runtime_error(label + ": launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  CheckOutput(y.Download(), m.ref, label);
}

void RunFusedAgainstSeparate(
    GgmlType type,
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& shapes,
    std::uint32_t seed, const std::string& label, bool check_cpu_ref) {
  const std::size_t count = shapes.size();
  if (count == 0 || count > rocm::kNcGemvMaxMatrices) {
    throw std::runtime_error("bad fused test size");
  }
  std::vector<HostMatrix> host(count);
  std::vector<HipBuffer<std::uint8_t>*> weights;
  std::vector<HipBuffer<float>*> xs;
  std::vector<HipBuffer<float>*> ys;
  std::vector<HipBuffer<float>*> y_sep;
  std::vector<rocm::NcGemvMatrix> mats(count);
  std::vector<rocm::NcGemvMatrix> mats_sep(count);
  for (std::size_t i = 0; i < count; ++i) {
    host[i] = MakeMatrix(type, shapes[i].first, shapes[i].second,
                         seed + static_cast<std::uint32_t>(i) * 17U);
    weights.push_back(new HipBuffer<std::uint8_t>(host[i].weights.size()));
    xs.push_back(
        new HipBuffer<float>(static_cast<std::size_t>(shapes[i].second)));
    ys.push_back(
        new HipBuffer<float>(static_cast<std::size_t>(shapes[i].first)));
    y_sep.push_back(
        new HipBuffer<float>(static_cast<std::size_t>(shapes[i].first)));
    weights[i]->Upload(host[i].weights);
    xs[i]->Upload(host[i].x);
    mats[i].weights = weights[i]->get();
    mats[i].x = xs[i]->get();
    mats[i].y = ys[i]->get();
    mats[i].rows = shapes[i].first;
    mats[i].cols = shapes[i].second;
    mats[i].type = type;
    mats_sep[i] = mats[i];
    mats_sep[i].y = y_sep[i]->get();
  }
  if (!rocm::NcGemvCanFuse(mats.data(), static_cast<std::uint32_t>(count))) {
    throw std::runtime_error(label + ": NcGemvCanFuse false");
  }
  if (!rocm::NcGemvLaunch(mats.data(), static_cast<std::uint32_t>(count),
                          nullptr)) {
    throw std::runtime_error(label + ": fused launch false");
  }
  // Same arithmetic per row, so the fused and separate outputs must match
  // bit for bit.
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  for (std::size_t i = 0; i < count; ++i) {
    if (!rocm::NcGemvLaunch(&mats_sep[i], 1, nullptr)) {
      throw std::runtime_error(label + ": separate launch false");
    }
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  std::vector<std::vector<float>> fused_out(count);
  for (std::size_t i = 0; i < count; ++i) {
    fused_out[i] = ys[i]->Download();
    const std::vector<float> sep = y_sep[i]->Download();
    if (std::memcmp(fused_out[i].data(), sep.data(),
                    sep.size() * sizeof(float)) != 0) {
      throw std::runtime_error(label + ": segment " + std::to_string(i) +
                               " fused != separate");
    }
  }
  if (check_cpu_ref) {
    for (std::size_t i = 0; i < count; ++i) {
      CheckOutput(fused_out[i], host[i].ref,
                  label + "[" + std::to_string(i) + "]");
    }
  } else {
    std::printf("ok %-34s %zu segments fused==separate\n", label.c_str(),
                count);
  }
  for (std::size_t i = 0; i < count; ++i) {
    delete weights[i];
    delete xs[i];
    delete ys[i];
    delete y_sep[i];
  }
}

// The multi-row verify launch must match the single-token launch bit for bit
// on every row: that equality is what keeps a verify pass's projections equal
// to the plain decode step's.
void RunVerifyAgainstSeparate(GgmlType type, std::uint64_t rows,
                              std::uint64_t cols, std::uint32_t tokens,
                              std::uint32_t seed, const std::string& label) {
  HostMatrix m = MakeMatrix(type, rows, cols, seed);
  std::mt19937 rng(seed * 7U + 1U);
  std::normal_distribution<double> normal(0.0, 1.0);
  const std::size_t row_floats = static_cast<std::size_t>(cols);
  std::vector<float> xm(static_cast<std::size_t>(tokens) * row_floats);
  for (float& v : xm) {
    v = static_cast<float>(normal(rng));
  }
  HipBuffer<std::uint8_t> w(m.weights.size());
  HipBuffer<float> x(xm.size());
  HipBuffer<float> y(static_cast<std::size_t>(tokens) *
                     static_cast<std::size_t>(rows));
  w.Upload(m.weights);
  x.Upload(xm);
  if (!rocm::NcGemvVerifyM(w.get(), type, x.get(), y.get(), rows, cols, tokens,
                           nullptr)) {
    throw std::runtime_error(label + ": launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  const std::vector<float> multi = y.Download();
  for (std::uint32_t tok = 0; tok < tokens; ++tok) {
    HipBuffer<float> xt(row_floats);
    HipBuffer<float> yt(static_cast<std::size_t>(rows));
    xt.Upload(std::vector<float>(
        xm.begin() + static_cast<std::ptrdiff_t>(tok) * row_floats,
        xm.begin() + static_cast<std::ptrdiff_t>(tok + 1) * row_floats));
    rocm::NcGemvMatrix mat{};
    mat.weights = w.get();
    mat.x = xt.get();
    mat.y = yt.get();
    mat.rows = rows;
    mat.cols = cols;
    mat.type = type;
    if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
      throw std::runtime_error(label + ": separate launch false");
    }
    CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    const std::vector<float> single = yt.Download();
    const float* multi_row =
        multi.data() + static_cast<std::size_t>(tok) * rows;
    if (std::memcmp(multi_row, single.data(), single.size() * sizeof(float)) !=
        0) {
      throw std::runtime_error(label + ": row " + std::to_string(tok) +
                               " verify != single-token");
    }
  }
  std::printf("ok %-34s tokens=%u verify==separate\n", label.c_str(), tokens);
}

void CheckVerifyMRefused(GgmlType type) {
  HostMatrix m = MakeMatrix(type, 8, 64, 99U);
  HipBuffer<std::uint8_t> w(m.weights.size());
  HipBuffer<float> x(64 * 8);
  HipBuffer<float> y(8 * 8);
  if (rocm::NcGemvVerifyM(w.get(), type, x.get(), y.get(), 8, 64, 1, nullptr) ||
      rocm::NcGemvVerifyM(w.get(), type, x.get(), y.get(), 8, 64, 9, nullptr) ||
      rocm::NcGemvVerifyM(w.get(), type, x.get(), y.get(), 8, 48, 2, nullptr)) {
    throw std::runtime_error("NcGemvVerifyM accepted an invalid call");
  }
  std::printf("ok %-34s\n", "verify_m refusal checks");
}

void CheckSupported() {
  const GgmlType q8 = GgmlType::kQ8_0;
  const GgmlType fp4 = GgmlType::kQ4_0_ROCMFP4_FAST;
  if (!rocm::NcGemvSupported(q8, 24, 3072) ||
      !rocm::NcGemvSupported(fp4, 3072, 4096) ||
      !rocm::NcGemvSupported(q8, 1, 32)) {
    throw std::runtime_error("NcGemvSupported rejected a valid shape");
  }
  if (rocm::NcGemvSupported(GgmlType::kF32, 24, 3072) ||
      rocm::NcGemvSupported(GgmlType::kBF16, 24, 3072) ||
      rocm::NcGemvSupported(q8, 24, 48) || rocm::NcGemvSupported(q8, 0, 32) ||
      rocm::NcGemvSupported(q8, 24, 0)) {
    throw std::runtime_error("NcGemvSupported accepted an invalid shape");
  }
  rocm::NcGemvMatrix mats[2]{};
  mats[0].type = q8;
  mats[0].rows = 4;
  mats[0].cols = 32;
  mats[0].weights = mats[0].x = mats[0].y = nullptr;
  if (rocm::NcGemvCanFuse(mats, 1) || rocm::NcGemvCanFuse(mats, 0) ||
      rocm::NcGemvCanFuse(nullptr, 1) || rocm::NcGemvLaunch(mats, 1, nullptr)) {
    throw std::runtime_error("NcGemvCanFuse accepted null pointers");
  }
  const void* fake_weights = reinterpret_cast<const void*>(mats);
  const float* fake_x = reinterpret_cast<const float*>(mats);
  float* fake_y = reinterpret_cast<float*>(mats);
  mats[0].weights = mats[1].weights = fake_weights;
  mats[0].x = mats[1].x = fake_x;
  mats[0].y = mats[1].y = fake_y;
  mats[1].type = GgmlType::kQ4_0_ROCMFP4_FAST;
  mats[1].rows = 4;
  mats[1].cols = 32;
  if (rocm::NcGemvCanFuse(mats, 2)) {
    throw std::runtime_error("NcGemvCanFuse accepted mixed weight formats");
  }
  std::printf("ok %-34s\n", "supported/can_fuse checks");
}

// All logits before the existing Q8 refinement, including untouched guards.
// Use a small matrix in CI and opt into the full vocabulary on a timing ticket.
void CheckScreen267(unsigned rows) {
  constexpr unsigned pad = 32, cols = 3072;
  std::mt19937 random(267);
  std::vector<std::uint8_t> host(size_t(rows) * (cols / 32) * 17);
  for (size_t i = 0; i < host.size(); i += 17) {
    for (int j = 0; j < 16; j += 4) {
      const std::uint32_t v = random();
      std::memcpy(host.data() + i + j, &v, 4);
    }
    host[i + 16] = random() % 128;
  }
  HipBuffer<std::uint8_t> w(host.size());
  w.Upload(host);
  std::vector<float> input(3 * cols);
  for (float& v : input)
    v = std::uniform_real_distribution<float>(-1.f, 1.f)(random);
  HipBuffer<float> x(input.size()), a(3 * rows + 2 * pad),
      b(3 * rows + 2 * pad);
  x.Upload(input);
  CheckHip(hipMemset(a.get(), 0xff, a.bytes()), "guard A");
  CheckHip(hipMemset(b.get(), 0xff, b.bytes()), "guard B");
  auto launch = [&](bool alt) {
    if (!rocm::NcScreen267(w.get(), x.get(), (alt ? b : a).get() + pad, rows,
                           alt))
      throw std::runtime_error("267 launch");
  };
  auto check = [&] {
    auto ref = a.Download(), got = b.Download();
    for (size_t i = 0; i < ref.size(); ++i) {
      std::uint32_t bits;
      std::memcpy(&bits, &ref[i], 4);
      const bool guard = i < pad || i >= ref.size() - pad;
      if ((guard ? bits != 0xffffffffu : !std::isfinite(ref[i])) ||
          std::memcmp(&ref[i], &got[i], 4)) {
        std::fprintf(stderr, "267 mismatch index=%zu A=%a B=%a\n", i, ref[i],
                     got[i]);
        throw std::runtime_error("267 exactness");
      }
    }
  };
  launch(false);
  launch(true);
  check();
  if (rows == 262144) {
    hipEvent_t start, end;
    CheckHip(hipEventCreate(&start), "event");
    CheckHip(hipEventCreate(&end), "event");
    for (int arm : {0, 1, 1, 0, 1, 0, 0, 1}) {
      launch(arm);
      CheckHip(hipEventRecord(start), "start");
      for (int i = 0; i < 8; ++i)
        launch(arm);
      CheckHip(hipEventRecord(end), "end");
      CheckHip(hipEventSynchronize(end), "sync");
      float ms;
      CheckHip(hipEventElapsedTime(&ms, start, end), "elapsed");
      std::printf("HEAD267 arm=%d ms=%.6f\n", arm, ms / 8);
    }
    CheckHip(hipEventDestroy(start), "destroy");
    CheckHip(hipEventDestroy(end), "destroy");
    check();
  }
  std::printf("HEAD267 exact=%u guards=ok\n", 3 * rows);
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    CheckSupported();
    CheckScreen267(256);
    if (std::getenv("SUPERROC_NEMO_BENCH267")) {
      CheckScreen267(262144);
      return 0;
    }
    const struct ShapeCase {
      std::uint64_t rows;
      std::uint64_t cols;
      const char* name;
    } kSmall[] = {
        {1, 32, "q8 1x32"},       {3, 64, "q8 3x64"},
        {7, 96, "q8 7x96"},       {5, 768, "q8 5x768"},
        {7, 1536, "q8 7x1536"},   {24, 3072, "q8 24x3072"},
        {72, 3072, "q8 72x3072"}, {128, 3072, "q8 128x3072"},
    };
    const struct ModelCase {
      std::uint64_t rows;
      std::uint64_t cols;
      const char* name;
    } kModel[] = {
        {768, 3072, "q8 latent_down 768x3072"},
        {3072, 768, "q8 latent_up 3072x768"},
        {3072, 3072, "q8 attn_q 3072x3072"},
        {3072, 1536, "q8 attn_output 3072x1536"},
        {3072, 4096, "q8 shexp_down 3072x4096"},
        {4096, 3072, "q8 shexp_up 4096x3072"},
        {3072, 12288, "q8 dense_down 3072x12288"},
        {3072, 9216, "q8 gdp_k 3072x9216"},
        {262144, 3072, "q8 head 262144x3072"},
    };
    const struct Fp4Case {
      std::uint64_t rows;
      std::uint64_t cols;
      const char* name;
    } kFp4[] = {
        {1, 32, "fp4 1x32"},
        {7, 96, "fp4 7x96"},
        {5, 768, "fp4 5x768"},
        {7, 1536, "fp4 7x1536"},
        {24, 3072, "fp4 24x3072"},
        {72, 3072, "fp4 72x3072"},
        {768, 3072, "fp4 latent_down 768x3072"},
        {3072, 768, "fp4 latent_up 3072x768"},
        {3072, 3072, "fp4 attn_q 3072x3072"},
        {3072, 4096, "fp4 shexp_down 3072x4096"},
        {4096, 3072, "fp4 shexp_up 4096x3072"},
        {3072, 12288, "fp4 dense_down 3072x12288"},
        {3072, 9216, "fp4 gdp_k 3072x9216"},
    };
    std::uint32_t seed = 1234;
    for (const ShapeCase& c : kSmall) {
      RunSingle(GgmlType::kQ8_0, c.rows, c.cols, seed++, c.name);
    }
    for (const ModelCase& c : kModel) {
      RunSingle(GgmlType::kQ8_0, c.rows, c.cols, seed++, c.name);
    }
    for (const Fp4Case& c : kFp4) {
      RunSingle(GgmlType::kQ4_0_ROCMFP4_FAST, c.rows, c.cols, seed++, c.name);
    }

    // GDP input projections share x: attn_q, attn_k, attn_v, ssm_alpha,
    // ssm_beta, attn_gate.
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> gdp = {
        {3072, 3072}, {9216, 3072}, {4608, 3072},
        {24, 3072},   {72, 3072},   {1536, 3072}};
    RunFusedAgainstSeparate(GgmlType::kQ8_0, gdp, seed++, "q8 fused gdp6",
                            true);
    RunFusedAgainstSeparate(GgmlType::kQ4_0_ROCMFP4_FAST, gdp, seed++,
                            "fp4 fused gdp6", true);

    // DSA input projections share x: attn_q, attn_k, attn_v, indexer_attn_k.
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> dsa = {
        {4096, 3072}, {256, 3072}, {256, 3072}, {128, 3072}};
    RunFusedAgainstSeparate(GgmlType::kQ8_0, dsa, seed++, "q8 fused dsa4",
                            false);
    RunFusedAgainstSeparate(GgmlType::kQ4_0_ROCMFP4_FAST, dsa, seed++,
                            "fp4 fused dsa4", false);

    // MoE: latent_down (on the router/state vector) and up_shexp (on hidden)
    // have different inputs.
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> moe = {
        {768, 3072}, {4096, 3072}};
    RunFusedAgainstSeparate(GgmlType::kQ8_0, moe, seed++, "q8 fused moe2",
                            true);
    RunFusedAgainstSeparate(GgmlType::kQ4_0_ROCMFP4_FAST, moe, seed++,
                            "fp4 fused moe2", true);

    CheckVerifyMRefused(GgmlType::kQ8_0);
    CheckVerifyMRefused(GgmlType::kQ4_0_ROCMFP4_FAST);
    for (std::uint32_t tokens = 2; tokens <= 8; ++tokens) {
      RunVerifyAgainstSeparate(GgmlType::kQ8_0, 3072, 3072, tokens, seed++,
                               "q8 verify 3072x3072");
      RunVerifyAgainstSeparate(GgmlType::kQ4_0_ROCMFP4_FAST, 3072, 3072, tokens,
                               seed++, "fp4 verify 3072x3072");
    }
    // LanesPerRow picks 8 and 16 lanes on these widths (40 and 48 blocks).
    RunVerifyAgainstSeparate(GgmlType::kQ8_0, 24, 1280, 5, seed++,
                             "q8 verify 24x1280");
    RunVerifyAgainstSeparate(GgmlType::kQ4_0_ROCMFP4_FAST, 24, 1536, 7, seed++,
                             "fp4 verify 24x1536");

    std::printf("PASS nemochonk.gemv_kernels\n");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL nemochonk.gemv_kernels: %s\n", error.what());
    return 1;
  }
  return 0;
}
