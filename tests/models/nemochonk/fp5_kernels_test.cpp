// The 5.25-bit dense matrices (file type 141) in the projection paths: the
// new GEMV kernels against a host reference in double, the Q8_0 kernels fed
// with the same weight values, the group launches of the six input
// projections, and the dense FP5 GEMM of the prompt path.
//
// A ROCmFP5 weight is (2 u - 31) times the block scale, and every block
// scale is a half float, so the same weights in a Q8_0 block carry the same
// numbers: the two kernels must agree on them.
//
// The tolerance is relative to the row's absolute sum, the sum of the
// magnitudes of the terms of the row: a row's value is a sum that cancels,
// so its own maximum says little about the rounding of the sum. The rule is
// the one the core dense FP5 GEMM test uses.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/models/nemochonk/kernels/rocm/gemv.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

namespace rocm = superroc::models::nemochonk::rocm;
using superroc::core::GgmlType;

namespace {

constexpr std::size_t kBlockElems = 32;
constexpr std::size_t kFp5BlockBytes =
    static_cast<std::size_t>(superroc::core::kFp5BlockBytes);
constexpr std::size_t kQ8BlockBytes = 34;
constexpr std::size_t kFp4BlockBytes = 17;
// The reply tolerance: 2e-6 of the row's absolute sum.
constexpr double kTol = 2e-6;
// The prompt tolerance: 3e-4 of the row's absolute sum.
constexpr double kPromptTol = 3e-4;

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

/// One weight matrix in the 21-byte blocks of ROCmFP5 and its Q8_0 twin: the
/// same levels and the same scale (every ROCmFP5 scale is a half float), so
/// the two kernels read the same numbers.
struct Fp5Weights {
  std::uint64_t rows{0};
  std::uint64_t cols{0};
  std::vector<std::uint8_t> fp5;
  std::vector<std::uint8_t> q8;
};

/// The half float of a scale: every ROCmFP5 scale is one.
std::uint16_t HalfOf(float value) {
  __half half = __float2half(value);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

Fp5Weights MakeFp5Weights(std::uint64_t rows, std::uint64_t cols,
                          std::uint32_t seed) {
  if ((cols % kBlockElems) != 0) {
    throw std::runtime_error("test shape cols not a multiple of 32");
  }
  std::mt19937 rng(seed);
  const std::size_t nb = static_cast<std::size_t>(cols / kBlockElems);
  Fp5Weights w;
  w.rows = rows;
  w.cols = cols;
  w.fp5.assign(static_cast<std::size_t>(rows) * nb * kFp5BlockBytes, 0);
  w.q8.assign(static_cast<std::size_t>(rows) * nb * kQ8BlockBytes, 0);
  for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t level[kBlockElems];
      for (std::size_t i = 0; i < kBlockElems; ++i) {
        level[i] = static_cast<std::uint8_t>(rng() % 32);
      }
      // Every scale byte up to 126 names a half float; the byte above names
      // a zero scale.
      const std::uint8_t e =
          (rng() % 32 == 0) ? 127 : static_cast<std::uint8_t>(rng() % 127);
      std::uint8_t* blk = w.fp5.data() + (r * nb + b) * kFp5BlockBytes;
      for (std::size_t j = 0; j < 16; ++j) {
        blk[j] = static_cast<std::uint8_t>((level[j] & 0x0FU) |
                                           ((level[j + 16] & 0x0FU) << 4U));
      }
      std::uint32_t high = 0;
      for (std::size_t i = 0; i < kBlockElems; ++i) {
        high |= static_cast<std::uint32_t>((level[i] >> 4U) & 1U) << i;
      }
      std::memcpy(blk + 16, &high, 4);
      blk[20] = e;
      // The twin: the same scale as a half and the same codes.
      std::uint8_t* q = w.q8.data() + (r * nb + b) * kQ8BlockBytes;
      const std::uint16_t half = HalfOf(superroc::core::Fp5ScaleOf(e));
      std::memcpy(q, &half, sizeof(half));
      for (std::size_t i = 0; i < kBlockElems; ++i) {
        q[2 + i] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(2 * static_cast<int>(level[i]) - 31));
      }
    }
  }
  return w;
}

/// The 4-bit blocks of the same shapes, for the timing table.
std::vector<std::uint8_t> MakeFp4Weights(std::uint64_t rows, std::uint64_t cols,
                                         std::uint32_t seed) {
  std::mt19937 rng(seed);
  const std::size_t nb = static_cast<std::size_t>(cols / kBlockElems);
  std::vector<std::uint8_t> bytes(
      static_cast<std::size_t>(rows) * nb * kFp4BlockBytes, 0);
  for (std::size_t i = 0; i < bytes.size(); i += kFp4BlockBytes) {
    for (std::size_t j = 0; j < 16; ++j) {
      bytes[i + j] = static_cast<std::uint8_t>(rng() & 0xFFU);
    }
    bytes[i + 16] = static_cast<std::uint8_t>(rng() % 127U);
  }
  return bytes;
}

/// The 8-bit blocks of the same shapes, for the timing table.
std::vector<std::uint8_t> MakeQ8Weights(std::uint64_t rows, std::uint64_t cols,
                                        std::uint32_t seed) {
  std::mt19937 rng(seed);
  const std::size_t nb = static_cast<std::size_t>(cols / kBlockElems);
  std::vector<std::uint8_t> bytes(
      static_cast<std::size_t>(rows) * nb * kQ8BlockBytes, 0);
  for (std::size_t i = 0; i < bytes.size(); i += kQ8BlockBytes) {
    bytes[i] = 0x00;
    bytes[i + 1] = 0x38;  // the half 0.5
    for (std::size_t j = 0; j < kBlockElems; ++j) {
      bytes[i + 2 + j] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(static_cast<int>(rng() % 63U) - 31));
    }
  }
  return bytes;
}

/// Normal activation rows.
std::vector<float> MakeActivations(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> x(count);
  for (float& v : x) {
    v = static_cast<float>(normal(rng));
  }
  return x;
}

/// The host reference in double: row r of the matrix times every token row
/// of the activations, with the sum of the magnitudes of the terms of the
/// row beside it.
struct Reference {
  std::vector<double> value;
  std::vector<double> scale;
};

Reference MakeReference(const Fp5Weights& w, const std::vector<float>& xm,
                        unsigned tokens) {
  const std::size_t nb = static_cast<std::size_t>(w.cols / kBlockElems);
  const std::size_t rows = static_cast<std::size_t>(w.rows);
  Reference ref;
  ref.value.assign(static_cast<std::size_t>(tokens) * rows, 0.0);
  ref.scale.assign(static_cast<std::size_t>(tokens) * rows, 0.0);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* blk = w.fp5.data() + (r * nb + b) * kFp5BlockBytes;
      const double scale = superroc::core::Fp5ScaleOf(blk[20]);
      int codes[kBlockElems];
      for (std::size_t i = 0; i < kBlockElems; ++i) {
        codes[i] = superroc::core::Fp5CodeAt(blk, static_cast<int>(i));
      }
      for (unsigned t = 0; t < tokens; ++t) {
        const float* xb =
            xm.data() + static_cast<std::size_t>(t) * w.cols + b * kBlockElems;
        double dot = 0.0;
        double mag = 0.0;
        for (std::size_t i = 0; i < kBlockElems; ++i) {
          const double term =
              static_cast<double>(codes[i]) * static_cast<double>(xb[i]);
          dot += term;
          mag += std::abs(term);
        }
        const std::size_t at = static_cast<std::size_t>(t) * rows + r;
        ref.value[at] += scale * dot;
        ref.scale[at] += scale * mag;
      }
    }
  }
  return ref;
}

/// The largest deviation of the output from the reference, relative to the
/// absolute sum of the terms of the compared row.
double WorstError(const std::vector<float>& got, const Reference& ref) {
  if (got.size() != ref.value.size()) {
    throw std::runtime_error("output size mismatch");
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.value.size(); ++i) {
    const double unit = ref.scale[i] > 1e-30 ? ref.scale[i] : 1e-30;
    worst = std::max(
        worst,
        OrInf(std::abs(static_cast<double>(got[i]) - ref.value[i]) / unit));
  }
  return worst;
}

/// The largest deviation of the output from another output, on the scale of
/// the row.
double WorstDifference(const std::vector<float>& got,
                       const std::vector<float>& want, const Reference& ref) {
  if (got.size() != want.size() || got.size() != ref.value.size()) {
    throw std::runtime_error("output size mismatch");
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.value.size(); ++i) {
    const double unit = ref.scale[i] > 1e-30 ? ref.scale[i] : 1e-30;
    worst = std::max(worst, OrInf(std::abs(static_cast<double>(got[i]) -
                                           static_cast<double>(want[i])) /
                                  unit));
  }
  return worst;
}

void CheckTolerance(const std::vector<float>& got, const Reference& ref,
                    double tol, const std::string& label) {
  const double worst = WorstError(got, ref);
  if (!(worst <= tol)) {
    throw std::runtime_error(label + ": worst relative error " +
                             std::to_string(worst) + " > " +
                             std::to_string(tol));
  }
  std::printf("ok %-44s worst_rel=%.3e\n", label.c_str(), worst);
}

/// One matrix on the device: its weights, its output and the launch record.
struct DeviceMatrix {
  Fp5Weights host;
  std::unique_ptr<HipBuffer<std::uint8_t>> weights;
  std::unique_ptr<HipBuffer<float>> y;
  rocm::NcGemvMatrix mat{};
};

/// The single-token launch of one matrix over one activation row.
std::vector<float> SingleLaunch(const std::uint8_t* weights,
                                const std::vector<float>& xm, unsigned token,
                                GgmlType type, std::uint64_t rows,
                                std::uint64_t cols) {
  HipBuffer<float> x(cols);
  x.Upload(std::vector<float>(
      xm.begin() + static_cast<std::ptrdiff_t>(token) * cols,
      xm.begin() + static_cast<std::ptrdiff_t>(token + 1) * cols));
  HipBuffer<float> y(static_cast<std::size_t>(rows));
  rocm::NcGemvMatrix mat{};
  mat.weights = weights;
  mat.x = x.get();
  mat.y = y.get();
  mat.rows = rows;
  mat.cols = cols;
  mat.type = type;
  if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
    throw std::runtime_error("the single-token launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  return y.Download();
}

/// One matrix over one activation row: the new kernel against the reference
/// and against the Q8_0 kernel fed with the same weights.
void RunSingle(const Fp5Weights& w, const std::vector<float>& x,
               const Reference& ref, const std::string& label) {
  HipBuffer<std::uint8_t> fp5(w.fp5.size());
  HipBuffer<std::uint8_t> q8(w.q8.size());
  HipBuffer<float> xs(x.size());
  HipBuffer<float> y(static_cast<std::size_t>(w.rows));
  fp5.Upload(w.fp5);
  q8.Upload(w.q8);
  xs.Upload(x);
  rocm::NcGemvMatrix mat{};
  mat.weights = fp5.get();
  mat.x = xs.get();
  mat.y = y.get();
  mat.rows = w.rows;
  mat.cols = w.cols;
  mat.type = GgmlType::kQ5_0_ROCMFP5;
  if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
    throw std::runtime_error(label + ": the launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  const std::vector<float> got = y.Download();
  CheckTolerance(got, ref, kTol, label + " fp5");

  // The same weights in a Q8_0 block: the same numbers, the same answer.
  HipBuffer<float> yq8(static_cast<std::size_t>(w.rows));
  mat.weights = q8.get();
  mat.y = yq8.get();
  mat.type = GgmlType::kQ8_0;
  if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
    throw std::runtime_error(label + ": the Q8_0 launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  const std::vector<float> twin = yq8.Download();
  CheckTolerance(twin, ref, kTol, label + " q8 twin");
  const double difference = WorstDifference(got, twin, ref);
  if (!(difference <= kTol)) {
    throw std::runtime_error(label + ": fp5 and q8 differ by " +
                             std::to_string(difference));
  }
  std::printf("ok %-44s fp5_vs_q8=%.3e\n", (label + " fp5 vs q8").c_str(),
              difference);
}

/// The multi-row launch against the single-token launch, bit for bit, and
/// against the reference.
void RunVerify(const Fp5Weights& w, const std::vector<float>& xm,
               unsigned tokens, const std::string& label) {
  const std::uint64_t rows = w.rows;
  const std::uint64_t cols = w.cols;
  const Reference ref = MakeReference(w, xm, tokens);
  HipBuffer<std::uint8_t> fp5(w.fp5.size());
  HipBuffer<float> xs(xm.size());
  HipBuffer<float> y(static_cast<std::size_t>(tokens) *
                     static_cast<std::size_t>(rows));
  fp5.Upload(w.fp5);
  xs.Upload(xm);
  if (!rocm::NcGemvVerifyM(fp5.get(), GgmlType::kQ5_0_ROCMFP5, xs.get(),
                           y.get(), rows, cols, tokens, nullptr)) {
    throw std::runtime_error(label + ": the verify launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  const std::vector<float> multi = y.Download();
  for (unsigned t = 0; t < tokens; ++t) {
    const std::vector<float> single =
        SingleLaunch(fp5.get(), xm, t, GgmlType::kQ5_0_ROCMFP5, rows, cols);
    const float* multi_row = multi.data() + static_cast<std::size_t>(t) * rows;
    if (std::memcmp(multi_row, single.data(), single.size() * sizeof(float)) !=
        0) {
      throw std::runtime_error(label + ": token " + std::to_string(t) +
                               " is not the single-token kernel's answer");
    }
  }
  CheckTolerance(multi, ref, kTol, label);
}

/// The group of six input projections and the two input groups: the group
/// launch against the single-token launches, bit for bit.
void RunGroup(const std::vector<std::uint64_t>& rows, unsigned tokens,
              std::uint32_t seed, const std::string& label) {
  constexpr std::uint64_t cols = 3072;
  const std::size_t count = rows.size();
  std::vector<float> xm(static_cast<std::size_t>(tokens) * cols);
  const std::vector<float> one = MakeActivations(cols, seed);
  for (unsigned t = 0; t < tokens; ++t) {
    std::copy(one.begin(), one.end(),
              xm.begin() + static_cast<std::ptrdiff_t>(t) * cols);
  }
  HipBuffer<float> xs(xm.size());
  xs.Upload(xm);
  std::vector<DeviceMatrix> mats;
  mats.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    DeviceMatrix m;
    m.host =
        MakeFp5Weights(rows[i], cols, seed + static_cast<std::uint32_t>(i));
    m.weights = std::make_unique<HipBuffer<std::uint8_t>>(m.host.fp5.size());
    m.weights->Upload(m.host.fp5);
    m.y = std::make_unique<HipBuffer<float>>(static_cast<std::size_t>(tokens) *
                                             rows[i]);
    m.mat.weights = m.weights->get();
    m.mat.x = xs.get();
    m.mat.y = m.y->get();
    m.mat.rows = rows[i];
    m.mat.cols = cols;
    m.mat.type = GgmlType::kQ5_0_ROCMFP5;
    mats.push_back(std::move(m));
  }
  bool launched = false;
  if (count == 6) {
    rocm::NcGemvMatrix six[6]{};
    for (std::size_t i = 0; i < count; ++i) {
      six[i] = mats[i].mat;
    }
    launched = rocm::GdpVerifyGroup(six, tokens, nullptr);
  } else {
    std::vector<rocm::NcGemvMatrix> group(count);
    for (std::size_t i = 0; i < count; ++i) {
      group[i] = mats[i].mat;
    }
    launched = rocm::VerifyInputGroup(
        group.data(), static_cast<unsigned>(count), tokens, nullptr);
  }
  if (!launched) {
    throw std::runtime_error(label + ": the group launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  for (std::size_t i = 0; i < count; ++i) {
    const std::vector<float> group_out = mats[i].y->Download();
    const Reference ref = MakeReference(mats[i].host, xm, tokens);
    for (unsigned t = 0; t < tokens; ++t) {
      const std::vector<float> single =
          SingleLaunch(mats[i].weights->get(), xm, t, GgmlType::kQ5_0_ROCMFP5,
                       rows[i], cols);
      const float* group_row =
          group_out.data() + static_cast<std::size_t>(t) * rows[i];
      if (std::memcmp(group_row, single.data(),
                      single.size() * sizeof(float)) != 0) {
        throw std::runtime_error(label + ": matrix " + std::to_string(i) +
                                 " token " + std::to_string(t) +
                                 " is not the single-token kernel's answer");
      }
    }
    CheckTolerance(group_out, ref, kTol,
                   label + " matrix " + std::to_string(i));
  }
}

/// A group that mixes the 4-bit and the 5.25-bit matrices has no group
/// kernel: it must be refused.
void CheckMixedGroupRefused() {
  constexpr std::uint64_t cols = 3072;
  const std::uint64_t rows[6] = {3072, 9216, 4608, 24, 72, 1536};
  const Fp5Weights w = MakeFp5Weights(24, cols, 7U);
  const std::vector<std::uint8_t> fp4 = MakeFp4Weights(24, cols, 8U);
  HipBuffer<std::uint8_t> five(w.fp5.size());
  HipBuffer<std::uint8_t> four(fp4.size());
  HipBuffer<float> xs(cols);
  HipBuffer<float> ys(24);
  five.Upload(w.fp5);
  four.Upload(fp4);
  rocm::NcGemvMatrix mats[6]{};
  for (unsigned i = 0; i < 6; ++i) {
    mats[i].weights = five.get();
    mats[i].x = xs.get();
    mats[i].y = ys.get();
    mats[i].rows = rows[i];
    mats[i].cols = cols;
    mats[i].type = GgmlType::kQ5_0_ROCMFP5;
  }
  mats[5].weights = four.get();
  mats[5].type = GgmlType::kQ4_0_ROCMFP4_FAST;
  if (rocm::GdpVerifyGroup(mats, 2, nullptr)) {
    throw std::runtime_error("a mixed group was accepted");
  }
  // The input group refuses a mix as well.
  rocm::NcGemvMatrix pair[2]{};
  pair[0] = mats[0];
  pair[1] = mats[5];
  pair[0].rows = 768;
  pair[1].rows = 4096;
  if (rocm::VerifyInputGroup(pair, 2, 2, nullptr)) {
    throw std::runtime_error("a mixed input group was accepted");
  }
  std::printf("ok %-44s\n", "fp5 mixed groups refused");
}

/// The dense FP5 GEMM of the prompt path over the engine's shapes.
void RunDenseGemm(std::uint64_t rows, std::uint64_t cols, unsigned batch,
                  std::uint32_t seed, const std::string& label) {
  const Fp5Weights w = MakeFp5Weights(rows, cols, seed);
  std::vector<float> xf =
      MakeActivations(static_cast<std::size_t>(batch) * cols, seed + 1U);
  std::vector<__half> xh(xf.size());
  for (std::size_t i = 0; i < xf.size(); ++i) {
    xh[i] = __float2half(xf[i]);
  }
  // The reference reads the half values the kernel reads.
  for (std::size_t i = 0; i < xf.size(); ++i) {
    xf[i] = __half2float(xh[i]);
  }
  const Reference ref = MakeReference(w, xf, batch);
  HipBuffer<__half> x(xh.size());
  HipBuffer<float> y(static_cast<std::size_t>(batch) * rows);
  x.Upload(xh);
  // The kernel reads device memory: a host pointer here faults the GPU.
  HipBuffer<std::uint8_t> weights(w.fp5.size());
  weights.Upload(w.fp5);
  if (!superroc::core::Fp5DenseGemm(weights.get(), x.get(), y.get(), nullptr,
                                    batch, rows, cols, 0, 1U, nullptr)) {
    throw std::runtime_error(label + ": the dense FP5 GEMM returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  CheckTolerance(y.Download(), ref, kPromptTol, label);
}

/// One flipped weight byte must move the answer out of the tolerance.
void RunFlippedByte(std::uint32_t seed) {
  constexpr std::uint64_t rows = 24;
  constexpr std::uint64_t cols = 3072;
  Fp5Weights w = MakeFp5Weights(rows, cols, seed);
  std::vector<float> x = MakeActivations(cols, seed + 1U);
  // A block with a scale, so that a flipped nibble changes the number.
  std::size_t block = 0;
  while (block < w.fp5.size() / kFp5BlockBytes &&
         superroc::core::Fp5ScaleOf(w.fp5[block * kFp5BlockBytes + 20]) ==
             0.0F) {
    ++block;
  }
  if (block >= w.fp5.size() / kFp5BlockBytes) {
    throw std::runtime_error("no block with a scale to flip");
  }
  // The first element of that block carries the flipped weight, so its
  // activation stands out of the row.
  x[block * kBlockElems] = 1000.0F;
  const Reference ref = MakeReference(w, x, 1);
  w.fp5[block * kFp5BlockBytes] ^= 0x01U;
  HipBuffer<std::uint8_t> fp5(w.fp5.size());
  HipBuffer<float> xs(x.size());
  HipBuffer<float> y(static_cast<std::size_t>(rows));
  fp5.Upload(w.fp5);
  xs.Upload(x);
  rocm::NcGemvMatrix mat{};
  mat.weights = fp5.get();
  mat.x = xs.get();
  mat.y = y.get();
  mat.rows = rows;
  mat.cols = cols;
  mat.type = GgmlType::kQ5_0_ROCMFP5;
  if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
    throw std::runtime_error("the flipped-byte launch returned false");
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  const std::vector<float> got = y.Download();
  const double worst = WorstError(got, ref);
  if (!(worst > kTol)) {
    throw std::runtime_error("a flipped weight byte did not move the answer");
  }
  std::printf("ok %-44s worst_rel=%.3e\n", "fp5 flipped weight byte", worst);
}

/// The median of the run times.
double Median(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

/// The median of 21 runs of one launch.
double TimeLaunch(const std::function<void()>& launch) {
  constexpr int kRuns = 21;
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  hipEvent_t start = nullptr;
  hipEvent_t end = nullptr;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&end), "hipEventCreate");
  std::vector<double> times;
  for (int i = 0; i < kRuns; ++i) {
    CheckHip(hipEventRecord(start), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(end), "hipEventRecord");
    CheckHip(hipEventSynchronize(end), "hipEventSynchronize");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, start, end), "hipEventElapsedTime");
    times.push_back(static_cast<double>(ms));
  }
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(end), "hipEventDestroy");
  return Median(times);
}

/// The timing table: the 4-bit, the 5.25-bit and the 8-bit matrices over the
/// group of six and the single 3072 -> 9216 matrix, for one, two and four
/// token rows, and one matrix four times as large, which no cache of the box
/// holds.
void RunTimings(std::uint32_t seed) {
  constexpr std::uint64_t cols = 3072;
  const std::uint64_t gdp_rows[6] = {3072, 9216, 4608, 24, 72, 1536};
  constexpr std::uint64_t single_rows = 9216;
  constexpr std::uint64_t single_cols = 3072;
  for (const int format : {101, 141, 8}) {
    const GgmlType type = static_cast<GgmlType>(format);
    const std::size_t block_bytes =
        format == 141 ? kFp5BlockBytes
                      : (format == 101 ? kFp4BlockBytes : kQ8BlockBytes);
    // The group of six.
    std::vector<std::uint8_t> weights;
    for (unsigned i = 0; i < 6; ++i) {
      if (format == 141) {
        const Fp5Weights w = MakeFp5Weights(gdp_rows[i], cols, seed + i);
        weights.insert(weights.end(), w.fp5.begin(), w.fp5.end());
      } else if (format == 101) {
        const std::vector<std::uint8_t> w =
            MakeFp4Weights(gdp_rows[i], cols, seed + i);
        weights.insert(weights.end(), w.begin(), w.end());
      } else {
        const std::vector<std::uint8_t> w =
            MakeQ8Weights(gdp_rows[i], cols, seed + i);
        weights.insert(weights.end(), w.begin(), w.end());
      }
    }
    // The single 3072 -> 9216 matrix.
    std::vector<std::uint8_t> single;
    if (format == 141) {
      single = MakeFp5Weights(single_rows, single_cols, seed).fp5;
    } else if (format == 101) {
      single = MakeFp4Weights(single_rows, single_cols, seed);
    } else {
      single = MakeQ8Weights(single_rows, single_cols, seed);
    }
    HipBuffer<std::uint8_t> wb(weights.size());
    HipBuffer<std::uint8_t> sb(single.size());
    wb.Upload(weights);
    sb.Upload(single);
    for (const unsigned tokens : {1U, 2U, 4U}) {
      std::vector<float> xm =
          MakeActivations(static_cast<std::size_t>(tokens) * cols, seed + 11U);
      HipBuffer<float> xs(xm.size());
      xs.Upload(xm);
      std::vector<rocm::NcGemvMatrix> mats(6);
      std::vector<std::unique_ptr<HipBuffer<float>>> ys;
      std::size_t offset = 0;
      for (unsigned i = 0; i < 6; ++i) {
        ys.push_back(std::make_unique<HipBuffer<float>>(
            static_cast<std::size_t>(tokens) * gdp_rows[i]));
        mats[i].weights = wb.get() + offset;
        mats[i].x = xs.get();
        mats[i].y = ys.back()->get();
        mats[i].rows = gdp_rows[i];
        mats[i].cols = cols;
        mats[i].type = type;
        offset += static_cast<std::size_t>(gdp_rows[i]) * (cols / kBlockElems) *
                  block_bytes;
      }
      double group_ms = 0.0;
      if (tokens == 1) {
        group_ms = TimeLaunch([&]() {
          if (!rocm::NcGemvLaunch(mats.data(), 6, nullptr)) {
            throw std::runtime_error("the fused launch returned false");
          }
        });
      } else if (format == 8) {
        // The 8-bit matrices have no group kernel: six launches, one per
        // matrix, read the same bytes.
        group_ms = TimeLaunch([&]() {
          for (unsigned i = 0; i < 6; ++i) {
            if (!rocm::NcGemvVerifyM(mats[i].weights, type, xs.get(),
                                     ys[i]->get(), mats[i].rows, cols, tokens,
                                     nullptr)) {
              throw std::runtime_error("the verify launch returned false");
            }
          }
        });
      } else {
        group_ms = TimeLaunch([&]() {
          rocm::NcGemvMatrix six[6]{};
          for (unsigned i = 0; i < 6; ++i) {
            six[i] = mats[i];
          }
          if (!rocm::GdpVerifyGroup(six, tokens, nullptr)) {
            throw std::runtime_error("the group launch returned false");
          }
        });
      }
      double group_bytes = 0.0;
      for (unsigned i = 0; i < 6; ++i) {
        group_bytes += static_cast<double>(gdp_rows[i]) * (cols / kBlockElems) *
                       static_cast<double>(block_bytes);
      }
      std::printf("TIME format=%3d rows=%u group6   ms=%.6f GB/s=%.1f\n",
                  format, tokens, group_ms, group_bytes / group_ms / 1e6);
      HipBuffer<float> sy(static_cast<std::size_t>(tokens) * single_rows);
      const double single_ms = TimeLaunch([&]() {
        if (tokens == 1) {
          rocm::NcGemvMatrix mat{};
          mat.weights = sb.get();
          mat.x = xs.get();
          mat.y = sy.get();
          mat.rows = single_rows;
          mat.cols = single_cols;
          mat.type = type;
          if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
            throw std::runtime_error("the single launch returned false");
          }
        } else if (!rocm::NcGemvVerifyM(sb.get(), type, xs.get(), sy.get(),
                                        single_rows, single_cols, tokens,
                                        nullptr)) {
          throw std::runtime_error("the verify launch returned false");
        }
      });
      const double single_bytes = static_cast<double>(single_rows) *
                                  (single_cols / kBlockElems) *
                                  static_cast<double>(block_bytes);
      std::printf("TIME format=%3d rows=%u single   ms=%.6f GB/s=%.1f\n",
                  format, tokens, single_ms, single_bytes / single_ms / 1e6);
    }
    // A matrix past any cache: the bytes read, not the cache, decide the
    // time. The shapes above are small enough to stay in the L2 of the box.
    const std::uint64_t big_rows = single_rows * 4;
    std::vector<std::uint8_t> big;
    if (format == 141) {
      big = MakeFp5Weights(big_rows, single_cols, seed).fp5;
    } else if (format == 101) {
      big = MakeFp4Weights(big_rows, single_cols, seed);
    } else {
      big = MakeQ8Weights(big_rows, single_cols, seed);
    }
    HipBuffer<std::uint8_t> bb(big.size());
    HipBuffer<float> by(static_cast<std::size_t>(big_rows));
    bb.Upload(big);
    const std::vector<float> bx = MakeActivations(single_cols, seed + 11U);
    HipBuffer<float> bxdev(bx.size());
    bxdev.Upload(bx);
    const double big_ms = TimeLaunch([&]() {
      rocm::NcGemvMatrix mat{};
      mat.weights = bb.get();
      mat.x = bxdev.get();
      mat.y = by.get();
      mat.rows = big_rows;
      mat.cols = single_cols;
      mat.type = type;
      if (!rocm::NcGemvLaunch(&mat, 1, nullptr)) {
        throw std::runtime_error("the big launch returned false");
      }
    });
    std::printf("TIME format=%3d rows=1 big      ms=%.6f GB/s=%.1f\n", format,
                big_ms, static_cast<double>(big.size()) / big_ms / 1e6);
  }
}

/// The kernels read the 5.25-bit matrices: the launcher must say so.
void CheckSupported() {
  if (!rocm::NcGemvSupported(GgmlType::kQ5_0_ROCMFP5, 3072, 3072) ||
      !rocm::NcGemvSupported(GgmlType::kQ5_0_ROCMFP5, 1, 32)) {
    throw std::runtime_error("NcGemvSupported rejected the 5.25-bit type");
  }
  if (rocm::NcGemvSupported(GgmlType::kQ5_0_ROCMFP5, 24, 48) ||
      rocm::NcGemvSupported(GgmlType::kQ5_0_ROCMFP5, 0, 32)) {
    throw std::runtime_error("NcGemvSupported accepted an invalid shape");
  }
  std::printf("ok %-44s\n", "fp5 supported checks");
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  try {
    CheckSupported();
    // The four projection shapes of the model, as (cols -> rows).
    const struct ShapeCase {
      std::uint64_t rows;
      std::uint64_t cols;
      const char* name;
    } kShapes[] = {
        {9216, 3072, "fp5 9216x3072"},
        {3072, 768, "fp5 3072x768"},
        {3072, 12288, "fp5 3072x12288"},
        {24, 3072, "fp5 24x3072"},
    };
    std::uint32_t seed = 4321;
    for (const ShapeCase& c : kShapes) {
      const Fp5Weights w = MakeFp5Weights(c.rows, c.cols, seed++);
      const std::vector<float> x = MakeActivations(c.cols, seed++);
      const Reference ref = MakeReference(w, x, 1);
      RunSingle(w, x, ref, c.name);
      // One to eight token rows: the multi-row launch must be the single-token
      // launch, bit for bit, on every row.
      for (unsigned tokens = 2; tokens <= 8; ++tokens) {
        std::vector<float> xm(static_cast<std::size_t>(tokens) * c.cols);
        for (unsigned t = 0; t < tokens; ++t) {
          std::copy(x.begin(), x.end(),
                    xm.begin() + static_cast<std::ptrdiff_t>(t) * c.cols);
        }
        RunVerify(w, xm, tokens,
                  std::string(c.name) + " rows=" + std::to_string(tokens));
      }
    }
    // The group of six input projections and the two input groups.
    for (const unsigned tokens : {2U, 3U, 4U}) {
      RunGroup({3072, 9216, 4608, 24, 72, 1536}, tokens, seed++,
               "fp5 gdp6 rows=" + std::to_string(tokens));
      RunGroup({4096, 256, 256, 128}, tokens, seed++,
               "fp5 dsa4 rows=" + std::to_string(tokens));
      RunGroup({768, 4096}, tokens, seed++,
               "fp5 shared2 rows=" + std::to_string(tokens));
    }
    CheckMixedGroupRefused();
    // The dense FP5 GEMM of the prompt path.
    for (const ShapeCase& c : kShapes) {
      for (const unsigned batch : {9U, 64U, 600U}) {
        RunDenseGemm(c.rows, c.cols, batch, seed++,
                     std::string("fp5 dense ") + c.name +
                         " batch=" + std::to_string(batch));
      }
    }
    RunFlippedByte(seed++);
    RunTimings(seed++);
    std::printf("PASS nemochonk.fp5_kernels\n");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL nemochonk.fp5_kernels: %s\n", error.what());
    return 1;
  }
  return 0;
}
