// The launches of the reply step that stand for several (LaunchGemvParts,
// LaunchSwiGluFfn, LaunchResidualNorm) must give the bytes of the launches
// they replace. The references are single launches that none of the three uses:
// one matrix in pieces of at most 8,192 rows (taller ones run in another form),
// LaunchBatchedSwiGLUActivation, LaunchRMSNorm, LaunchBatchedRMSNorm and
// LaunchResidualAdd. Exit 0 pass, 1 fail.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::cerr << "FAIL step_fuse_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/step_fuse.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

namespace {

using superroc::core::GgmlType;
namespace hip = superroc::hip;

constexpr std::size_t kGuard = 4096;
constexpr unsigned char kFill = 0xA5;
int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << '\n';
  failures += ok ? 0 : 1;
}

void Hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::cerr << "FAIL " << what << ": " << hipGetErrorString(err) << '\n';
    std::exit(1);
  }
}

std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
std::uint32_t Next() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<std::uint32_t>(rng >> 33);
}
float NextFloat(float scale) {
  return scale * ((static_cast<float>(Next() & 0xFFFFU) / 32768.0F) - 1.0F);
}

/// Device memory with a filled guard behind it.
class Buffer {
public:
  explicit Buffer(std::size_t bytes) : bytes_(bytes) {
    Hip(hipMalloc(&p_, bytes + kGuard), "malloc");
    Hip(hipMemset(p_, kFill, bytes + kGuard), "memset");
    // Streams of their own do not wait for a fill.
    Hip(hipDeviceSynchronize(), "the fill");
  }
  explicit Buffer(const std::vector<float>& host)
      : Buffer(host.size() * sizeof(float)) {
    Hip(hipMemcpy(p_, host.data(), bytes_, hipMemcpyHostToDevice), "copy");
  }
  explicit Buffer(const std::vector<std::uint8_t>& host) : Buffer(host.size()) {
    Hip(hipMemcpy(p_, host.data(), bytes_, hipMemcpyHostToDevice), "copy");
  }
  ~Buffer() { (void)hipFree(p_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  float* f() const { return static_cast<float*>(p_); }
  void* p() const { return p_; }

  std::vector<std::uint8_t> Read() const {
    std::vector<std::uint8_t> host(bytes_ + kGuard);
    Hip(hipMemcpy(host.data(), p_, host.size(), hipMemcpyDeviceToHost), "read");
    for (std::size_t i = bytes_; i < host.size(); ++i) {
      if (host[i] != kFill) {
        std::cerr << "FAIL write behind a buffer at +" << i - bytes_ << '\n';
        std::exit(1);
      }
    }
    host.resize(bytes_);
    return host;
  }

private:
  void* p_ = nullptr;
  std::size_t bytes_;
};

/// Equal bytes, every value finite and some of them not zero.
bool SameFloats(const Buffer& a, const Buffer& b) {
  const auto x = a.Read();
  const auto y = b.Read();
  std::size_t used = 0;
  for (std::size_t i = 0; i + sizeof(float) <= x.size(); i += sizeof(float)) {
    float v = 0.0F;
    std::memcpy(&v, x.data() + i, sizeof(v));
    if (!std::isfinite(v)) {
      return false;
    }
    used += v != 0.0F ? 1 : 0;
  }
  return x == y && used * 2 > x.size() / sizeof(float);
}

std::vector<float> Floats(std::size_t n, float scale, float offset = 0.0F) {
  std::vector<float> v(n);
  for (float& x : v) {
    x = offset + NextFloat(scale);
  }
  return v;
}

/// `rows` rows of `cols` values: any codes, scale bytes from the middle of the
/// range, so that every product is finite and not zero.
std::vector<std::uint8_t> Matrix(int type, std::size_t rows, std::size_t cols) {
  const std::size_t bytes =
      superroc_fp4_row_bytes(type, static_cast<int>(cols));
  const std::size_t block = superroc_fp4_type_size(type);
  std::vector<std::uint8_t> out(rows * bytes);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<std::uint8_t>(i % block < 16 ? Next() & 0xFFU
                                                      : 0x18U + Next() % 0x31U);
  }
  return out;
}

/// One matrix, at most 8,192 rows to a launch.
void Product(const Buffer& w, GgmlType type, const float* x, float* y,
             std::size_t rows, std::size_t cols, hipStream_t stream) {
  const std::size_t bytes =
      superroc_fp4_row_bytes(hip::RocmFp4Qtype(type), static_cast<int>(cols));
  for (std::size_t r = 0; r < rows; r += 8192) {
    hip::LaunchGEMV(static_cast<const std::uint8_t*>(w.p()) + r * bytes, type,
                    x, y + r, std::min<std::size_t>(8192, rows - r), cols,
                    stream);
  }
}

void TestParts(GgmlType type, std::size_t cols, std::vector<std::size_t> rows,
               hipStream_t stream) {
  const Buffer x(Floats(cols, 2.0F));
  std::vector<std::unique_ptr<Buffer>> weights, one, all;
  std::vector<hip::GemvPart> parts;
  for (const std::size_t n : rows) {
    weights.push_back(
        std::make_unique<Buffer>(Matrix(hip::RocmFp4Qtype(type), n, cols)));
    one.push_back(std::make_unique<Buffer>(n * sizeof(float)));
    all.push_back(std::make_unique<Buffer>(n * sizeof(float)));
    parts.push_back({weights.back()->p(), type, all.back()->f(), n});
    Product(*weights.back(), type, x.f(), one.back()->f(), n, cols, stream);
    if (n > 8192) {
      const Buffer whole(n * sizeof(float));
      hip::LaunchGEMV(weights.back()->p(), type, x.f(), whole.f(), n, cols,
                      stream);
      Hip(hipStreamSynchronize(stream), "sync");
      Check(SameFloats(*one.back(), whole),
            "one launch of " + std::to_string(n) + " rows");
    }
  }
  bool ok = hip::LaunchGemvParts(parts, x.f(), cols,
                                 SUPERROC_FP4_Q8_SLOT_ATTN_NORM, stream);
  Hip(hipStreamSynchronize(stream), "sync");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    ok = ok && SameFloats(*one[i], *all[i]);
  }
  Check(ok, std::to_string(rows.size()) + " matrices of " +
                std::to_string(cols) + " columns in one launch");
}

void TestFfn(GgmlType type, std::size_t cols, std::size_t inner,
             hipStream_t stream) {
  const int qtype = hip::RocmFp4Qtype(type);
  const Buffer x(Floats(cols, 1.5F)), gate(Matrix(qtype, inner, cols)),
      up(Matrix(qtype, inner, cols)), down(Matrix(qtype, cols, inner));
  const Buffer mid(inner * sizeof(float)), want(cols * sizeof(float)),
      got(cols * sizeof(float)), g(inner * sizeof(float)),
      u(inner * sizeof(float));
  Product(gate, type, x.f(), g.f(), inner, cols, stream);
  Product(up, type, x.f(), u.f(), inner, cols, stream);
  hip::LaunchBatchedSwiGLUActivation(g.f(), u.f(), mid.f(), nullptr, inner,
                                     stream);
  Product(down, type, mid.f(), want.f(), cols, inner, stream);
  const bool ok = hip::LaunchSwiGluFfn(
      {gate.p(), type, nullptr, inner}, {up.p(), type, nullptr, inner},
      {down.p(), type, got.f(), cols}, x.f(), cols, stream);
  Hip(hipStreamSynchronize(stream), "sync");
  Check(ok && SameFloats(want, got),
        "feed-forward " + std::to_string(cols) + " x " + std::to_string(inner));
}

void TestResidualNorm(std::size_t dim, bool add_norm, bool in_place,
                      hipStream_t stream) {
  const auto base = Floats(dim, 7.0F);
  const Buffer add(Floats(dim, 3.0F)), post(Floats(dim, 0.25F, 1.0F)),
      pre(Floats(dim, 0.25F, 1.0F));
  const Buffer h0(base), h1(base), normed(dim * sizeof(float)),
      out0(dim * sizeof(float)), out1(dim * sizeof(float)),
      side(dim * sizeof(float));
  const float* term = add.f();
  if (add_norm) {
    hip::LaunchRMSNorm(add.f(), post.f(), normed.f(), dim, 1e-5F, stream);
    term = normed.f();
  }
  hip::LaunchResidualAdd(h0.f(), term, h0.f(), dim, stream);
  hip::LaunchRMSNorm(h0.f(), pre.f(), out0.f(), dim, 1e-6F, stream);
  std::int8_t* codes = nullptr;
  float* scales = nullptr;
  const auto slot = [&](std::vector<std::uint8_t>* bytes) {
    bytes->assign(dim + dim / 32 * sizeof(float), 0);
    Hip(superroc_fp4_slot_map(SUPERROC_FP4_Q8_SLOT_FFN_X, static_cast<int>(dim),
                              stream, &codes, &scales) == SUPERROC_FP4_OK
            ? hipSuccess
            : hipErrorInvalidValue,
        "slot");
    Hip(hipStreamSynchronize(stream), "sync");
    Hip(hipMemcpy(bytes->data(), codes, dim, hipMemcpyDeviceToHost), "codes");
    Hip(hipMemcpy(bytes->data() + dim, scales, dim / 32 * sizeof(float),
                  hipMemcpyDeviceToHost),
        "scales");
  };
  std::vector<std::uint8_t> q0, q1;
  bool ok =
      hip::PrepareRocmFp4Act(out0.f(), dim, SUPERROC_FP4_Q8_SLOT_FFN_X, stream);
  slot(&q0);
  Hip(hipMemset(codes, 0x11, dim), "clear");
  Hip(hipDeviceSynchronize(), "the fill");
  const Buffer& sum = in_place ? h1 : side;
  ok = ok &&
       hip::LaunchResidualNorm({.hidden = h1.f(),
                                .sum = sum.f(),
                                .add = add.f(),
                                .add_weight = add_norm ? post.f() : nullptr,
                                .weight = pre.f(),
                                .out = out1.f(),
                                .dim = dim,
                                .add_eps = 1e-5F,
                                .eps = 1e-6F,
                                .slot = SUPERROC_FP4_Q8_SLOT_FFN_X},
                               stream);
  slot(&q1);
  Check(ok && SameFloats(h0, sum) && SameFloats(out0, out1) && q0 == q1,
        std::string("residual norm ") + std::to_string(dim) +
            (add_norm ? " with a norm before the sum" : "") +
            (in_place ? "" : " beside its input"));
}

/// Several rows against the launches of a check pass.
void TestResidualNormRows(std::size_t dim, std::size_t rows, bool add_norm,
                          hipStream_t stream) {
  const auto base = Floats(dim * rows, 7.0F);
  const std::size_t bytes = dim * rows * sizeof(float);
  const Buffer add(Floats(dim * rows, 3.0F)), post(Floats(dim, 0.25F, 1.0F)),
      pre(Floats(dim, 0.25F, 1.0F)), h0(base), h1(base), normed(bytes),
      out0(bytes), out1(bytes);
  const float* term = add.f();
  if (add_norm) {
    hip::LaunchBatchedRMSNorm(add.f(), post.f(), normed.f(), nullptr, rows, dim,
                              1e-5F, stream);
    term = normed.f();
  }
  hip::LaunchResidualAdd(h0.f(), term, h0.f(), dim * rows, stream);
  hip::LaunchBatchedRMSNorm(h0.f(), pre.f(), out0.f(), nullptr, rows, dim,
                            1e-6F, stream);
  const bool ok =
      hip::LaunchResidualNorm({.hidden = h1.f(),
                               .sum = h1.f(),
                               .add = add.f(),
                               .add_weight = add_norm ? post.f() : nullptr,
                               .weight = pre.f(),
                               .out = out1.f(),
                               .dim = dim,
                               .add_eps = 1e-5F,
                               .eps = 1e-6F,
                               .slot = -1,
                               .rows = rows},
                              stream);
  Hip(hipStreamSynchronize(stream), "sync");
  Check(ok && SameFloats(h0, h1) && SameFloats(out0, out1),
        "residual norm of " + std::to_string(rows) + " rows");
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no device\n";
    return 77;
  }
  hipStream_t stream = nullptr;
  Hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  if (!hip::WarmupRocmFp4Slots(20480, stream) ||
      !hip::RocmFp4SwigluScratchWarm(20480)) {
    std::cerr << "FAIL slots\n";
    return 1;
  }
  Check(hip::StepFuseEnabled(), "the switch is on");
  for (const std::size_t dim : {256U, 2048U, 2560U, 5120U, 5376U, 6656U}) {
    for (const bool add_norm : {false, true}) {
      TestResidualNorm(dim, add_norm, true, stream);
    }
  }
  TestResidualNorm(5376, true, false, stream);
  for (int again = 0; again < 8; ++again) {
    TestResidualNorm(6656, true, true, stream);
    TestResidualNormRows(6656, 8, true, stream);
  }
  TestResidualNormRows(5120, 5, false, stream);
  for (const GgmlType type :
       {GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST}) {
    TestParts(type, 6656, {4096, 256, 256, 4096}, stream);
    TestParts(type, 5120, {6144, 1024, 1024}, stream);
    TestParts(type, 2048, {9216, 512}, stream);
    TestFfn(type, 1024, 2816, stream);
    TestFfn(type, 512, 9216, stream);
    TestParts(type, 6656, {19968, 19968}, stream);
  }
  (void)hipStreamDestroy(stream);
  std::cout << (failures == 0 ? "PASS" : "FAIL") << " step_fuse_test\n";
  return failures == 0 ? 0 : 1;
}
#endif
