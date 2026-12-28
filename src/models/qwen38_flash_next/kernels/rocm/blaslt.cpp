#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"

#include <array>
#include <hipblaslt/hipblaslt-ext.hpp>

#include "src/core/canonical.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

void AssignError(std::string* error, const char* message) {
  if (error != nullptr) {
    *error = message;
  }
}

// The routers (513 and 257 rows) and the linear-attention beta|alpha rows.
bool OwnF16(hipDataType type, int m, int k) {
  return type == HIP_R_16F && ((k == 2560 && (m == 96 || m == 513)) ||
                               (k == 2048 && (m == 64 || m == 257)));
}

// Qwen4-35B-A3B's BF16 projections (hyper-connection mixers k 8192 / 256,
// indexer and beta|alpha k 2048) take DenseBf16Gemm's fixed K order: about
// 4x the library's MT32x32x64 kernel, and a token's row no longer depends on
// the prefill chunk around it. Flash-Next's BF16 projections are all k 2560
// and keep their path.
bool OwnBf16Fixed(hipDataType type, int k) {
  return type == HIP_R_16BF && k != 2560 && k % 32 == 0;
}

// Flash-Next's BF16 projections that DenseBf16Gemm computes in the library's
// order, but with each token's start by its place in the text.
bool OwnBf16Placed(hipDataType type, int m, int k) {
  return type == HIP_R_16BF && k == 2560 &&
         (m == 512 || m == 256 || m == 128 || m == 64);
}

// SUPERROC_CANONICAL_CACHE=1: see BlasLt::Gemm.
bool CanonicalHalf(hipDataType type, int k) {
  return ::superroc::core::CanonicalCacheOn() && k % 32 == 0 &&
         (type == HIP_R_16BF || type == HIP_R_16F);
}

}  // namespace

struct BlasLt::Plan {
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t weights{nullptr};
  hipblasLtMatrixLayout_t input{nullptr};
  hipblasLtMatrixLayout_t output{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};
  // DenseBf16Gemm reproduces the library kernel's summation order bitwise.
  bool own_bf16{false};

  ~Plan() {
    if (output != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(output);
    if (input != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(input);
    if (weights != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(weights);
    if (operation != nullptr)
      (void)hipblasLtMatmulDescDestroy(operation);
  }
};

BlasLt::~BlasLt() {
  plans_.clear();
  if (handle_ != nullptr) {
    (void)hipblasLtDestroy(handle_);
  }
}

std::unique_ptr<BlasLt> BlasLt::Create(hipStream_t stream, std::string* error) {
  std::unique_ptr<BlasLt> blas(new BlasLt());
  blas->stream_ = stream;
  if (hipblasLtCreate(&blas->handle_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipblasLtCreate failed");
    return nullptr;
  }
  return blas;
}

std::unique_ptr<BlasLt::Plan> BlasLt::MakePlan(hipDataType type, int m, int n,
                                               int k,
                                               std::string* error) const {
  auto p = std::make_unique<Plan>();
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  const hipblasOperation_t normal = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescCreate(&p->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
          sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSB, &normal,
          sizeof(normal)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->weights, type, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->input, type, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->output, HIP_R_32F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt descriptor creation failed");
    return nullptr;
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  const auto usable = [&](hipblasLtMatmulAlgo_t& algorithm) {
    std::size_t workspace = 0;
    return hipblaslt_ext::matmulIsAlgoSupported(
               handle_, p->operation, &one, p->weights, p->input, &zero,
               p->output, p->output, algorithm,
               workspace) == HIPBLAS_STATUS_SUCCESS &&
           workspace == 0;
  };

  // Initialize the solution library and keep a deterministic fallback for
  // other tensor geometries. No trial GEMMs run on model activations.
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt preference creation failed");
    return nullptr;
  }
  constexpr std::size_t workspace = 0;
  (void)hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
      sizeof(workspace));
  std::array<hipblasLtMatmulHeuristicResult_t, 16> candidates{};
  int count = 0;
  const auto status = hipblasLtMatmulAlgoGetHeuristic(
      handle_, p->operation, p->weights, p->input, p->output, p->output,
      preference, candidates.size(), candidates.data(), &count);
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (status == HIPBLAS_STATUS_SUCCESS) {
    for (int i = 0; i < count; ++i) {
      if (candidates[i].state == HIPBLAS_STATUS_SUCCESS &&
          candidates[i].workspaceSize == 0 && usable(candidates[i].algo)) {
        p->algorithm = candidates[i].algo;
        // The indexer projections' MT32x32x64 kernel runs at ~5 TFLOPS;
        // DenseBf16Gemm reproduces its K order (including the StaggerU
        // rotation) at about 4x the speed. Only the shapes, token counts (up
        // to one 4096-token prefill chunk) and library kernel checked bitwise
        // by dense_gemm_bench take it.
        p->own_bf16 =
            OwnBf16Placed(type, m, k) && n <= 4096 &&
            hipblaslt_ext::getIndexFromAlgo(p->algorithm) == 4438 &&
            hipblaslt_ext::getKernelNameFromAlgo(handle_, p->algorithm)
                    .find("_MT32x32x64_MI16x16x1_") != std::string::npos;
        return p;
      }
    }
  }
  AssignError(error, "no workspace-free hipBLASLt kernel for the GEMM shape");
  return nullptr;
}

bool BlasLt::Gemm(const void* weights, const void* input, float* out,
                  hipDataType type, int m, int n, int k, std::string* error,
                  int input_pitch, std::int64_t position) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  if (input_pitch != 0 && input_pitch != k && !TakesPitch(type, m, k)) {
    AssignError(error, "this GEMM shape reads packed rows only");
    return false;
  }
  // Library edge tiles change the accumulation order when the same token
  // moves within a batch. Router and recurrent-gate errors then amplify across
  // layers. Keep one K reduction for every row and prefill chunk size.
  if (OwnF16(type, m, k)) {
    return UnquantizedF16Gemm(weights, static_cast<const __half*>(input), out,
                              n, m, k, stream_, input_pitch);
  }
  // Canonical cache: the library picks its kernel per token count, and both
  // it and DenseBf16Gemm start a token's K chain where its place in the pass
  // says. Half-precision projections take one fixed order instead, whatever
  // the pass holds.
  if (CanonicalHalf(type, k) || OwnBf16Fixed(type, k)) {
    return type == HIP_R_16BF
               ? DenseBf16Gemm(weights, input, out, n, m, k, stream_, true,
                               input_pitch)
               : UnquantizedF16Gemm(weights, static_cast<const __half*>(input),
                                    out, n, m, k, stream_);
  }
  if (position >= 0 && OwnBf16Placed(type, m, k))
    return DenseBf16Gemm(weights, input, out, n, m, k, stream_, false, 0, 0,
                         static_cast<std::uint64_t>(position));
  Plan* p = FindPlan(type, m, n, k, error);
  if (p == nullptr)
    return false;
  if (p->own_bf16)
    return DenseBf16Gemm(weights, input, out, n, m, k, stream_);
  return Run(*p, weights, input, out, error);
}

bool BlasLt::TakesPitch(hipDataType type, int m, int k) {
  return OwnF16(type, m, k) || OwnBf16Fixed(type, k);
}

bool BlasLt::Prepare(hipDataType type, int m, int n, int k,
                     std::string* error) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  return OwnF16(type, m, k) || CanonicalHalf(type, k) ||
         OwnBf16Fixed(type, k) || FindPlan(type, m, n, k, error) != nullptr;
}

BlasLt::Plan* BlasLt::FindPlan(hipDataType type, int m, int n, int k,
                               std::string* error) {
  // Exact dimensions prevent the first ragged request from determining
  // which kernel later requests in the same size bucket receive.
  const std::array<int, 4> key{static_cast<int>(type), m, n, k};
  auto& p = plans_[key];
  if (!p)
    p = MakePlan(type, m, n, k, error);
  return p.get();
}

bool BlasLt::UsesOwnKernel(hipDataType type, int m, int n, int k,
                           std::string* error) {
  const Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && p->own_bf16;
}

bool BlasLt::LibraryGemm(const void* weights, const void* input, float* out,
                         hipDataType type, int m, int n, int k,
                         std::string* error) {
  Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && Run(*p, weights, input, out, error);
}

bool BlasLt::Run(Plan& p, const void* weights, const void* input, float* out,
                 std::string* error) {
  const float one = 1.0F;
  const float zero = 0.0F;
  if (hipblasLtMatmul(handle_, p.operation, &one, weights, p.weights, input,
                      p.input, &zero, out, p.output, out, p.output,
                      &p.algorithm, nullptr, 0,
                      stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt GEMM failed");
    return false;
  }
  return true;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
