// The standalone build forwards the hipBLAS calls used by Super Roc to rocBLAS.
// This keeps the same interface without pulling in the unused rocSOLVER
// library.

#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <cstdint>

namespace {

hipblasStatus_t to_hip_status(rocblas_status s) {
  switch (s) {
    case rocblas_status_success:
      return HIPBLAS_STATUS_SUCCESS;
    case rocblas_status_invalid_handle:
      return HIPBLAS_STATUS_NOT_INITIALIZED;
    case rocblas_status_not_implemented:
      return HIPBLAS_STATUS_NOT_SUPPORTED;
    case rocblas_status_invalid_pointer:
      return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblas_status_invalid_size:
      return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblas_status_memory_error:
      return HIPBLAS_STATUS_ALLOC_FAILED;
    case rocblas_status_internal_error:
      return HIPBLAS_STATUS_INTERNAL_ERROR;
    case rocblas_status_perf_degraded:
      return HIPBLAS_STATUS_UNKNOWN;
    case rocblas_status_size_query_mismatch:
      return HIPBLAS_STATUS_UNKNOWN;
    case rocblas_status_size_increased:
      return HIPBLAS_STATUS_SUCCESS;
    case rocblas_status_size_unchanged:
      return HIPBLAS_STATUS_SUCCESS;
    case rocblas_status_invalid_value:
      return HIPBLAS_STATUS_INVALID_VALUE;
    default:
      return HIPBLAS_STATUS_UNKNOWN;
  }
}

bool to_rocblas_op(hipblasOperation_t in, rocblas_operation& out) {
  switch (in) {
    case HIPBLAS_OP_N:
      out = rocblas_operation_none;
      return true;
    case HIPBLAS_OP_T:
      out = rocblas_operation_transpose;
      return true;
    case HIPBLAS_OP_C:
      out = rocblas_operation_conjugate_transpose;
      return true;
  }
  return false;
}

bool to_rocblas_atomics(hipblasAtomicsMode_t in, rocblas_atomics_mode& out) {
  switch (in) {
    case HIPBLAS_ATOMICS_NOT_ALLOWED:
      out = rocblas_atomics_not_allowed;
      return true;
    case HIPBLAS_ATOMICS_ALLOWED:
      out = rocblas_atomics_allowed;
      return true;
  }
  return false;
}

bool to_rocblas_math(hipblasMath_t in, rocblas_math_mode& out) {
  switch (in) {
    case HIPBLAS_DEFAULT_MATH:
      out = rocblas_default_math;
      return true;
    case HIPBLAS_XF32_XDL_MATH:
      out = rocblas_xf32_xdl_math_op;
      return true;
    // PEDANTIC/TF32/DISALLOW_REDUCED/TENSOR_OP have no rocBLAS math mode.
    default:
      return false;
  }
}

bool to_rocblas_dtype(hipDataType in, rocblas_datatype& out) {
  switch (in) {
    case HIP_R_16F:
      out = rocblas_datatype_f16_r;
      return true;
    case HIP_R_32F:
      out = rocblas_datatype_f32_r;
      return true;
    case HIP_R_64F:
      out = rocblas_datatype_f64_r;
      return true;
    case HIP_C_16F:
      out = rocblas_datatype_f16_c;
      return true;
    case HIP_C_32F:
      out = rocblas_datatype_f32_c;
      return true;
    case HIP_C_64F:
      out = rocblas_datatype_f64_c;
      return true;
    case HIP_R_8I:
      out = rocblas_datatype_i8_r;
      return true;
    case HIP_R_8U:
      out = rocblas_datatype_u8_r;
      return true;
    case HIP_R_32I:
      out = rocblas_datatype_i32_r;
      return true;
    case HIP_R_32U:
      out = rocblas_datatype_u32_r;
      return true;
    case HIP_C_8I:
      out = rocblas_datatype_i8_c;
      return true;
    case HIP_C_8U:
      out = rocblas_datatype_u8_c;
      return true;
    case HIP_C_32I:
      out = rocblas_datatype_i32_c;
      return true;
    case HIP_C_32U:
      out = rocblas_datatype_u32_c;
      return true;
    case HIP_R_16BF:
      out = rocblas_datatype_bf16_r;
      return true;
    case HIP_C_16BF:
      out = rocblas_datatype_bf16_c;
      return true;
    default:
      return false;
  }
}

bool to_rocblas_compute(hipblasComputeType_t in, rocblas_datatype& out) {
  switch (in) {
    case HIPBLAS_COMPUTE_16F:
      out = rocblas_datatype_f16_r;
      return true;
    case HIPBLAS_COMPUTE_32F:
      out = rocblas_datatype_f32_r;
      return true;
    case HIPBLAS_COMPUTE_64F:
      out = rocblas_datatype_f64_r;
      return true;
    case HIPBLAS_COMPUTE_32I:
      out = rocblas_datatype_i32_r;
      return true;
    default:
      return false;
  }
}

bool to_rocblas_algo(hipblasGemmAlgo_t in, rocblas_gemm_algo& out) {
  // libhipblas.so.3 (ROCm 7.2) accepts only HIPBLAS_GEMM_DEFAULT (0xa0)
  // and passes rocblas_gemm_algo_standard. Anything else is INVALID_ENUM.
  switch (in) {
    case HIPBLAS_GEMM_DEFAULT:
      out = rocblas_gemm_algo_standard;
      return true;
    default:
      return false;
  }
}

}  // namespace

extern "C" {

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
  return to_hip_status(
      rocblas_create_handle(reinterpret_cast<rocblas_handle*>(handle)));
}

hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
  return to_hip_status(
      rocblas_destroy_handle(reinterpret_cast<rocblas_handle>(handle)));
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t streamId) {
  return to_hip_status(
      rocblas_set_stream(reinterpret_cast<rocblas_handle>(handle), streamId));
}

hipblasStatus_t hipblasSetAtomicsMode(hipblasHandle_t handle,
                                      hipblasAtomicsMode_t atomics_mode) {
  rocblas_atomics_mode m;
  if (!to_rocblas_atomics(atomics_mode, m))
    return HIPBLAS_STATUS_INVALID_ENUM;
  return to_hip_status(
      rocblas_set_atomics_mode(reinterpret_cast<rocblas_handle>(handle), m));
}

hipblasStatus_t hipblasSetMathMode(hipblasHandle_t handle, hipblasMath_t mode) {
  rocblas_math_mode m;
  if (!to_rocblas_math(mode, m))
    return HIPBLAS_STATUS_INVALID_ENUM;
  return to_hip_status(
      rocblas_set_math_mode(reinterpret_cast<rocblas_handle>(handle), m));
}

hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const float* alpha, const float* AP, int lda,
                             const float* BP, int ldb, const float* beta,
                             float* CP, int ldc) {
  rocblas_operation ta, tb;
  if (!to_rocblas_op(transA, ta) || !to_rocblas_op(transB, tb))
    return HIPBLAS_STATUS_INVALID_ENUM;
  return to_hip_status(rocblas_sgemm(reinterpret_cast<rocblas_handle>(handle),
                                     ta, tb, m, n, k, alpha, AP, lda, BP, ldb,
                                     beta, CP, ldc));
}

hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA,
    hipblasOperation_t transB, int m, int n, int k, const float* alpha,
    const float* AP, int lda, long long strideA, const float* BP, int ldb,
    long long strideB, const float* beta, float* CP, int ldc, long long strideC,
    int batchCount) {
  rocblas_operation ta, tb;
  if (!to_rocblas_op(transA, ta) || !to_rocblas_op(transB, tb))
    return HIPBLAS_STATUS_INVALID_ENUM;
  return to_hip_status(rocblas_sgemm_strided_batched(
      reinterpret_cast<rocblas_handle>(handle), ta, tb, m, n, k, alpha, AP, lda,
      strideA, BP, ldb, strideB, beta, CP, ldc, strideC, batchCount));
}

hipblasStatus_t hipblasGemmEx(hipblasHandle_t handle, hipblasOperation_t transA,
                              hipblasOperation_t transB, int m, int n, int k,
                              const void* alpha, const void* A,
                              hipDataType aType, int lda, const void* B,
                              hipDataType bType, int ldb, const void* beta,
                              void* C, hipDataType cType, int ldc,
                              hipblasComputeType_t computeType,
                              hipblasGemmAlgo_t algo) {
  rocblas_operation ta, tb;
  rocblas_datatype at, bt, ct, comp;
  rocblas_gemm_algo al;
  if (!to_rocblas_op(transA, ta) || !to_rocblas_op(transB, tb))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_dtype(aType, at) || !to_rocblas_dtype(bType, bt) ||
      !to_rocblas_dtype(cType, ct))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_compute(computeType, comp))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_algo(algo, al))
    return HIPBLAS_STATUS_INVALID_ENUM;
  // Use C for the output, d = C, d_type = c_type, ldd = ldc,
  // solution_index = 0, flags = 0 (no hipblasGemmFlags argument in this entry).
  return to_hip_status(rocblas_gemm_ex(
      reinterpret_cast<rocblas_handle>(handle), ta, tb, m, n, k, alpha, A, at,
      lda, B, bt, ldb, beta, C, ct, ldc, C, ct, ldc, comp, al, 0, 0));
}

hipblasStatus_t hipblasGemmStridedBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transA,
    hipblasOperation_t transB, int m, int n, int k, const void* alpha,
    const void* A, hipDataType aType, int lda, hipblasStride strideA,
    const void* B, hipDataType bType, int ldb, hipblasStride strideB,
    const void* beta, void* C, hipDataType cType, int ldc,
    hipblasStride strideC, int batchCount, hipblasComputeType_t computeType,
    hipblasGemmAlgo_t algo) {
  rocblas_operation ta, tb;
  rocblas_datatype at, bt, ct, comp;
  rocblas_gemm_algo al;
  if (!to_rocblas_op(transA, ta) || !to_rocblas_op(transB, tb))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_dtype(aType, at) || !to_rocblas_dtype(bType, bt) ||
      !to_rocblas_dtype(cType, ct))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_compute(computeType, comp))
    return HIPBLAS_STATUS_INVALID_ENUM;
  if (!to_rocblas_algo(algo, al))
    return HIPBLAS_STATUS_INVALID_ENUM;
  // Same mapping as hipblasGemmEx: d = C, d_type = c_type, ldd = ldc,
  // stride_d = strideC, solution_index = 0, flags = 0.
  return to_hip_status(rocblas_gemm_strided_batched_ex(
      reinterpret_cast<rocblas_handle>(handle), ta, tb, m, n, k, alpha, A, at,
      lda, strideA, B, bt, ldb, strideB, beta, C, ct, ldc, strideC, C, ct, ldc,
      strideC, batchCount, comp, al, 0, 0));
}

}  // extern "C"
