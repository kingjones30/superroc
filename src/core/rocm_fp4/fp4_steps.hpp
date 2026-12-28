#ifndef SUPERROC_CORE_ROCM_FP4_FP4_STEPS_HPP_
#define SUPERROC_CORE_ROCM_FP4_FP4_STEPS_HPP_

#include <cstdint>
#include <string>

/// The steps of the 4-bit types. A weight is step[nibble] times the scale its
/// byte names. There are four sets:
///
///   set 1 (file types 100 and 101): 0 1 2 3 4 6 8 10 and their negatives,
///         scale bytes 1 to 7 stand for 1/1024 to 7/1024.
///   set 2 (file types 130 and 131): 1 3 5 7 10 12 16 20 and their negatives,
///         every scale a quarter of set 1's.
///   set 3 (file types 132 and 133): 0 1 2 3 4 5 6 8 and their negatives,
///         scales as in set 2. For weights that were trained as a whole number
///         from -8 to 7 times the scale of their block (Q4_0): only 7 is
///         missing. One step is one such number, the fine scales come close to
///         the trained ones.
///   set 4 (file types 134 and 135): 0 1 2 3 4 6 8 12 and their negatives,
///         every scale a sixteenth of set 1's. For weights that were trained
///         in the E2M1 format with a scale for 16 weights (NVFP4): the steps
///         are exactly those, and the small scales of such files lie in the
///         range where a scale byte has its three fraction bits.
///
/// Set 2 has no zero twice and no zero at all: sixteen different values, and
/// scales fine enough for the small weights of a mixture's experts. Bytes,
/// layout and kernels are the same, so a file of any set is as large and as
/// fast.
///
/// One set holds for a process: the reader refuses a model whose 4-bit tensors
/// (the drafter's included) are not all of one set. The kernels read the set
/// from a constant of their own code object, which SelectFp4Steps writes when
/// a file of another set is opened.
namespace superroc::core {

struct Fp4Steps {
  std::uint32_t code[4];    ///< signed bytes of nibbles 0-3, 4-7, 8-11, 12-15
  std::uint32_t biased[4];  ///< the same bytes plus 32
  std::uint32_t half[2];    ///< high bytes of the magnitudes in binary16
  std::uint32_t half_tail[2];   ///< the same times 2^7 and the set's scale unit
  std::uint32_t half_low[2];    ///< high bytes of scale bytes 0-3 and 4-7
  std::uint32_t half_exponent;  ///< added to a scale byte's exponent, binary16
  std::uint32_t float_exponent;  ///< the same for binary32
  float low;                     ///< the value of scale byte 1
  float unit;                    ///< 2 to the power of float_exponent
};

// A step must have at most three significant bits: half and half_tail keep the
// high byte of its binary16 form, and the low byte is taken as zero. 13 (4A80)
// would read as 12 in the kernels that use them and as 13 in the ones that use
// code. Steps 0 2 4 6 8 10 13 16 would round trained weights better than set 3
// does, but need another table lookup in the 16-bit kernels.
inline constexpr int kFp4StepSetCount = 4;
inline constexpr Fp4Steps kFp4StepSets[kFp4StepSetCount] = {
    {{0x03020100U, 0x0A080604U, 0xFDFEFF00U, 0xF6F8FAFCU},
     {0x23222120U, 0x2A282624U, 0x1D1E1F20U, 0x16181A1CU},
     {0x42403C00U, 0x49484644U},
     {0x5E5C5800U, 0x65646260U},
     {0x1A181400U, 0x1F1E1D1CU},
     7,
     119,
     1.0F / 1024.0F,
     0x1p119F},
    {{0x07050301U, 0x14100C0AU, 0xF9FBFDFFU, 0xECF0F4F6U},
     {0x27252321U, 0x34302C2AU, 0x191B1D1FU, 0x0C101416U},
     {0x4745423CU, 0x4D4C4A49U},
     {0x5B595650U, 0x61605E5DU},
     {0x12100C00U, 0x17161514U},
     5,
     117,
     1.0F / 4096.0F,
     0x1p117F},
    {{0x03020100U, 0x08060504U, 0xFDFEFF00U, 0xF8FAFBFCU},
     {0x23222120U, 0x28262524U, 0x1D1E1F20U, 0x181A1B1CU},
     {0x42403C00U, 0x48464544U},
     {0x56545000U, 0x5C5A5958U},
     {0x12100C00U, 0x17161514U},
     5,
     117,
     1.0F / 4096.0F,
     0x1p117F},
    {{0x03020100U, 0x0C080604U, 0xFDFEFF00U, 0xF4F8FAFCU},
     {0x23222120U, 0x2C282624U, 0x1D1E1F20U, 0x14181A1CU},
     {0x42403C00U, 0x4A484644U},
     {0x4E4C4800U, 0x56545250U},
     {0x0A080400U, 0x0F0E0D0CU},
     3,
     115,
     1.0F / 16384.0F,
     0x1p115F}};

/// The set in use: 1 unless a file of another set was opened.
[[nodiscard]] const Fp4Steps& HostFp4Steps() noexcept;
[[nodiscard]] int CurrentFp4Steps() noexcept;

/// Makes `set` (1 to 4) the one in use, on the host and in every kernel that
/// was registered. False when a kernel's constant could not be written.
bool SelectFp4Steps(int set) noexcept;

/// What opening a file with 4-bit tensors does: the first file decides the
/// set, every later one must have the same. False with a reason otherwise.
bool ClaimFp4Steps(int set, std::string* error_msg);

/// A code object with 4-bit kernels: how its constant is written. Registered
/// while the program starts, by the header's static object in each such file.
struct Fp4StepsSite {
  using Write = bool (*)(const Fp4Steps& steps);
  explicit Fp4StepsSite(Write write) noexcept;
  Write write;
  Fp4StepsSite* next;
};

/// step[nibble] of a set.
#if defined(__HIP_DEVICE_COMPILE__)
__attribute__((host)) __attribute__((device)) inline
#else
constexpr
#endif
    int Fp4StepOf(const Fp4Steps& steps, std::uint32_t nibble) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  // Two byte selects instead of a load from an indexed word.
  const std::uint32_t low = nibble & 7U;
  const std::uint32_t byte =
      (nibble & 8U) != 0U
          ? __builtin_amdgcn_perm(steps.code[3], steps.code[2], low)
          : __builtin_amdgcn_perm(steps.code[1], steps.code[0], low);
  return static_cast<int>(static_cast<signed char>(byte));
#else
  const std::uint32_t byte =
      steps.code[(nibble >> 2U) & 3U] >> (8U * (nibble & 3U)) & 0xFFU;
  return static_cast<int>(byte ^ 0x80U) - 0x80;
#endif
}

/// The scale that byte `e` names. For unrolled loops: selects between the two
/// bit patterns so a different scale in each lane need not split the wave.
#if defined(__HIP_DEVICE_COMPILE__)
__attribute__((host)) __attribute__((device)) __inline__
    __attribute__((always_inline))
#else
inline
#endif
    float Fp4ScaleSelect(const Fp4Steps& steps, std::uint8_t e) noexcept {
  const std::uint32_t byte = e <= 0x7EU ? e : 0U;
  const std::uint32_t bits = byte << 20U;
  // For exponent zero, add the implicit leading one at exponent one,
  // then subtract that power of two exactly. Other bytes subtract zero.
  constexpr std::uint32_t unit = 1U << 23U;
  const std::uint32_t bias = steps.float_exponent << 23U;
  const std::uint32_t encoded = bits + bias + (bits < unit ? unit : 0U);
  const std::uint32_t correction = bits < unit ? bias + unit : 0U;
  return __builtin_bit_cast(float, encoded) -
         __builtin_bit_cast(float, correction);
}

}  // namespace superroc::core

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>

namespace {
// One constant per code object: every kernel file is its own program.
__constant__ superroc::core::Fp4Steps fp4_steps_constant =
    superroc::core::kFp4StepSets[0];
bool WriteFp4StepsConstant(const superroc::core::Fp4Steps& steps) {
  return hipMemcpyToSymbol(fp4_steps_constant, &steps, sizeof(steps), 0,
                           hipMemcpyHostToDevice) == hipSuccess;
}
const superroc::core::Fp4StepsSite fp4_steps_site(&WriteFp4StepsConstant);
}  // namespace
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define SUPERROC_FP4_STEPS fp4_steps_constant
#else
#define SUPERROC_FP4_STEPS (::superroc::core::HostFp4Steps())
#endif

#endif  // SUPERROC_CORE_ROCM_FP4_FP4_STEPS_HPP_
