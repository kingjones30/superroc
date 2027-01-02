#ifndef SUPERROC_MODELS_HY4_FLASH_DFLY_HPP_
#define SUPERROC_MODELS_HY4_FLASH_DFLY_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::hy4_flash {

inline constexpr std::uint32_t kDflyLayers = 5;
inline constexpr std::uint32_t kDflySlots = 7;

// Device pointers into the target model: embed holds 120832 rows of 3072 and
// output the [3072 -> 120832] projection. theta is the rope base (1e7).
struct DflyTarget {
  core::GgmlType embed_type;
  const void* embed;
  core::GgmlType output_type;
  const void* output;
  float theta;
};

// One Propose call. hidden is the target's normalized row [3072] that chose
// the anchor. rows[l] is cache row 0 of the target layer that belongs to
// draft layer l, 576 halves a row; rows position .. position+6 are free, the
// drafter writes its own rows there. list[l] holds 2048 row numbers and
// count[l] how many of them count; or both are null and the anchor sees rows
// 0 .. position-1 (then position + slots <= 2048).
struct DflyView {
  hipStream_t stream;
  const float* hidden;
  std::array<__half*, kDflyLayers> rows;
  std::array<const std::int32_t*, kDflyLayers> list;
  std::array<const std::int32_t*, kDflyLayers> count;
  std::uint32_t position;
};

// The DFly2.1 drafter for Hy4.1 Flash: loader, kernels, one Propose call.
class Hy4Drafter {
public:
  static std::unique_ptr<Hy4Drafter> Load(const std::string& path,
                                          const DflyTarget& target,
                                          std::string* error);
  // 1 <= slots <= 7; fills drafts[slots] and confidence[slots]. The embed
  // rows after the anchor's own are read on the device, so the call waits
  // for the device once, at the end.
  bool Propose(const DflyView& view, std::uint32_t anchor, std::uint32_t slots,
               std::int32_t* drafts, float* confidence, std::string* error);
  std::size_t device_bytes() const;
  ~Hy4Drafter();

  Hy4Drafter(const Hy4Drafter&) = delete;
  Hy4Drafter& operator=(const Hy4Drafter&) = delete;

private:
  Hy4Drafter();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::hy4_flash

#endif  // SUPERROC_MODELS_HY4_FLASH_DFLY_HPP_
