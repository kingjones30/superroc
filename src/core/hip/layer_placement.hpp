#pragma once

#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/model_family.hpp"

namespace superroc::hip::placement {
inline bool Requested() {
  return std::getenv("SUPERROC_GPU_LAYERS") ||
         std::getenv("SUPERROC_WEIGHT_MIB");
}
/// Only automatic sizing was asked for. It is a preference: a family without
/// split placement then loads fully on the device. An explicit budget or layer
/// count is a requirement and is refused there.
inline bool AutomaticOnly() {
  const char* mib = std::getenv("SUPERROC_WEIGHT_MIB");
  return std::getenv("SUPERROC_GPU_LAYERS") == nullptr && mib != nullptr &&
         std::string_view(mib) == "auto";
}
inline bool Supported(std::string_view arch) {
  const auto* family = core::FindModelFamily(arch);
  if (!family)
    return false;
  using Id = core::ModelFamilyId;
  switch (family->id) {
    case Id::kQwen35:
    case Id::kQwen35Moe:
    case Id::kMuseGlimmer:
    case Id::kLfm2Moe:
    case Id::kLfm2:
    case Id::kFlint:
    case Id::kInkling2Loop:
    case Id::kLlama:
    case Id::kMiniCpm5Moe:
    case Id::kCohere2Moe:
      return true;
    default:
      return false;
  }
}
inline constexpr std::size_t MiB = 1024 * 1024;
inline constexpr auto Unlimited = std::numeric_limits<std::size_t>::max();
inline std::size_t Number(std::string_view input) {
  std::size_t n{};
  const auto end = input.data() + input.size();
  auto r = std::from_chars(input.data(), end, n);
  if (r.ec != std::errc{} || r.ptr != end || n == Unlimited)
    throw std::invalid_argument("expected an unsigned decimal placement value");
  return n;
}
inline std::size_t Add(std::size_t a, std::size_t b) {
  if (b > Unlimited - a)
    throw std::overflow_error("weight size overflow");
  return a + b;
}
inline std::size_t Align(std::size_t bytes) {
  return Add(bytes, 255) & ~std::size_t(255);
}
inline std::size_t Budget(std::string_view mib, std::size_t free) {
  if (mib == "auto") {
    // Leave room for cache, activations and other users of the device.
    auto reserve = free / 4;
    if (reserve < 1024 * MiB)
      reserve = 1024 * MiB;
    return free > reserve ? free - reserve : 0;
  }
  auto v = Number(mib);
  if (v > Unlimited / MiB)
    throw std::overflow_error("weight budget overflow");
  return v * MiB;
}
// A carved-out device heap can be larger than all RAM visible to Linux.
// Keep at least the host's size and the usual auto reserve free on it.
// Count file mappings only. Reader-owned repacks are registered in place.
template<typename Regions>
inline bool PreferDeviceCopies(const Regions& regions, std::size_t host,
                               std::size_t free) {
  if (!host || free <= host)
    return false;
  auto left = free - host;
  if (const auto cap = Budget("auto", free); left > cap)
    left = cap;
  bool any = false;
  for (const auto& region : regions) {
    if (region.anonymous)
      continue;
    if (!region.size || region.size > left)
      return false;
    left -= region.size;
    any = true;
  }
  return any;
}
struct Plan {
  std::size_t first_gpu;
  bool shared_on_gpu;
  std::size_t gpu_bytes;
  std::size_t mapped_bytes;
};
// A contiguous GPU suffix keeps the CPU/GPU execution boundary singular.
// Shared weights form one group, including tied embeddings and output.
inline Plan Choose(const std::vector<std::size_t>& layers, std::size_t shared,
                   std::size_t cpu, std::size_t gpu, std::size_t budget) {
  if (layers.empty() || cpu >= layers.size())
    throw std::invalid_argument("CPU prefix must leave at least one GPU layer");
  if (gpu != Unlimited && gpu > layers.size() - cpu)
    throw std::invalid_argument(
        "requested GPU layer count exceeds remaining layers");
  const bool exact = gpu != Unlimited;
  std::size_t total = shared;
  for (auto n : layers)
    total = Add(total, n);
  // Pack the suffix first in both modes. Reserving a large tied head
  // first can evict layers when the budget increases just past its size.
  bool resident = false;
  std::size_t used = 0;
  auto first = layers.size();
  while (first > cpu && (!exact || layers.size() - first < gpu)) {
    auto n = layers[first - 1];
    if (n > budget - used) {
      if (exact)
        throw std::runtime_error(
            "GPU layers exceed free VRAM. Reduce the count or use auto");
      break;
    }
    used += n;
    --first;
  }
  if (first < layers.size() && shared <= budget - used) {
    resident = true;
    used += shared;
  }
  return {first, resident, used, total - used};
}
}  // namespace superroc::hip::placement
