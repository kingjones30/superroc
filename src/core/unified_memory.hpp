#ifndef SUPERROC_CORE_UNIFIED_MEMORY_HPP_
#define SUPERROC_CORE_UNIFIED_MEMORY_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace superroc::core {

// The video memory range the firmware reports for one card, in bytes.
struct VramInfo {
  std::uint64_t vram_total{0};
  std::uint64_t vram_used{0};
};

// The memory a session on shared graphics memory may use. The driver figure
// alone does not see other programs, so it is bounded by what the card keeps
// (its fixed share plus what the host has free). A missing input keeps the
// driver figure. The fixed share is not part of MemAvailable, so it is added
// back: a machine can give the graphics card a fixed share (for example 96 of
// 128 GB) that stays usable for it.
[[nodiscard]] std::uint64_t UnifiedFreeBytes(
    std::uint64_t device_free, std::optional<std::uint64_t> vram_total,
    std::optional<std::uint64_t> vram_used,
    std::optional<std::uint64_t> host_available);

// Reads the video memory range of a card from the mem_info files below
// <sys_root>/class/drm/card*/device. The PCI address picks the card: the
// device link of the card ends with it (for example 0000:c1:00.0). Without an
// address, the one card that has both files is used. Nothing is returned when
// no single card matches.
[[nodiscard]] std::optional<VramInfo> ReadVramInfo(
    const std::filesystem::path& sys_root = "/sys",
    std::optional<std::string_view> pci_address = std::nullopt);

/// UnifiedFreeBytes with this machine's numbers: what other programs and this
/// process's control group leave, plus the free part of the fixed share of the
/// card at `pci_address` (empty: the only card). Nothing when the system does
/// not say one of them.
[[nodiscard]] std::optional<std::uint64_t> SharedMemoryFreeBytes(
    std::uint64_t device_free, std::string_view pci_address);

}  // namespace superroc::core

#endif  // SUPERROC_CORE_UNIFIED_MEMORY_HPP_
