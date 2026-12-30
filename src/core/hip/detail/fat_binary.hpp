#ifndef SUPERROC_CORE_HIP_DETAIL_FAT_BINARY_HPP_
#define SUPERROC_CORE_HIP_DETAIL_FAT_BINARY_HPP_

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

namespace superroc::hip::detail {

using CodeObjectVisitor =
    std::function<void(std::span<const std::uint8_t> file)>;

/// Calls `visit` for each code object for `arch` (such as gfx1151) in a
/// section of offload bundles, one behind the other. Returns their number.
/// A damaged or compressed bundle is passed over.
std::size_t ForEachCodeObject(std::span<const std::uint8_t> section,
                              std::string_view arch,
                              const CodeObjectVisitor& visit);

/// The offload bundles linked into this program, as it is mapped. Empty when
/// the program has none or its section table cannot be read.
std::span<const std::uint8_t> OwnFatBinary();

}  // namespace superroc::hip::detail

#endif  // SUPERROC_CORE_HIP_DETAIL_FAT_BINARY_HPP_
