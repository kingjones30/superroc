#pragma once

#include <cstddef>

namespace superroc::npu::test {

/// `data` on a 64-byte line, `bytes` a whole number of lines. The reader takes
/// them from memory only when they are not in a cache; the writer writes past
/// the caches.
void ReadLines(const void* data, std::size_t bytes);
void WriteLines(void* data, std::size_t bytes);

}  // namespace superroc::npu::test
