#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_COMPACT_HEAD_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_COMPACT_HEAD_HPP_

#include <cstdint>
#include <cstdlib>

namespace superroc::models::qwen38_flash_next {

/// SUPERROC_FN_COMPACT_HEAD=1: when the MTP sidecar carries
/// nextn_compact_proj.weight (r x hidden) and nextn_compact_head.weight
/// (draft prefix rows x r, type 101), each draft step ranks the prefix rows
/// with the compact copy and scores only the best SUPERROC_FN_COMPACT_K rows
/// (default 1024) exactly; the other prefix rows read -infinity. Drafts are
/// verified by the target, so replies do not change; a best token outside the
/// list only costs acceptance. Off, or tensors missing: the full prefix head,
/// and the two tensors are not uploaded.
inline bool CompactHeadOn() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("SUPERROC_FN_COMPACT_HEAD");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

/// Rows scored exactly per draft step (1 .. 65536; default 1024).
inline std::uint32_t CompactHeadK() noexcept {
  static const std::uint32_t k = [] {
    const char* v = std::getenv("SUPERROC_FN_COMPACT_K");
    if (v == nullptr || *v == '\0')
      return 1024U;
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || n < 1 || n > 65536)
      return 1024U;
    return static_cast<std::uint32_t>(n);
  }();
  return k;
}

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_COMPACT_HEAD_HPP_
