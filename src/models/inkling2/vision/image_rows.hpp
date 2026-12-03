// Inkling 2 image rows: which rows a prompt pass needs, and the check that a
// pass over image positions was handed exactly those rows.
//
// A request's images occupy runs of prompt positions ("slots"). The serve
// layer keeps the encoded rows for the whole request and hands the executor
// the rows of each prompt pass before that pass runs. A pass that covers an
// image position without its row would embed the placeholder token there and
// the model would describe something else, with no error. The coverage check
// below turns that into a refusal.
//
// Host code only, no GPU types: unit-tested in tests/models/inkling2.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace superroc::models::inkling2::vision {

/// One image of a request: `n_tokens` consecutive prompt positions starting
/// at `pos_begin`, whose rows start at row `row_begin` of the request's
/// slot-major row buffer. Slots are in ascending position order and do not
/// overlap.
struct ImageSlot {
  std::uint32_t pos_begin{0};
  std::uint32_t n_tokens{0};
  std::uint32_t row_begin{0};
};

/// The image rows of one prompt pass: `positions` are the absolute image
/// positions inside the pass, ascending; their rows are consecutive in the
/// request's row buffer from row `row_offset`.
struct ImageRowSpan {
  std::size_t row_offset{0};
  std::vector<std::uint32_t> positions;
};

/// The image rows a prompt pass over `[start_pos, start_pos + count)` needs.
/// A pass that starts inside a slot (a cached prefix ended there) begins at
/// that slot's matching row.
[[nodiscard]] inline ImageRowSpan ImageRowsInSpan(
    std::span<const ImageSlot> slots, std::uint32_t start_pos,
    std::size_t count) {
  ImageRowSpan out;
  if (count == 0) {
    return out;
  }
  const std::uint64_t span_end = std::uint64_t{start_pos} + count;
  bool offset_set = false;
  for (const ImageSlot& slot : slots) {
    const std::uint64_t slot_end =
        std::uint64_t{slot.pos_begin} + slot.n_tokens;
    if (slot_end <= start_pos) {
      continue;
    }
    if (slot.pos_begin >= span_end) {
      break;
    }
    if (!offset_set) {
      out.row_offset =
          static_cast<std::size_t>(slot.row_begin) +
          (start_pos > slot.pos_begin ? start_pos - slot.pos_begin : 0);
      offset_set = true;
    }
    const std::uint64_t first =
        std::max<std::uint64_t>(slot.pos_begin, start_pos);
    const std::uint64_t last = std::min(slot_end, span_end);
    for (std::uint64_t pos = first; pos < last; ++pos) {
      out.positions.push_back(static_cast<std::uint32_t>(pos));
    }
  }
  return out;
}

/// Every image position of the request, ascending.
[[nodiscard]] inline std::vector<std::uint32_t> ImagePositions(
    std::span<const ImageSlot> slots) {
  std::vector<std::uint32_t> out;
  for (const ImageSlot& slot : slots) {
    for (std::uint32_t i = 0; i < slot.n_tokens; ++i) {
      out.push_back(slot.pos_begin + i);
    }
  }
  return out;
}

/// Empty when a pass over `[start_pos, start_pos + count)` was handed exactly
/// the image rows it covers, otherwise the reason. `image_positions` are the
/// request's image positions (ascending; empty = the request has no images
/// and every pass is fine). `handed_positions` are the positions the pass
/// was given rows for (ascending). `step_row_set` says a single raw row was
/// given for a one-token pass instead.
[[nodiscard]] inline std::string ImageCoverageError(
    std::span<const std::uint32_t> image_positions, std::uint32_t start_pos,
    std::size_t count, std::span<const std::uint32_t> handed_positions,
    bool step_row_set) {
  if (image_positions.empty() || count == 0) {
    return {};
  }
  const std::uint64_t span_end = std::uint64_t{start_pos} + count;
  const auto first = std::lower_bound(image_positions.begin(),
                                      image_positions.end(), start_pos);
  const auto last = std::lower_bound(
      first, image_positions.end(), span_end,
      [](std::uint32_t pos, std::uint64_t end) { return pos < end; });
  const std::size_t expected = static_cast<std::size_t>(last - first);
  if (expected == 0) {
    return {};
  }
  if (step_row_set) {
    if (count == 1 && expected == 1) {
      return {};
    }
    return "inkling2 prompt pass at position " + std::to_string(start_pos) +
           " covers " + std::to_string(expected) +
           " image positions but was handed one step row";
  }
  if (handed_positions.size() == expected &&
      std::equal(first, last, handed_positions.begin())) {
    return {};
  }
  return "inkling2 prompt pass over positions " + std::to_string(start_pos) +
         ".." + std::to_string(span_end) + " covers " +
         std::to_string(expected) +
         " image positions but was handed rows for " +
         std::to_string(handed_positions.size()) +
         "; refusing to embed image placeholders as text";
}

}  // namespace superroc::models::inkling2::vision
