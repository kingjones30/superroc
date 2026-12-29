// Host tile maps of a routed expert prompt pass. No GPU: RouteHints fills a
// plan from the downloaded counts, and the host test rebuilds the same maps.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "src/core/env.hpp"
#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/route67.hpp"

namespace superroc::models::qwen38_flash_next::rocm {

constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
constexpr std::uint32_t kRoutedTileRowsWide = 48;
constexpr std::uint32_t kWidePrefillRows = 128;

inline bool RoutePlanEnvExact1(const char* name) {
  const char* env = ::superroc::core::GetEnv(name);
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

inline unsigned RoutePlanPp98Mode(bool pair) {
  static const auto select = [](const char* name, const char* parent,
                                char required) {
    const char* p = std::getenv(name);
    const char* old = std::getenv(parent);
    if (!p || p[0] < '1' || p[0] > '3' || p[1] || !old || old[0] != required ||
        old[1] || !RoutePlanEnvExact1("SUPERROC_FN_PF_DOWN_HALF2") ||
        std::getenv("SUPERROC_Q4_GATE81") ||
        std::getenv("SUPERROC_Q4_DOWN81") ||
        RoutePlanEnvExact1("SUPERROC_Q4_STRIPE") ||
        RoutePlanEnvExact1("SUPERROC_FN_PF_MAPPED_BK4"))
      return 0u;
    return unsigned(p[0] - '0');
  };
  static const unsigned gate =
      select("SUPERROC_Q4_GATE98", "SUPERROC_Q4_GATE97", '2');
  static const unsigned down =
      select("SUPERROC_Q4_DOWN98", "SUPERROC_Q4_DOWN97", '1');
  return pair ? gate : down;
}

inline bool RoutePlanKqDownReg() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_KQ_DOWN_REG");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
  }();
  return on;
}

inline std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  // Two routed rows per expert on average: below that most tiles are empty.
  return slots >= static_cast<std::size_t>(2) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}

/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
inline std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}

/// Tile map of one routed stack. Offsets are places in the uploaded map.
/// down_offset is where this plan's down tiles start (0 for a one-level
/// layer; the 64-row tiles of the plan without blocks start there too).
struct RoutePlan {
  bool mixed{false};
  std::uint32_t tile_rows{48};
  std::uint32_t n_tiles{0};
  std::uint32_t tiles_64{0};
  std::uint32_t pair_offset{0};
  std::uint32_t pair_tiles{0};
  std::uint32_t pair_blocks{0};
  std::uint32_t pair_tail{0};
  std::uint32_t down_blocks{0};
  std::uint32_t mapped_pair_rows{128};
  std::uint32_t gate_wide81{0};
  std::uint32_t down_wide81{0};
  std::uint32_t gate_small98{0};
  std::uint32_t down_small98{0};
  std::uint32_t down_offset{0};
  bool kqd_split{false};
  std::uint32_t kqd_light_offset{0};
  std::uint32_t kqd_light_tiles{0};
  std::uint32_t kqd_heavy_offset{0};
  std::uint32_t kqd_heavy_tiles{0};
  std::uint32_t kqp_wide_offset{0};
  std::uint32_t kqp_wide_tiles{0};
  std::uint32_t kqp_tail_offset{0};
  std::uint32_t kqp_tail_tiles{0};
  /// Tiles this plan wrote, including every channel group of a mixed map.
  std::uint32_t written{0};
};

/// Builds one plan from `counts` and appends its tiles at `tiles[offset]`.
/// The tile-row, wide-prefill and mixed choices follow `n_tokens` and
/// `used`, not the values in `counts`. Returns false when the write would
/// pass `capacity`.
inline bool BuildRoutePlan(std::int32_t* tiles, std::uint32_t capacity,
                           std::uint32_t offset, const std::uint32_t* counts,
                           const Config& c, std::uint32_t n_tokens,
                           std::uint32_t used, bool fp4_mapped, bool kq_down,
                           bool prefill_phase, RoutePlan* plan) {
  *plan = RoutePlan{};
  plan->tile_rows =
      RoutedTileRows(static_cast<std::size_t>(n_tokens) * used, c);
  plan->down_offset = offset;
  std::uint32_t n_tiles = offset;
  const auto room = [&](std::uint32_t extra) {
    return extra <= capacity && n_tiles <= capacity - extra;
  };
  const auto append = [&](std::uint32_t tile_rows) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0; j < (counts[e] + tile_rows - 1) / tile_rows;
           ++j) {
        if (!room(1))
          return false;
        tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
    }
    return true;
  };
  plan->mixed = false;
  if (fp4_mapped && n_tokens >= kWidePrefillRows && c.num_experts <= 1024 &&
      plan->tile_rows == kRoutedTileRowsWide) {
    static const unsigned schedule67 = [] {
      const char* s = std::getenv("SUPERROC_Q4_ROUTE67");
      if (!s || (*s != '1' && *s != '2') || s[1] ||
          RoutePlanEnvExact1("SUPERROC_FN_PF_PAIR64") ||
          RoutePlanEnvExact1("SUPERROC_Q4_SPLIT_TAIL"))
        return 0U;
      return static_cast<unsigned>(*s - '0');
    }();
    const bool mapped67 = schedule67 && prefill_phase && !kq_down &&
                          c.hidden_size == 2048 && c.expert_ff == 512 &&
                          c.num_experts == 256 && c.num_layers == 40 &&
                          used == 8;
    const auto append_blocks = [&](std::uint32_t tile_rows,
                                   std::uint32_t row_tiles,
                                   std::uint32_t* written_out) -> bool {
      if (mapped67) {
        const bool pair = tile_rows == 128;
        const unsigned mode = schedule67 == 2 ? RoutePlanPp98Mode(pair) : 0;
        if (n_tiles > capacity)
          return false;
        const auto written =
            mode ? Q4Map98(tiles + n_tiles, counts, pair, mode,
                           pair ? plan->gate_small98 : plan->down_small98)
                 : Q4Map67(tiles + n_tiles, counts, tile_rows, row_tiles,
                           schedule67 == 2);
        if (!room(written))
          return false;
        n_tiles += written;
        *written_out = written;
        return true;
      }
      const std::uint32_t begin = n_tiles;
      std::uint32_t full = 0;
      std::uint32_t light = 0;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const std::uint32_t r = counts[e];
        full += r / tile_rows;
        light += r % tile_rows != 0 ? 1U : 0U;
      }
      const std::uint32_t total = full + light;
      if (!room(total * row_tiles))
        return false;
      std::uint32_t e_full = 0;
      std::uint32_t j_full = 0;
      std::uint32_t e_light = 0;
      std::uint32_t done_full = 0;
      std::uint32_t done_light = 0;
      const auto next_full = [&] {
        while (e_full < c.num_experts && j_full >= counts[e_full] / tile_rows) {
          ++e_full;
          j_full = 0;
        }
        return e_full | ((j_full++) << 16);
      };
      const auto next_light = [&] {
        while (e_light < c.num_experts && counts[e_light] % tile_rows == 0) {
          ++e_light;
        }
        const std::uint32_t tile =
            e_light | ((counts[e_light] / tile_rows) << 16);
        ++e_light;
        return tile;
      };
      for (std::uint32_t t = 0; t < total; ++t) {
        const bool take_full =
            done_light == light ||
            (done_full < full &&
             static_cast<std::uint64_t>(done_full) * light <=
                 static_cast<std::uint64_t>(done_light) * full);
        const std::uint32_t tile = take_full ? next_full() : next_light();
        done_full += take_full ? 1U : 0U;
        done_light += take_full ? 0U : 1U;
        for (std::uint32_t r = 0; r < row_tiles; ++r) {
          tiles[n_tiles++] = static_cast<std::int32_t>(
              (tile & 0x3FFU) | (r << 10) | (tile & 0xFFFF0000U));
        }
      }
      *written_out = n_tiles - begin;
      return true;
    };
    static const unsigned down81 = [] {
      const char* v = std::getenv("SUPERROC_Q4_DOWN81");
      return v && (*v == '1' || *v == '2') && !v[1] &&
                     RoutePlanEnvExact1("SUPERROC_FN_PF_DOWN_HALF2") &&
                     !RoutePlanEnvExact1("SUPERROC_FN_PF_MAPPED_BK4") &&
                     !RoutePlanEnvExact1("SUPERROC_Q4_STRIPE")
                 ? unsigned(*v - '0')
                 : 0u;
    }();
    static const unsigned gate81 = [] {
      const char* v = std::getenv("SUPERROC_Q4_GATE81");
      return v && (*v == '1' || *v == '2') && !v[1] ? unsigned(*v - '0') : 0u;
    }();
    static const bool plain81 = [] {
      const char* v = std::getenv("SUPERROC_Q4_ROUTE74");
      return !v || !*v || *v == '0';
    }();
    const bool use81 = mapped67 && plain81;
    if (use81 && down81) {
      if (n_tiles > capacity)
        return false;
      plan->down_blocks = Q4Map81(tiles + n_tiles, counts, false, down81,
                                  schedule67 == 2, plan->down_wide81);
      if (!room(plan->down_blocks))
        return false;
      n_tiles += plan->down_blocks;
    } else if (!append_blocks(64, (c.hidden_size + 127) / 128,
                              &plan->down_blocks)) {
      return false;
    }
    plan->pair_offset = n_tiles;
    static const bool pair64 = RoutePlanEnvExact1("SUPERROC_FN_PF_PAIR64");
    const bool eligible = (c.hidden_size == 2048 && c.expert_ff == 512) ||
                          (c.hidden_size == 2560 && c.expert_ff == 640);
    plan->mapped_pair_rows = pair64 && eligible ? 64U : 128U;
    if (use81 && gate81) {
      if (n_tiles > capacity)
        return false;
      plan->pair_blocks = Q4Map81(tiles + n_tiles, counts, true, gate81,
                                  schedule67 == 2, plan->gate_wide81);
      if (!room(plan->pair_blocks))
        return false;
      n_tiles += plan->pair_blocks;
    } else if (!append_blocks(plan->mapped_pair_rows, (c.expert_ff + 63) / 64,
                              &plan->pair_blocks)) {
      return false;
    }
    static const bool split = RoutePlanEnvExact1("SUPERROC_Q4_SPLIT_TAIL");
    if (split && !pair64 && c.hidden_size == 2048 && c.expert_ff == 512) {
      auto* first = tiles + plan->pair_offset;
      auto* last = first + plan->pair_blocks;
      auto* it = first;
      while (it != last) {
        const auto code = static_cast<std::uint32_t>(*it);
        const auto remain = counts[code & 1023U] - (code >> 16) * 128U;
        if (remain > 64) {
          it += 8;
          continue;
        }
        last -= 8;
        for (int j = 0; j < 8; ++j) {
          const auto tail =
              static_cast<std::uint32_t>(it[j]) + (code & 0xffff0000U);
          it[j] = last[j];
          last[j] = static_cast<std::int32_t>(tail);
        }
      }
      plan->pair_tail =
          static_cast<std::uint32_t>(first + plan->pair_blocks - last);
      plan->pair_blocks -= plan->pair_tail;
    }
    plan->mixed = true;
  }
  if (plan->mixed) {
    // Listed above.
  } else if (n_tokens >= kWidePrefillRows &&
             plan->tile_rows == kRoutedTileRowsWide) {
    if (!append(64))
      return false;
    plan->tiles_64 = n_tiles - offset;
    plan->pair_offset = n_tiles;
    if (!append(128))
      return false;
    plan->pair_tiles = n_tiles - plan->pair_offset;
    if (kq_down && RoutePlanKqDownReg()) {
      constexpr std::uint32_t kLight = 64;
      plan->kqd_light_offset = n_tiles;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        if (counts[e] != 0 && counts[e] <= kLight) {
          if (!room(1))
            return false;
          tiles[n_tiles++] = static_cast<std::int32_t>(e);
        }
      }
      plan->kqd_light_tiles = n_tiles - plan->kqd_light_offset;
      plan->kqd_heavy_offset = n_tiles;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        if (counts[e] <= kLight) {
          continue;
        }
        for (std::uint32_t j = 0; j < (counts[e] + 127) / 128; ++j) {
          if (!room(1))
            return false;
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      plan->kqd_heavy_tiles = n_tiles - plan->kqd_heavy_offset;
      plan->kqp_wide_offset = n_tiles;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + 63) / 128; ++j) {
          if (!room(1))
            return false;
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      plan->kqp_wide_tiles = n_tiles - plan->kqp_wide_offset;
      plan->kqp_tail_offset = n_tiles;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const std::uint32_t rest = counts[e] % 128;
        if (rest >= 1 && rest <= 64) {
          if (!room(1))
            return false;
          const std::uint32_t j = counts[e] / 128 * 2;
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      plan->kqp_tail_tiles = n_tiles - plan->kqp_tail_offset;
      plan->kqd_split = true;
    }
  } else {
    if (!append(plan->tile_rows))
      return false;
    plan->n_tiles = n_tiles - offset;
  }
  plan->written = n_tiles - offset;
  return n_tiles <= capacity;
}

/// Tiles a one-level map may hold: the 32-wide mixed plan of RouteHints.
inline std::size_t RoutePlanCapacity(std::size_t slots, const Config& c) {
  return 32 * RoutedTileCapacity(slots, c);
}

/// Two plans sit one after the other. Each mixed map may round a group up,
/// so a two-level model holds two one-level capacities.
inline std::size_t TwoLevelRoutePlanCapacity(std::size_t slots,
                                             const Config& c) {
  return 2 * RoutePlanCapacity(slots, c);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
