// Host check of BuildRoutePlan: one level writes the tiles of the old
// RouteHints body; two levels split that map by expert without overlap.
#include "src/models/qwen38_flash_next/kernels/rocm/route_plan.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/route67.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace rocm = qfn::rocm;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

qfn::Config TestConfig() {
  qfn::Config c;
  c.num_layers = 40;
  c.hidden_size = 2048;
  c.expert_ff = 512;
  c.num_experts = 256;
  c.num_experts_used = 8;
  c.num_experts_file = 8;
  return c;
}

// The RouteHints body that wrote tiles_host_ before the plan split. Copied
// here as the reference for a one-level map.
std::uint32_t OldBuild(std::int32_t* tiles, const std::uint32_t* counts,
                       const qfn::Config& c, std::uint32_t n_tokens,
                       std::uint32_t used, bool fp4_mapped, bool kq_down,
                       bool prefill_phase) {
  std::uint32_t n_tiles = 0;
  const std::uint32_t tile_rows =
      rocm::RoutedTileRows(static_cast<std::size_t>(n_tokens) * used, c);
  const auto append = [&](std::uint32_t rows) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0; j < (counts[e] + rows - 1) / rows; ++j) {
        tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
    }
  };
  bool mixed = false;
  if (fp4_mapped && n_tokens >= rocm::kWidePrefillRows &&
      c.num_experts <= 1024 && tile_rows == rocm::kRoutedTileRowsWide) {
    const char* s = std::getenv("SUPERROC_Q4_ROUTE67");
    unsigned schedule67 = 0;
    if (s && (*s == '1' || *s == '2') && !s[1] &&
        !rocm::RoutePlanEnvExact1("SUPERROC_FN_PF_PAIR64") &&
        !rocm::RoutePlanEnvExact1("SUPERROC_Q4_SPLIT_TAIL"))
      schedule67 = static_cast<unsigned>(*s - '0');
    const bool mapped67 = schedule67 && prefill_phase && !kq_down &&
                          c.hidden_size == 2048 && c.expert_ff == 512 &&
                          c.num_experts == 256 && c.num_layers == 40 &&
                          used == 8;
    const auto append_blocks = [&](std::uint32_t rows,
                                   std::uint32_t row_tiles) {
      if (mapped67) {
        const bool pair = rows == 128;
        const unsigned mode =
            schedule67 == 2 ? rocm::RoutePlanPp98Mode(pair) : 0;
        unsigned small = 0;
        const auto written =
            mode ? rocm::Q4Map98(tiles + n_tiles, counts, pair, mode, small)
                 : rocm::Q4Map67(tiles + n_tiles, counts, rows, row_tiles,
                                 schedule67 == 2);
        n_tiles += written;
        return written;
      }
      const std::uint32_t begin = n_tiles;
      std::uint32_t full = 0;
      std::uint32_t light = 0;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const std::uint32_t r = counts[e];
        full += r / rows;
        light += r % rows != 0 ? 1U : 0U;
      }
      const std::uint32_t total = full + light;
      std::uint32_t e_full = 0;
      std::uint32_t j_full = 0;
      std::uint32_t e_light = 0;
      std::uint32_t done_full = 0;
      std::uint32_t done_light = 0;
      const auto next_full = [&] {
        while (e_full < c.num_experts && j_full >= counts[e_full] / rows) {
          ++e_full;
          j_full = 0;
        }
        return e_full | ((j_full++) << 16);
      };
      const auto next_light = [&] {
        while (e_light < c.num_experts && counts[e_light] % rows == 0) {
          ++e_light;
        }
        const std::uint32_t tile = e_light | ((counts[e_light] / rows) << 16);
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
      return n_tiles - begin;
    };
    const char* down_v = std::getenv("SUPERROC_Q4_DOWN81");
    const unsigned down81 =
        down_v && (*down_v == '1' || *down_v == '2') && !down_v[1] &&
                rocm::RoutePlanEnvExact1("SUPERROC_FN_PF_DOWN_HALF2") &&
                !rocm::RoutePlanEnvExact1("SUPERROC_FN_PF_MAPPED_BK4") &&
                !rocm::RoutePlanEnvExact1("SUPERROC_Q4_STRIPE")
            ? unsigned(*down_v - '0')
            : 0u;
    const char* gate_v = std::getenv("SUPERROC_Q4_GATE81");
    const unsigned gate81 =
        gate_v && (*gate_v == '1' || *gate_v == '2') && !gate_v[1]
            ? unsigned(*gate_v - '0')
            : 0u;
    const char* route74 = std::getenv("SUPERROC_Q4_ROUTE74");
    const bool plain81 = !route74 || !*route74 || *route74 == '0';
    const bool use81 = mapped67 && plain81;
    unsigned down_wide = 0;
    unsigned gate_wide = 0;
    std::uint32_t down_blocks =
        use81 && down81 ? rocm::Q4Map81(tiles, counts, false, down81,
                                        schedule67 == 2, down_wide)
                        : append_blocks(64, (c.hidden_size + 127) / 128);
    if (use81 && down81)
      n_tiles = down_blocks;
    const std::uint32_t pair_offset = n_tiles;
    const bool pair64 = rocm::RoutePlanEnvExact1("SUPERROC_FN_PF_PAIR64");
    const bool eligible = (c.hidden_size == 2048 && c.expert_ff == 512) ||
                          (c.hidden_size == 2560 && c.expert_ff == 640);
    const std::uint32_t mapped_pair_rows = pair64 && eligible ? 64U : 128U;
    std::uint32_t pair_blocks = 0;
    if (use81 && gate81) {
      pair_blocks = rocm::Q4Map81(tiles + n_tiles, counts, true, gate81,
                                  schedule67 == 2, gate_wide);
      n_tiles += pair_blocks;
    } else {
      pair_blocks = append_blocks(mapped_pair_rows, (c.expert_ff + 63) / 64);
    }
    const bool split = rocm::RoutePlanEnvExact1("SUPERROC_Q4_SPLIT_TAIL");
    if (split && !pair64 && c.hidden_size == 2048 && c.expert_ff == 512) {
      auto* first = tiles + pair_offset;
      auto* last = first + pair_blocks;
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
    }
    mixed = true;
  }
  if (mixed) {
  } else if (n_tokens >= rocm::kWidePrefillRows &&
             tile_rows == rocm::kRoutedTileRowsWide) {
    append(64);
    append(128);
    if (kq_down && rocm::RoutePlanKqDownReg()) {
      constexpr std::uint32_t kLight = 64;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        if (counts[e] != 0 && counts[e] <= kLight) {
          tiles[n_tiles++] = static_cast<std::int32_t>(e);
        }
      }
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        if (counts[e] <= kLight) {
          continue;
        }
        for (std::uint32_t j = 0; j < (counts[e] + 127) / 128; ++j) {
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + 63) / 128; ++j)
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const std::uint32_t rest = counts[e] % 128;
        if (rest >= 1 && rest <= 64) {
          const std::uint32_t j = counts[e] / 128 * 2;
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
    }
  } else {
    append(tile_rows);
  }
  return n_tiles;
}

using TileKey = std::pair<std::uint32_t, std::uint32_t>;

void AddKeys(const std::int32_t* tiles, std::uint32_t n,
             std::map<TileKey, int>* keys) {
  for (std::uint32_t i = 0; i < n; ++i) {
    const auto code = static_cast<std::uint32_t>(tiles[i]);
    (*keys)[{code & 1023U, code >> 16}] += 1;
  }
}

std::vector<std::uint32_t> RandomCounts(std::uint32_t n_tokens,
                                        std::uint32_t used,
                                        std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::uint32_t> counts(256, 0);
  std::uniform_int_distribution<std::uint32_t> expert(0, 255);
  for (std::uint32_t i = 0; i < n_tokens * used; ++i) {
    counts[expert(rng)] += 1;
  }
  return counts;
}

void CheckOneLevel(const qfn::Config& c, std::uint32_t n_tokens,
                   std::uint32_t seed, std::uint32_t capacity) {
  const auto counts = RandomCounts(n_tokens, c.num_experts_used, seed);
  std::vector<std::int32_t> old_tiles(capacity, 0);
  std::vector<std::int32_t> new_tiles(capacity, 0);
  const std::uint32_t old_n =
      OldBuild(old_tiles.data(), counts.data(), c, n_tokens, c.num_experts_used,
               true, false, true);
  rocm::RoutePlan plan;
  Require(rocm::BuildRoutePlan(new_tiles.data(), capacity, 0, counts.data(), c,
                               n_tokens, c.num_experts_used, true, false, true,
                               &plan),
          "one-level plan exceeded the tile capacity");
  Require(plan.written == old_n, "one-level plan wrote a different tile count");
  for (std::uint32_t i = 0; i < old_n; ++i) {
    Require(new_tiles[i] == old_tiles[i],
            "one-level plan wrote a different tile");
  }
  Require(plan.written <= capacity, "one-level plan passed the capacity");
}

void CheckTwoLevels(const qfn::Config& c, std::uint32_t n_tokens,
                    std::uint32_t seed, std::uint32_t high,
                    std::uint32_t capacity) {
  const auto counts = RandomCounts(n_tokens, c.num_experts_used, seed);
  std::vector<std::int32_t> one(capacity, 0);
  const std::uint32_t one_n = OldBuild(one.data(), counts.data(), c, n_tokens,
                                       c.num_experts_used, true, false, true);
  std::vector<std::uint32_t> low_counts = counts;
  std::vector<std::uint32_t> high_counts = counts;
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    if (e < high)
      low_counts[e] = 0;
    else
      high_counts[e] = 0;
  }
  std::vector<std::int32_t> tiles(capacity, 0);
  rocm::RoutePlan low;
  rocm::RoutePlan high_plan;
  Require(rocm::BuildRoutePlan(tiles.data(), capacity, 0, low_counts.data(), c,
                               n_tokens, c.num_experts_used, true, false, true,
                               &low),
          "low plan exceeded the tile capacity");
  Require(rocm::BuildRoutePlan(
              tiles.data(), capacity, low.written, high_counts.data(), c,
              n_tokens, c.num_experts_used, true, false, true, &high_plan),
          "high plan exceeded the tile capacity");
  const std::uint32_t total = low.written + high_plan.written;
  Require(total <= capacity, "two-level maps passed the capacity");
  std::map<TileKey, int> one_keys;
  std::map<TileKey, int> two_keys;
  AddKeys(one.data(), one_n, &one_keys);
  AddKeys(tiles.data(), total, &two_keys);
  Require(one_keys.size() == two_keys.size(),
          "two-level maps cover a different (expert, tile) set");
  for (const auto& [key, n] : one_keys) {
    Require(two_keys[key] == n,
            "two-level maps do not cover a one-level (expert, tile) once");
  }
  for (std::uint32_t i = 0; i < low.written; ++i) {
    const auto e = static_cast<std::uint32_t>(tiles[i]) & 1023U;
    Require(e >= high, "a high expert stands in the low plan");
  }
  for (std::uint32_t i = 0; i < high_plan.written; ++i) {
    const auto e = static_cast<std::uint32_t>(tiles[low.written + i]) & 1023U;
    Require(e < high, "a low expert stands in the high plan");
  }
}

}  // namespace

int main() {
  try {
    const qfn::Config c = TestConfig();
    const std::uint32_t tokens[] = {96, 512, 2048, 8192};
    for (std::uint32_t n_tokens : tokens) {
      const std::size_t slots =
          static_cast<std::size_t>(n_tokens) * c.num_experts_used;
      const auto one_cap =
          static_cast<std::uint32_t>(rocm::RoutePlanCapacity(slots, c));
      const auto two_cap =
          static_cast<std::uint32_t>(rocm::TwoLevelRoutePlanCapacity(slots, c));
      for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        CheckOneLevel(c, n_tokens, seed, one_cap);
        CheckTwoLevels(c, n_tokens, seed, 128, two_cap);
      }
    }
    std::cout << "route_plan_test PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "route_plan_test FAIL: " << e.what() << "\n";
    return 1;
  }
}
