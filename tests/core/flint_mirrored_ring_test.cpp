// Flint mirrored KV ring mapping unit test. CPU only, no model file.
// Exit 0 pass, 1 fail.
//
// A window layer holds 2R rows (R = window + largest prompt chunk, rounded
// up to a multiple of 1,280). Position p lives in slot p % R and in slot
// p % R + R, so a pass over [p0, p0 + b) with b <= R - window reads one
// linear piece [base, base + b). The sweep below simulates the mirrored
// writes and checks that every row a query may see is present exactly once
// in the linear reader range and holds the newest position at or before
// the query. The partial-mirror case below covers the prompt fast path: a
// prompt pass mirrors only its last window + 64 rows (64 = reserve for a
// cancelled draft), later passes mirror every row, and a refused draft steps
// back up to 64 rows without clearing slots.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include "core/model_config.hpp"

namespace {

int fails = 0;

void Expect(bool ok, const char* msg) {
  if (!ok) {
    ++fails;
    std::cerr << "FAIL flint_mirrored_ring_test: " << msg << '\n';
  }
}

superroc::core::ModelConfig FlintConfig() {
  superroc::core::ModelConfig cfg;
  cfg.architecture = "flint";
  cfg.flint = true;
  cfg.num_layers = 49;
  cfg.swa_window = 513;
  // 35 windowed layers of 49, as in the model file's pattern.
  for (std::uint32_t layer = 0; layer < 49; ++layer) {
    cfg.use_rope[layer] = (layer % 7U < 5U) ? 1U : 0U;
  }
  return cfg;
}

// Simulate sequential mirrored writes over [0, 5R) in passes of length b and
// verify the reader geometry after every pass.
void Sweep(std::uint32_t window, std::uint32_t ring, std::uint32_t b,
           const char* tag) {
  const std::uint32_t rows = 2U * ring;
  const std::uint32_t limit = 5U * ring;
  std::vector<std::int64_t> slot(rows, -1);
  auto mirror = [ring](std::uint32_t q) -> std::uint32_t {
    return q < ring ? q + ring : q - ring;
  };
  for (std::uint32_t p0 = 0; p0 < limit; p0 += b) {
    const std::uint32_t cur =
        p0 + b <= limit ? b : limit - p0;  // last pass may be short
    const std::uint32_t base =
        superroc::core::ModelConfig::MirroredRingBase(p0, rows, window, ring);
    if (base >= rows) {
      std::cerr << "FAIL flint_mirrored_ring_test: " << tag
                << " base out of range at p0=" << p0 << '\n';
      ++fails;
      return;
    }
    for (std::uint32_t r = 0; r < cur; ++r) {
      const std::uint32_t q = base + r;
      if (q >= rows) {
        std::cerr << "FAIL flint_mirrored_ring_test: " << tag
                  << " write out of range at p0=" << p0 << " r=" << r << '\n';
        ++fails;
        return;
      }
      slot[q] = p0 + r;
      slot[mirror(q)] = p0 + r;
    }
    for (std::uint32_t r = 0; r < cur; ++r) {
      const std::uint32_t p = p0 + r;
      const std::int64_t lo = static_cast<std::int64_t>(base + r) - window;
      const std::uint32_t lo_c = lo < 0 ? 0U : static_cast<std::uint32_t>(lo);
      const std::uint32_t hi = base + r;
      for (std::uint32_t s = lo_c; s < hi; ++s) {
        // The reader's linear range holds consecutive positions, so slot s
        // must hold exactly s - base + p0: the newest position at or before
        // p mapping to this slot pair (any other such position differs by a
        // multiple of R, and R > window puts the newer one past p).
        const std::int64_t want = static_cast<std::int64_t>(s) - base + p0;
        if (want < 0 || slot[s] != want) {
          std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " p=" << p
                    << " s=" << s << " holds " << slot[s] << " wants " << want
                    << '\n';
          ++fails;
          return;
        }
      }
      // Every visible row appears exactly once in the reader range.
      const std::uint32_t first = p < window ? 0U : p - window;
      for (std::uint32_t vp = first; vp < p; ++vp) {
        int seen = 0;
        for (std::uint32_t s = lo_c; s < hi; ++s) {
          if (slot[s] == static_cast<std::int64_t>(vp)) {
            ++seen;
          }
        }
        if (seen != 1) {
          std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " p=" << p
                    << " row " << vp << " seen " << seen << " times\n";
          ++fails;
          return;
        }
      }
    }
  }
}

// Check one query at head `h` (modelled as a pass start: base is the pass
// base, the reader range is [base - window, base)) against current slots.
// Used for rewound heads: a rewind writes nothing, so the check runs on the
// slots as they are.
void CheckHead(std::uint32_t h, const std::vector<std::int64_t>& slot,
               std::uint32_t window, std::uint32_t ring, const char* tag) {
  const std::uint32_t rows = 2U * ring;
  const std::uint32_t base =
      superroc::core::ModelConfig::MirroredRingBase(h, rows, window, ring);
  if (base >= rows) {
    std::cerr << "FAIL flint_mirrored_ring_test: " << tag
              << " head base out of range at h=" << h << '\n';
    ++fails;
    return;
  }
  const std::int64_t lo = static_cast<std::int64_t>(base) - window;
  const std::uint32_t lo_c = lo < 0 ? 0U : static_cast<std::uint32_t>(lo);
  for (std::uint32_t s = lo_c; s < base; ++s) {
    const std::int64_t want = static_cast<std::int64_t>(s) - base + h;
    if (want < 0 || slot[s] != want) {
      std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " h=" << h
                << " s=" << s << " holds " << slot[s] << " wants " << want
                << '\n';
      ++fails;
      return;
    }
  }
  const std::uint32_t first = h < window ? 0U : h - window;
  for (std::uint32_t vp = first; vp < h; ++vp) {
    int seen = 0;
    for (std::uint32_t s = lo_c; s < base; ++s) {
      if (slot[s] == static_cast<std::int64_t>(vp)) {
        ++seen;
      }
    }
    if (seen != 1) {
      std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " h=" << h
                << " row " << vp << " seen " << seen << " times\n";
      ++fails;
      return;
    }
  }
}

// One prompt pass with a partial mirror (only its last window + 64 rows get
// a second copy), then full-mirror passes of 1, 8 and P rows, then rewinds
// of up to 64 rows. 64 is the draft reserve: a rewind stays inside R -
// window, so stale slots sit above (first copies) or below (mirrors) every
// rewound query's reader range. P = 5120 is the longest real prompt pass;
// 5888 would break the caller rule b <= R - window under R = 6400.
void PartialPromptCase(std::uint32_t start, std::uint32_t window,
                       std::uint32_t ring, std::uint32_t prompt_rows,
                       const char* tag) {
  const std::uint32_t rows = 2U * ring;
  const std::uint32_t follow = prompt_rows;  // full-mirror pass behind it
  std::vector<std::int64_t> slot(rows, -1);
  auto mirror = [ring](std::uint32_t q) -> std::uint32_t {
    return q < ring ? q + ring : q - ring;
  };
  // Returns the pass base. Guards mirror the kernel shape audit
  // (store_start + batch <= max_context).
  auto write_pass = [&](std::uint32_t p0, std::uint32_t b,
                        bool partial) -> std::uint32_t {
    const std::uint32_t base =
        superroc::core::ModelConfig::MirroredRingBase(p0, rows, window, ring);
    if (base >= rows || static_cast<std::uint64_t>(base) + b > rows) {
      std::cerr << "FAIL flint_mirrored_ring_test: " << tag
                << " write out of range at p0=" << p0 << '\n';
      ++fails;
      return base;
    }
    const std::uint32_t tail = partial ? std::min(b, window + 64U) : b;
    const std::uint32_t from = base + b - tail;
    for (std::uint32_t r = 0; r < b; ++r) {
      const std::uint32_t q = base + r;
      slot[q] = p0 + r;
      if (q >= from) {
        slot[mirror(q)] = p0 + r;
      }
    }
    return base;
  };
  // Sweep-style check of sampled rows of one pass: the ends plus the rows
  // around the R and window regime boundaries inside the pass.
  auto check_pass = [&](std::uint32_t p0, std::uint32_t b, std::uint32_t base) {
    std::vector<std::uint32_t> rr = {0, 1, 2};
    if (b > 4) {
      rr.push_back(b - 2);
      rr.push_back(b - 1);
    } else {
      for (std::uint32_t r = 3; r < b; ++r) {
        rr.push_back(r);
      }
    }
    for (std::uint32_t m = (p0 + ring - 1U) / ring * ring; m < p0 + b;
         m += ring) {
      for (int d = -4; d <= 4; ++d) {
        const std::int64_t rd = static_cast<std::int64_t>(m - p0) + d;
        if (rd >= 0 && rd < static_cast<std::int64_t>(b)) {
          rr.push_back(static_cast<std::uint32_t>(rd));
        }
        const std::int64_t wd = static_cast<std::int64_t>(m + window - p0) + d;
        if (wd >= 0 && wd < static_cast<std::int64_t>(b)) {
          rr.push_back(static_cast<std::uint32_t>(wd));
        }
      }
    }
    for (std::uint32_t r : rr) {
      if (r >= b) {
        continue;
      }
      const std::uint32_t p = p0 + r;
      const std::int64_t lo = static_cast<std::int64_t>(base + r) - window;
      const std::uint32_t lo_c = lo < 0 ? 0U : static_cast<std::uint32_t>(lo);
      const std::uint32_t hi = base + r;
      for (std::uint32_t s = lo_c; s < hi; ++s) {
        const std::int64_t want = static_cast<std::int64_t>(s) - base + p0;
        if (want < 0 || slot[s] != want) {
          std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " p=" << p
                    << " s=" << s << " holds " << slot[s] << " wants " << want
                    << '\n';
          ++fails;
          return;
        }
      }
      const std::uint32_t first = p < window ? 0U : p - window;
      for (std::uint32_t vp = first; vp < p; ++vp) {
        int seen = 0;
        for (std::uint32_t s = lo_c; s < hi; ++s) {
          if (slot[s] == static_cast<std::int64_t>(vp)) {
            ++seen;
          }
        }
        if (seen != 1) {
          std::cerr << "FAIL flint_mirrored_ring_test: " << tag << " p=" << p
                    << " row " << vp << " seen " << seen << " times\n";
          ++fails;
          return;
        }
      }
    }
  };
  // Pre-roll: full-mirror single rows from 0 to the prompt start, unchecked
  // (the full-mirror sweep above already covers this traffic).
  for (std::uint32_t p = 0; p < start; ++p) {
    write_pass(p, 1, false);
    if (fails != 0) {
      return;
    }
  }
  std::uint32_t head = start;
  const std::uint32_t base = write_pass(head, prompt_rows, true);
  if (fails != 0) {
    return;
  }
  check_pass(head, prompt_rows, base);
  if (fails != 0) {
    return;
  }
  head += prompt_rows;
  CheckHead(head - 1, slot, window, ring, tag);
  CheckHead(head - 64, slot, window, ring, tag);
  if (fails != 0) {
    return;
  }
  // Passes of 1, 8 and P rows behind the prompt pass, each fully mirrored.
  const std::uint32_t sizes[3] = {1, 8, follow};
  for (std::uint32_t b : sizes) {
    const std::uint32_t pb = write_pass(head, b, false);
    if (fails != 0) {
      return;
    }
    check_pass(head, b, pb);
    if (fails != 0) {
      return;
    }
    head += b;
    CheckHead(head - 1, slot, window, ring, tag);
    CheckHead(head - 64, slot, window, ring, tag);
    if (fails != 0) {
      return;
    }
  }
  // A refused draft steps back up to 64 rows without clearing slots: every
  // rewound head must still see its rows exactly once.
  for (std::uint32_t k = 1; k <= 64; ++k) {
    CheckHead(head - k, slot, window, ring, tag);
    if (fails != 0) {
      return;
    }
  }
  // Recovery continues from the deepest rewind: 64 fully mirrored rows
  // overwrite the stale slots, then the head is whole again.
  const std::uint32_t rb = write_pass(head - 64, 64, false);
  if (fails != 0) {
    return;
  }
  check_pass(head - 64, 64, rb);
  if (fails != 0) {
    return;
  }
  for (std::uint32_t k = 1; k <= 64; ++k) {
    CheckHead(head - k, slot, window, ring, tag);
    if (fails != 0) {
      return;
    }
  }
}

}  // namespace

int main() {
  using superroc::core::ModelConfig;
  const ModelConfig flint = FlintConfig();

  Expect(flint.UsesMirroredKvRing(), "flint with windows uses mirror ring");
  Expect(!flint.UsesCompactKvLayout(),
         "flint keeps the non-compact layout flag");
  for (std::uint32_t layer = 0; layer < 49; ++layer) {
    const bool windowed = layer % 7U < 5U;
    Expect((flint.LayerSwaWindow(layer) != 0U) == windowed,
           "flint window pattern");
  }

  // R = window + largest prompt chunk, rounded up to 256.
  Expect(flint.MirroredRingRows(131072, 512) == 1280, "R(513 + 512) = 1280");
  Expect(flint.MirroredRingRows(131072, 255) == 1280, "R(513 + 255) = 1280");
  Expect(flint.MirroredRingRows(131072, 1) == 1280,
         "R rounds up to a whole turn");
  {
    // Four KV heads: ten blocks take runs of 128 keys in turn, so R is a
    // multiple of 1,280 and a slot keeps the block of its position.
    auto heads = flint;
    heads.num_key_value_heads = 4;
    const std::uint32_t ring = heads.MirroredRingRows(131072, 5120);
    Expect(ring == 6400, "R(513 + 5120) = 6400 at four KV heads");
    for (std::uint32_t pos = 0; pos < 5U * ring; pos += 97U) {
      const std::uint32_t slot =
          ModelConfig::MirroredRingBase(pos, 2U * ring, 513, ring);
      Expect(slot / 128U % 10U == pos / 128U % 10U && slot % 128U == pos % 128U,
             "slot and position share run place and block");
    }
  }
  // A context that already fits 2R rows stays linear as today.
  Expect(flint.MirroredRingRows(2048, 512) == 0, "2R >= max_context linear");
  Expect(flint.MirroredRingRows(2560, 512) == 0, "2R == max_context linear");

  // At 131072 tokens with chunk 512 the ring holds about a third of today.
  {
    const std::uint32_t ring = flint.MirroredRingRows(131072, 512);
    std::uint64_t ringed = 0;
    for (std::uint32_t layer = 0; layer < 49; ++layer) {
      ringed += flint.LayerSwaWindow(layer) != 0U ? 2ULL * ring : 131072ULL;
    }
    const std::uint64_t today = 49ULL * 131072ULL;
    Expect(ringed * 3ULL < today * 2ULL, "ring holds about a third");
    std::cout << "ring rows=" << ringed << " linear rows=" << today << '\n';
  }

  // Families without a Flint window never ring.
  {
    ModelConfig plain;
    plain.swa_window = 513;
    plain.use_rope[0] = 1U;
    Expect(!plain.UsesMirroredKvRing(), "non-flint never rings");
    Expect(plain.MirroredRingRows(131072, 512) == 0, "non-flint rows 0");
    ModelConfig mini;
    mini.flint = true;
    mini.minicpm5 = true;
    mini.num_layers = 32;
    mini.swa_window = 0;
    for (std::uint32_t layer = 0; layer < 32; ++layer) {
      mini.use_rope[layer] = 1U;
    }
    Expect(!mini.UsesMirroredKvRing(), "minicpm5 (no window) never rings");
    // The attention-only single ring is untouched by the Flint rule.
    ModelConfig glimmer;
    glimmer.attention_only = true;
    glimmer.num_layers = 52;
    glimmer.swa_window = 2048;
    glimmer.use_rope[0] = 1U;
    Expect(glimmer.UsesCompactKvLayout(), "attention-only stays compact");
    Expect(!glimmer.UsesMirroredKvRing(), "attention-only has no mirror");
    Expect(glimmer.MirroredRingRows(32768, 512) == 0, "glimmer rows 0");
    // Cohere 2 MoE reports windows through the same LayerSwaWindow.
    ModelConfig cohere;
    cohere.flint = true;
    cohere.cohere2moe = true;
    cohere.num_layers = 49;
    cohere.swa_window = 4096;
    for (std::uint32_t layer = 0; layer < 49; ++layer) {
      cohere.use_rope[layer] = 1U;
      cohere.swa_pattern[layer] = (layer % 4U != 0U) ? 1U : 0U;
    }
    Expect(cohere.UsesMirroredKvRing(), "cohere2moe rings");
    Expect(cohere.MirroredRingRows(131072, 512) == 5120,
           "cohere R(4096 + 512) = 5120");
  }

  // Base spot checks for R = 768, window 513 (rows 1536).
  constexpr std::uint32_t kWindow = 513;
  constexpr std::uint32_t kRing = 768;
  constexpr std::uint32_t kRows = 1536;
  Expect(ModelConfig::MirroredRingBase(0, kRows, kWindow, kRing) == 0,
         "p0 0 -> 0");
  Expect(ModelConfig::MirroredRingBase(767, kRows, kWindow, kRing) == 767,
         "p0 R-1 -> R-1");
  Expect(ModelConfig::MirroredRingBase(768, kRows, kWindow, kRing) == 768,
         "p0 R, s0 0 < window -> s0 + R");
  Expect(ModelConfig::MirroredRingBase(1281, kRows, kWindow, kRing) == 513,
         "p0 R + window, s0 == window -> s0");
  Expect(ModelConfig::MirroredRingBase(1536, kRows, kWindow, kRing) == 768,
         "p0 2R wraps to R");
  Expect(ModelConfig::MirroredRingBase(2049, kRows, kWindow, kRing) == 513,
         "p0 2R + window -> s0");
  Expect(ModelConfig::MirroredRingBase(3840, kRows, kWindow, kRing) == 768,
         "p0 5R wraps to R");
  // Linear layers keep today's layout through the same call.
  Expect(ModelConfig::MirroredRingBase(5000, 131072, kWindow, kRing) == 5000,
         "linear rows stay at p0");
  Expect(ModelConfig::MirroredRingBase(5000, kRows, kWindow, 0) == 5000,
         "ring 0 stays at p0");

  Sweep(kWindow, kRing, 1, "b=1");
  Sweep(kWindow, kRing, 8, "b=8");
  Sweep(kWindow, kRing, 255, "b=R-window");

  // Production geometry: R = 6400 (window 513 + 5120 rows, whole 1280-turn),
  // rows 12800. Spot checks of the wrap regimes first.
  Expect(ModelConfig::MirroredRingBase(0, 12800, 513, 6400) == 0,
         "R6400 p0 0 -> 0");
  Expect(ModelConfig::MirroredRingBase(6399, 12800, 513, 6400) == 6399,
         "R6400 p0 R-1 -> R-1");
  Expect(ModelConfig::MirroredRingBase(6400, 12800, 513, 6400) == 6400,
         "R6400 p0 R, s0 0 < window -> s0 + R");
  Expect(ModelConfig::MirroredRingBase(6913, 12800, 513, 6400) == 513,
         "R6400 p0 R + window -> s0");
  Expect(ModelConfig::MirroredRingBase(12800, 12800, 513, 6400) == 6400,
         "R6400 p0 2R wraps to R");
  // Partial-mirror prompt pass (5120 rows, only the last window + 64
  // mirrored), then passes of 1, 8 and 5120 rows behind it, then rewinds of
  // up to 64 rows, at every wrap regime alignment.
  const std::uint32_t kStarts[] = {0,    400,  1280,  5823,  6399,  6400,
                                   6401, 6913, 12000, 12800, 19200, 20000};
  for (std::uint32_t s : kStarts) {
    PartialPromptCase(s, 513, 6400, 5120, "partial-R6400");
    if (fails != 0) {
      break;
    }
  }

  if (fails != 0) {
    std::cerr << "FAIL flint_mirrored_ring_test: " << fails << " failures\n";
    return 1;
  }
  std::cout << "PASS flint_mirrored_ring_test\n";
  return 0;
}
