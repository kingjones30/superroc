#include <array>
#include <cstdio>
#include <cstdlib>

#include "src/core/amd/target.hpp"
#include "src/core/amd/wmma_layout.hpp"

// The runtime's defaults for shared memory follow this.
static_assert(superroc::amd::Integrated("gfx1103") &&
              superroc::amd::Integrated("gfx1150") &&
              superroc::amd::Integrated("gfx1151") &&
              superroc::amd::Integrated("gfx1152"));
static_assert(!superroc::amd::Integrated("gfx1100") &&
              !superroc::amd::Integrated("gfx1101") &&
              !superroc::amd::Integrated("gfx1102") &&
              !superroc::amd::Integrated("gfx1200") &&
              !superroc::amd::Integrated("gfx1201"));

// Record the registers each lane actually sends, then replay each shuffle
// from its peer. Do not derive the peer's register from the implementation.
template<unsigned Wave>
using Tile = std::array<std::array<int, 256 / Wave>, Wave>;

template<unsigned Wave, bool Forward>
Tile<Wave> exchange_tile(const Tile<Wave>& input) {
  constexpr unsigned slots = 256 / Wave;
  constexpr unsigned exchanges = slots - slots / (Wave / 16);
  std::array<std::array<int, exchanges>, Wave> sent{};
  std::array<std::array<unsigned, exchanges>, Wave> masks{};
  Tile<Wave> output{};
  for (unsigned pass = 0; pass < 2; ++pass) {
    for (unsigned lane = 0; lane < Wave; ++lane) {
      unsigned op = 0;
      output[lane] = superroc::amd::wmma::reorder<Wave, Forward>(
          input[lane], lane, [&](int value, unsigned mask, unsigned) {
            if (op >= exchanges || mask >= Wave)
              std::abort();
            unsigned i = op++;
            if (!pass) {
              sent[lane][i] = value;
              masks[lane][i] = mask;
              return 0;
            }
            if (masks[lane ^ mask][i] != mask)
              std::abort();
            return sent[lane ^ mask][i];
          });
      if (op != exchanges)
        std::abort();
    }
  }
  return output;
}

template<unsigned Wave>
bool verify() {
  // Independent table from the RDNA 4 ISA, section 7.12, dense WMMA results.
  constexpr unsigned first_row[] = {0, 8, 4, 12};
  Tile<Wave> interleaved{}, native{};
  for (unsigned l = 0; l < Wave; ++l) {
    for (unsigned i = 0; i < 256 / Wave; ++i) {
      interleaved[l][i] = 16 * (i * (Wave / 16) + l / 16) + l % 16;
      native[l][i] = 16 * (first_row[l / 16] + i) + l % 16;
    }
  }
  return exchange_tile<Wave, true>(interleaved) == native &&
         exchange_tile<Wave, false>(native) == interleaved;
}

// Column zero of amd_matrix.hip case 0. The old permutation used the row 8
// product (-55) with the row 4 bias (65), giving 10 instead of 21.
bool wave64_regression() {
  constexpr unsigned first_row[] = {0, 8, 4, 12};
  Tile<64> c{};
  for (unsigned group = 0; group < 4; ++group)
    for (unsigned i = 0; i < 4; ++i)
      c[16 * group][i] = 17 * (4 * i + group) - 3;
  auto d = exchange_tile<64, true>(c);
  for (unsigned group = 0; group < 4; ++group)
    for (unsigned i = 0; i < 4; ++i) {
      const int row = first_row[group] + i;
      for (int k = 0; k < 16; ++k)
        d[16 * group][i] +=
            ((row * 7 + k * 3 + row * k) % 15 - 7) * ((k * 5) % 13 - 6);
    }
  const int got = exchange_tile<64, false>(d)[0][1];
  if (got != 21)
    std::fprintf(stderr, "FAIL wave=64 case=0 row=4 col=0 expected=21 got=%d\n",
                 got);
  return got == 21;
}

int main() {
  using namespace superroc::amd;
  static_assert(Matches(SUPERROC_COMPILED_TARGET ":xnack-"));
  static_assert(!Matches(SUPERROC_COMPILED_TARGET "0"));
  static_assert(!Matches("gfx942") && !Matches("") &&
                !Matches("prefix" SUPERROC_COMPILED_TARGET));
  if (!wave64_regression() || !verify<32>() || !verify<64>())
    return 1;
  std::puts("PASS " SUPERROC_COMPILED_TARGET
            " target and 1024 fragment positions");
}
