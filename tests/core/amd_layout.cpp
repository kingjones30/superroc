#include <array>
#include <cstdio>

#include "src/core/amd/target.hpp"
#include "src/core/amd/wmma_layout.hpp"

template <unsigned Wave, bool Forward>
bool verify() {
  constexpr unsigned groups = Wave / 16, slots = 16 / groups;
  using Vec = std::array<int, slots>;
  std::array<Vec, Wave> data{};
  auto index = [](unsigned lane, unsigned slot, bool native) {
    const unsigned row =
        native ? (lane / 16) * slots + slot : slot * groups + lane / 16;
    return int(row * 16 + lane % 16);
  };
  for (unsigned l = 0; l < Wave; ++l)
    for (unsigned i = 0; i < slots; ++i) data[l][i] = index(l, i, !Forward);
  for (unsigned l = 0; l < Wave; ++l) {
    auto result = superroc::amd::wmma::reorder<Wave, Forward>(
        data[l], l, [&](int, unsigned mask, unsigned src) {
          unsigned remote =
              src ^ ((mask / 16) * (Forward ? slots / groups : 1));
          return data[l ^ mask][remote];
        });
    for (unsigned i = 0; i < slots; ++i)
      if (result[i] != index(l, i, Forward)) return false;
  }
  return true;
}
int main() {
  using namespace superroc::amd;
  static_assert(Matches(SUPERROC_COMPILED_TARGET ":xnack-"));
  static_assert(!Matches(SUPERROC_COMPILED_TARGET "0"));
  static_assert(!Matches("gfx942") && !Matches("") &&
                !Matches("prefix" SUPERROC_COMPILED_TARGET));
  if (!verify<32, true>() || !verify<32, false>() || !verify<64, true>() ||
      !verify<64, false>())
    return 1;
  std::puts("PASS " SUPERROC_COMPILED_TARGET
            " target and 1024 fragment positions");
}
