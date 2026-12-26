#include "tests/testing/parallel_ranges.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using superroc::test::DotRows;
using superroc::test::ParallelRanges;
using superroc::test::RoutedReferences;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

void TestRangesCoverOnce() {
  for (const std::size_t threads : {1U, 2U, 7U, 16U}) {
    for (const std::size_t count : {0U, 1U, 2U, 5U, 63U, 64U, 65U, 1000U}) {
      std::vector<std::atomic<int>> hits(count);
      ParallelRanges(
          count,
          [&](std::size_t begin, std::size_t end) {
            Expect(begin < end && end <= count, "a range is empty or too long");
            for (std::size_t i = begin; i < end; ++i)
              ++hits[i];
          },
          threads);
      for (const auto& hit : hits)
        Expect(hit == 1, "every element is visited once");
    }
  }
}

void TestLowestErrorIsPassedOn() {
  for (const std::size_t threads : {1U, 8U}) {
    std::string what;
    try {
      ParallelRanges(
          1000,
          [](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
              if (i >= 300)
                throw std::runtime_error(std::to_string(i));
            }
          },
          threads);
    } catch (const std::exception& error) {
      what = error.what();
    }
    Expect(what == "300", "the error of the lowest range is passed on");
  }
}

// Bit for bit what a plain loop gives, for row counts around the eight rows
// that DotRows takes at a time.
void TestReferencesMatchPlainLoop() {
  std::mt19937 random(5);
  // Values of very different size: with even ones F64 holds every partial sum
  // exactly, and any order of the additions would give the same bits.
  std::uniform_real_distribution<float> mantissa(-2.0F, 2.0F);
  std::uniform_int_distribution<int> exponent(-20, 20);
  const auto value = [&] {
    const float v = mantissa(random);
    return std::ldexp(v, exponent(random));
  };
  std::size_t order_matters = 0;
  constexpr std::size_t k = 333, experts = 5, used = 2;
  const std::vector<std::int32_t> ids{0, 4, 2, 2, 1, 3, 0, 1, 4, 3, 2, 0};
  for (const std::size_t m : {1U, 7U, 8U, 9U, 31U}) {
    std::vector<float> weights(experts * m * k), x(ids.size() / used * k);
    for (float& v : weights)
      v = value();
    for (float& v : x)
      v = value();
    const auto refs =
        RoutedReferences(weights.data(), ids, used, m, k, x.data());
    Expect(refs.size() == ids.size() * m, "one reference per slot and row");
    for (std::size_t s = 0; s < ids.size(); ++s) {
      for (std::size_t row = 0; row < m; ++row) {
        const auto term = [&](std::size_t i) {
          return static_cast<double>(weights[(ids[s] * m + row) * k + i]) *
                 x[s / used * k + i];
        };
        double plain = 0.0, backwards = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          plain += term(i);
          backwards += term(k - 1 - i);
        }
        order_matters += plain != backwards;
        Expect(std::memcmp(&plain, &refs[s * m + row], sizeof(double)) == 0,
               "a reference differs from the plain loop");
      }
    }
  }
  Expect(order_matters > 100, "the values do not show the order of a sum");
}

}  // namespace

int main() {
  TestRangesCoverOnce();
  TestLowestErrorIsPassedOn();
  TestReferencesMatchPlainLoop();
  std::cout << "parallel_ranges_test PASS\n";
  return 0;
}
