#include "src/cli/quality_projection.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <string>

int main() try {
  using superroc::cli::capture::Project;
  auto check = [](bool ok) {
    if (!ok)
      throw std::runtime_error("v2 projection failed");
  };
  const std::array<float, 4> logits{1, 4, -1, 0};
  const std::array<int, 2> ids{3, 0};
  const auto p = Project(logits, ids, 2);
  const double z = std::exp(1.) + std::exp(4.) + std::exp(-1.) + 1;
  check(p.top == 1 && p.lp.size() == 3 &&
        std::abs(p.target + 1 + std::log(z)) < 1e-12);
  check(std::abs(p.lp[0] + std::log(z)) < 1e-12 &&
        std::abs(p.lp[1] - 1 + std::log(z)) < 1e-12);
  check(std::abs(std::exp(p.lp[2]) - (std::exp(4.) + std::exp(-1.)) / z) <
        1e-12);
  const auto tiny = Project(std::array<float, 4>{1000, 0, 0, 1000}, ids, 0);
  check(tiny.lp[2] == -1000 && tiny.top == 0 && tiny.target == tiny.lp[1]);
  auto reject = [&](auto x, std::array<int, 2> s, int t) {
    try {
      (void)Project(x, s, t);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid row accepted");
  };
  reject(logits, {0, 0}, 0);
  reject(logits, {-1, 2}, 0);
  reject(logits, {0, 4}, 1);
  reject(logits, ids, 4);
  for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity()}) {
    auto x = logits;
    x[1] = bad;
    reject(x, ids, 1);
  }
  std::cout << "PASS v2 probability projection\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
