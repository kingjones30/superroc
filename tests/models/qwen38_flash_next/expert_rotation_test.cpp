#include "src/models/qwen38_flash_next/kernels/rocm/expert_rotation.hpp"

using namespace superroc::models::qwen38_flash_next::rocm;

// Compare the blocks consumed in order, including both pipeline slots,
// against an independent group-by-group walk.
static bool check(int count, int expert, int stage, int slots) {
  const int offset = expert_block_offset(count, expert);
  int pending[2] = {};
  for (int i = 0; i < slots; ++i)
    pending[i] = rotated_block(i * stage, offset, count);
  bool seen[80] = {};
  for (int base = 0; base < count; base += stage) {
    const int slot = (base / stage) % slots;
    for (int j = 0; j < stage; ++j) {
      const int b = base + j;
      const int expected =
          count % 8 == 0 ? ((b / 8 + 3 * expert) % (count / 8)) * 8 + b % 8 : b;
      const int actual = pending[slot] + j;
      if (actual != expected || seen[actual])
        return false;
      seen[actual] = true;
    }
    const int next = base + slots * stage;
    if (next < count)
      pending[slot] = rotated_block(next, offset, count);
  }
  return true;
}

int main() {
  if (expert_block_offset(0, 5) != 0)
    return 1;
  // K/32 for Qwen4 down, Flash-Next down, Qwen4 and Flash-Next gate/up,
  // plus a single full group and a partial group.
  constexpr int counts[] = {16, 20, 64, 80, 8, 4};
  for (int expert = 0; expert < 512; ++expert) {
    for (int count : counts) {
      if (!check(count, expert, 2, 1) || !check(count, expert, 2, 2) ||
          !check(count, expert, 4, 1))
        return 2;
    }
  }
  return 0;
}
