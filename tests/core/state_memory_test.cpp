// Memory for saved conversation states: a stand-in for the driver counts what
// is asked of it. A turn that saves the same states again must find them
// ready, nothing may be handed out twice, and nothing may be lost.
#include "src/core/hip/state_memory.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string_view>
#include <vector>

namespace {

using superroc::core::hip::StateMemory;

constexpr std::size_t kMb = std::size_t{1} << 20;
int failures = 0;

void Check(bool ok, std::string_view what) {
  if (ok)
    return;
  std::cerr << "FAIL " << what << '\n';
  ++failures;
}

struct Driver {
  std::map<void*, std::size_t> live;
  std::size_t calls{0};
  std::size_t syncs{0};
  std::size_t next{1};
  std::size_t limit{std::size_t{1} << 60};

  [[nodiscard]] std::size_t Held() const {
    std::size_t sum = 0;
    for (const auto& [data, bytes] : live)
      sum += bytes;
    return sum;
  }
  StateMemory Memory(std::size_t most) {
    return StateMemory(
        most,
        [this](void** out, std::size_t bytes) {
          ++calls;
          if (Held() + bytes > limit)
            return hipErrorOutOfMemory;
          *out = reinterpret_cast<void*>(next++ << 12);
          live[*out] = bytes;
          return hipSuccess;
        },
        [this](void* data) {
          Check(live.erase(data) == 1, "the driver gets back what it gave");
          return hipSuccess;
        },
        [this] {
          ++syncs;
          return hipSuccess;
        },
        [this] { return limit - Held(); });
  }
};

void* Take(StateMemory& memory, std::size_t bytes) {
  void* data = nullptr;
  Check(memory.Take(&data, bytes) == hipSuccess && data != nullptr, "a piece");
  return data;
}

void Turns() {
  Driver driver;
  {
    auto memory = driver.Memory(1024 * kMb);
    std::vector<void*> states = {Take(memory, 200 * kMb),
                                 Take(memory, 201 * kMb)};
    memory.Refill(true);
    Check(memory.spare_bytes() >= 401 * kMb, "a spare for each piece");
    const auto calls = driver.calls;
    states.push_back(Take(memory, 203 * kMb));
    states.push_back(Take(memory, 204 * kMb));
    Check(driver.calls == calls, "the next turn asks the driver for nothing");
    Check(driver.syncs == 0, "new pieces need no wait");
    Check(std::set<void*>(states.begin(), states.end()).size() == 4,
          "nothing is handed out twice");
    // A state that goes leaves its piece here; the device may still read it.
    Check(memory.Give(states[0]) == hipSuccess, "given back");
    const std::size_t before = driver.calls;
    void* again = Take(memory, 199 * kMb);
    Check(again == states[0] && driver.calls == before && driver.syncs == 1,
          "the piece of a state that went is used again after a wait");
    states[0] = again;
    // Another conversation with small states: the large spares go.
    memory.Refill(true);
    void* small = Take(memory, 20 * kMb);
    memory.Refill(true);
    Check(memory.spare_bytes() < 30 * kMb, "spares that fit nothing go");
    memory.Refill(true);
    Check(memory.spare_bytes() != 0, "a turn without copies changes nothing");
    memory.Refill(false);
    Check(memory.spare_bytes() == 0, "without room nothing is kept");
    for (void* state : states)
      Check(memory.Give(state) == hipSuccess, "given back");
    Check(
        memory.Give(small) == hipSuccess && memory.Give(nullptr) == hipSuccess,
        "given back");
    Check(memory.spare_bytes() <= 1024 * kMb, "the bound holds");
  }
  Check(driver.live.empty(), "everything goes back to the driver");
}

void Limits() {
  Driver driver;
  {
    auto memory = driver.Memory(300 * kMb);
    void* a = Take(memory, 200 * kMb);
    void* b = Take(memory, 200 * kMb);
    memory.Refill(true);
    Check(memory.spare_bytes() <= 300 * kMb, "Refill keeps to the bound");
    bool asked = false;
    void* c = Take(memory, 90 * kMb);
    memory.Refill(true, [&asked] { return asked = true; });
    Check(asked && memory.spare_bytes() == 0, "a request ends the refill");
    // The spares give way when the driver has no memory left.
    memory.Refill(true);
    void* d = Take(memory, 100 * kMb);
    memory.Refill(true);
    Check(memory.spare_bytes() != 0, "a spare");
    driver.limit = driver.Held();
    void* e = nullptr;
    Check(memory.Take(&e, 60 * kMb) == hipSuccess, "a spare gives way");
    void* f = nullptr;
    Check(memory.Take(&f, 900 * kMb) != hipSuccess && f == nullptr,
          "no memory is an error");
    // A device that is nearly full gets no spares.
    driver.limit = driver.Held() + StateMemory::kLeaveBytes + 90 * kMb;
    memory.Refill(true);
    Check(memory.spare_bytes() < 100 * kMb, "room is left on the device");
    // Small pieces and strangers pass through.
    driver.limit = std::size_t{1} << 60;
    void* tiny = Take(memory, kMb);
    Check(driver.live[tiny] == kMb, "small pieces are not rounded");
    for (void* piece : {a, b, c, d, e, tiny})
      Check(memory.Give(piece) == hipSuccess, "given back");
    Check(!driver.live.contains(tiny), "small pieces go back at once");
  }
  Check(driver.live.empty(), "everything goes back to the driver");
  Driver plain;
  {
    auto off = plain.Memory(0);
    void* a = Take(off, 200 * kMb);
    off.Refill(true);
    Check(plain.live.size() == 1 && plain.live[a] == 200 * kMb,
          "size 0 is the driver itself");
    Check(off.Give(a) == hipSuccess && plain.live.empty(), "at once");
  }
}

void Random() {
  Driver driver;
  {
    auto memory = driver.Memory(700 * kMb);
    std::mt19937 rng(3);
    std::map<void*, std::size_t> held;
    for (int step = 0; step < 20000; ++step) {
      const auto act = rng() % 10;
      if (act < 5) {
        const std::size_t bytes = 1 + rng() % (300 * kMb);
        void* data = Take(memory, bytes);
        Check(held.emplace(data, bytes).second, "a piece has one owner");
        Check(driver.live.contains(data) && driver.live[data] >= bytes,
              "a piece is large enough");
      } else if (act < 9 && !held.empty()) {
        auto at = held.begin();
        std::advance(at, static_cast<std::ptrdiff_t>(rng() % held.size()));
        Check(memory.Give(at->first) == hipSuccess, "given back");
        held.erase(at);
      } else {
        memory.Refill(rng() % 4 != 0);
      }
      if (memory.spare_bytes() > 700 * kMb)
        Check(false, "the bound holds");
    }
    for (const auto& [data, bytes] : held)
      Check(memory.Give(data) == hipSuccess, "given back");
  }
  Check(driver.live.empty(), "everything goes back to the driver");
}

}  // namespace

int main() {
  Turns();
  Limits();
  Random();
  if (failures == 0)
    std::cout << "PASS\n";
  return failures == 0 ? 0 : 1;
}
