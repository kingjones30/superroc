#include "src/core/cancellable_gate.hpp"

#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <thread>

namespace {

using superroc::core::CancellableGate;

void Expect(bool ok, const char* why) {
  if (!ok) {
    std::cerr << why << '\n';
    std::exit(1);
  }
}

void TestCancellationDuringTeardown() {
  using namespace std::chrono_literals;
  CancellableGate gate;
  auto active = gate.Acquire({}, nullptr);
  std::promise<void> entered;
  std::promise<void> released;
  auto checking = entered.get_future();
  auto ready = released.get_future();
  std::thread teardown([&] {
    checking.wait();
    active.reset();
    released.set_value();
  });
  // A connection check can need a resource held until the previous stream
  // releases its lease. The timeout prevents a regression hanging the suite.
  bool saw_release = false;
  std::string error;
  const auto cancelled = gate.Acquire(
      [&] {
        entered.set_value();
        saw_release = ready.wait_for(2s) == std::future_status::ready;
        return true;
      },
      &error);
  teardown.join();
  Expect(saw_release, "a cancellation callback blocked active stream teardown");
  Expect(!cancelled && error == "audio request cancelled while queued",
         "a cancellation must win over a newly available slot");
  Expect(gate.Acquire({}, nullptr).has_value(), "queue stalled after cancel");
}

void TestThrowingChecksReleaseTickets() {
  CancellableGate gate;
  for (int i = 0; i < 20; ++i) {
    try {
      gate.Acquire([]() -> bool { throw std::runtime_error("cancel probe"); },
                   nullptr);
      Expect(false, "cancellation probe was dropped");
    } catch (const std::runtime_error& e) {
      Expect(std::string(e.what()) == "cancel probe", "wrong exception");
    }
  }
  Expect(gate.Acquire({}, nullptr).has_value(), "queue stalled after throw");
}

}  // namespace

int main() {
  TestCancellationDuringTeardown();
  TestThrowingChecksReleaseTickets();
  std::cout << "cancellable gate tests passed\n";
}
