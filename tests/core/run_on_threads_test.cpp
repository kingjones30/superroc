#include "src/core/run_on_threads.hpp"

#include <pthread.h>

#include <atomic>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void Expect(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}

/// Every job is done once, whatever number of threads ran.
std::size_t RunJobs(std::size_t threads) {
  std::vector<std::atomic<int>> done(1000);
  std::atomic<std::size_t> next{0};
  const std::size_t ran = superroc::core::RunOnThreads(threads, [&] {
    std::size_t index = 0;
    while ((index = next.fetch_add(1)) < done.size())
      done[index].fetch_add(1);
  });
  for (const auto& count : done)
    Expect(count.load() == 1, "every job is done exactly once");
  return ran;
}

void TestRunsOnAsManyAsAsked() {
  Expect(RunJobs(0) == 1, "the caller works when nobody was asked for");
  Expect(RunJobs(1) == 1, "one thread is the caller alone");
  Expect(RunJobs(8) == 8, "eight threads are the caller and seven more");
}

/// No stack of this size fits into the address space, so that every start of a
/// thread fails as it does on a machine that has none left.
void TestNoThreadLeft() {
  pthread_attr_t before{};
  pthread_attr_t huge{};
  Expect(pthread_getattr_default_np(&before) == 0 &&
             pthread_attr_init(&huge) == 0 &&
             pthread_attr_setstacksize(&huge, std::size_t{1} << 47) == 0 &&
             pthread_setattr_default_np(&huge) == 0,
         "threads can be made to fail");
  const std::size_t ran = RunJobs(8);
  Expect(pthread_setattr_default_np(&before) == 0, "threads work again");
  Expect(ran == 1, "the caller does all of it when no thread can start");
  Expect(RunJobs(4) == 4, "and has help again afterwards");
}

}  // namespace

int main() {
  try {
    TestRunsOnAsManyAsAsked();
    TestNoThreadLeft();
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
  return 0;
}
