// A signal ends a program behind the work its GPU has, at most a time limit
// later, and still as that signal. Child processes stand in for the program and
// a sleep for the pass.
#include "src/core/stop_behind_pass.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <initializer_list>
#include <thread>

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

int failures = 0;
int mark[2];

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
    ++failures;
  }
}

void ShortPass() {
  std::this_thread::sleep_for(300ms);
  (void)!::write(mark[1], "p", 1);
}

void EndlessPass() {
  for (;;)
    ::pause();
}

struct End {
  int status{0};
  bool pass_done{false};
  std::chrono::milliseconds took{0};
};

// Starts a program that installs `finish`, sends it `signals` 150 ms apart and
// waits for its end. `before` runs in the child first, `body` instead of the
// endless main loop.
End Run(void (*finish)(), std::chrono::milliseconds limit,
        std::initializer_list<int> signals, void (*before)() = nullptr,
        void (*body)() = EndlessPass) {
  int ready[2];
  if (::pipe(mark) != 0 || ::pipe(ready) != 0)
    std::perror("pipe");
  const pid_t child = ::fork();
  if (child == 0) {
    if (before != nullptr)
      before();
    superroc::core::StopBehindRunningPass(finish, limit);
    (void)!::write(ready[1], "r", 1);
    body();
    ::_exit(0);
  }
  char byte = 0;
  (void)!::read(ready[0], &byte, 1);
  const auto start = Clock::now();
  bool first = true;
  for (const int signal : signals) {
    if (!first)
      std::this_thread::sleep_for(150ms);
    first = false;
    (void)::kill(child, signal);
  }
  End end;
  (void)::waitpid(child, &end.status, 0);
  end.took = std::chrono::duration_cast<std::chrono::milliseconds>(
      Clock::now() - start);
  ::close(mark[1]);
  end.pass_done = ::read(mark[0], &byte, 1) == 1;
  ::close(mark[0]);
  ::close(ready[0]);
  ::close(ready[1]);
  return end;
}

bool EndedBy(const End& end, int signal) {
  return WIFSIGNALED(end.status) && WTERMSIG(end.status) == signal;
}

void TestEndsBehindThePass() {
  for (const int signal : {SIGINT, SIGTERM, SIGHUP}) {
    const End end = Run(ShortPass, 20s, {signal});
    Expect(EndedBy(end, signal), "the signal is what ended the program");
    Expect(end.pass_done, "the running pass was finished first");
    Expect(end.took < 10s, "nothing waits for the time limit");
  }
}

void TestTimeLimit() {
  const End end = Run(EndlessPass, 400ms, {SIGTERM});
  Expect(EndedBy(end, SIGTERM), "a pass without an end: still the signal");
  Expect(end.took >= 390ms && end.took < 10s, "it ends at the time limit");
}

void TestSecondSignal() {
  const End end = Run(EndlessPass, 40s, {SIGTERM, SIGINT});
  Expect(EndedBy(end, SIGINT), "the second signal ends the program");
  Expect(end.took < 10s, "and at once");
}

// nohup, and a shell that starts a program in the background.
void TestIgnoredSignalStaysIgnored() {
  const End end = Run(
      ShortPass, 20s, {SIGHUP}, [] { (void)std::signal(SIGHUP, SIG_IGN); },
      [] { std::this_thread::sleep_for(700ms); });
  Expect(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 0,
         "an ignored signal does not end the program");
  Expect(!end.pass_done, "and nobody waits for a pass");
}

// A fork has the handler but no thread that waits.
void TestForkEndsAtOnce() {
  const End end = Run(EndlessPass, 40s, {}, nullptr, [] {
    const pid_t child = ::fork();
    if (child == 0)
      EndlessPass();
    std::this_thread::sleep_for(50ms);
    (void)::kill(child, SIGTERM);
    int status = 0;
    (void)::waitpid(child, &status, 0);
    ::_exit(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM ? 0 : 1);
  });
  Expect(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 0,
         "a forked child ends by the first signal");
  Expect(end.took < 10s, "and at once");
}

void TestWithoutASignal() {
  const End end = Run(ShortPass, 20s, {}, nullptr, [] {});
  Expect(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 0,
         "a program that ends itself keeps its status");
}

}  // namespace

int main() {
  TestEndsBehindThePass();
  TestTimeLimit();
  TestSecondSignal();
  TestIgnoredSignalStaysIgnored();
  TestForkEndsAtOnce();
  TestWithoutASignal();
  if (failures != 0)
    return 1;
  std::printf("PASS\n");
  return 0;
}
