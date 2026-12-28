// The count of the users of a value of the whole process (UserCount), as
// QwNpu keeps the rows that a prompt pass holds while the NPU takes part:
// more than one executor of the process can be on it, and only the last one
// to go clears it.
#include "src/npu/npu_users.hpp"

#include <cstdint>
#include <iostream>

namespace {

int failures_count = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::cerr << "FAIL " << __func__ << ":" << __LINE__ << ": " #cond \
                << std::endl;                                           \
      ++failures_count;                                                 \
    }                                                                   \
  } while (false)

// What QwNpu does: the value goes on once a Create has succeeded, and goes
// off when the last user lets it go. One that stops before it is there adds
// nothing, so there is nothing for it to take away later.
void Take(::superroc::npu::UserCount& users, std::uint32_t& rows,
          std::uint32_t value) {
  rows = value;
  users.Add();
}

void LetGo(::superroc::npu::UserCount& users, std::uint32_t& rows) {
  if (users.Remove()) {
    rows = 0;
  }
}

}  // namespace

int main() {
  // Two executors of the process are on it; one goes, the value stays.
  {
    std::uint32_t prompt_rows = 0;
    ::superroc::npu::UserCount users;
    Take(users, prompt_rows, 4096);
    Take(users, prompt_rows, 4096);
    CHECK(users.Count() == 2);
    LetGo(users, prompt_rows);
    CHECK(users.Count() == 1);
    CHECK(prompt_rows == 4096);
    std::cout << (prompt_rows == 4096 ? "ok " : "FAIL ")
              << "one of two users goes, the value stays" << std::endl;
  }

  // The last one goes, and the value is cleared.
  {
    std::uint32_t prompt_rows = 0;
    ::superroc::npu::UserCount users;
    Take(users, prompt_rows, 4096);
    Take(users, prompt_rows, 4096);
    LetGo(users, prompt_rows);
    LetGo(users, prompt_rows);
    CHECK(users.Count() == 0);
    CHECK(prompt_rows == 0);
    std::cout << (prompt_rows == 0 ? "ok " : "FAIL ")
              << "the last user goes, the value is cleared" << std::endl;
  }

  // A user that is refused adds nothing: the ones that are there keep the
  // value until the last of them goes.
  {
    std::uint32_t prompt_rows = 0;
    ::superroc::npu::UserCount users;
    Take(users, prompt_rows, 512);
    Take(users, prompt_rows, 512);
    // No Add for the one that stops on the way, so no Remove for it either.
    CHECK(users.Count() == 2);
    LetGo(users, prompt_rows);
    CHECK(prompt_rows == 512);
    LetGo(users, prompt_rows);
    CHECK(users.Count() == 0);
    CHECK(prompt_rows == 0);
    std::cout << (prompt_rows == 0 ? "ok " : "FAIL ")
              << "a user that took nothing away leaves the value to the rest"
              << std::endl;
  }

  if (failures_count != 0) {
    std::cout << "FAILURES: " << failures_count << std::endl;
    return 1;
  }
  std::cout << "all checks passed" << std::endl;
  return 0;
}
