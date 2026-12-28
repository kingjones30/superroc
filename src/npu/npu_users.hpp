// A count of the users of something one process shares, for example the rows
// that a prompt pass holds while the NPU takes part: more than one executor
// of the process can use it at a time.
#ifndef SUPERROC_NPU_NPU_USERS_HPP_
#define SUPERROC_NPU_NPU_USERS_HPP_

#include <atomic>

namespace superroc::npu {

// Every user adds one once it is there, and takes one away when it goes. The
// last one to go is told so, because only then may what they share be turned
// off: a user that is still there keeps it.
class UserCount {
public:
  UserCount() = default;
  UserCount(const UserCount&) = delete;
  UserCount& operator=(const UserCount&) = delete;

  // One more user. Called once, after everything of that user has succeeded,
  // so that a user that stops on the way takes nothing away later.
  void Add() { users_.fetch_add(1, std::memory_order_relaxed); }

  // One user goes. True when it was the last one.
  bool Remove() { return users_.fetch_sub(1, std::memory_order_relaxed) == 1; }

  int Count() const { return users_.load(std::memory_order_relaxed); }

private:
  std::atomic<int> users_{0};
};

}  // namespace superroc::npu

#endif  // SUPERROC_NPU_NPU_USERS_HPP_
