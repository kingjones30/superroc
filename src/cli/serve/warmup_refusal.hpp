// The plain words the server prints when a model loaded but cannot answer.
#ifndef SUPERROC_SERVER_WARMUP_REFUSAL_HPP_
#define SUPERROC_SERVER_WARMUP_REFUSAL_HPP_

#include <string>
#include <string_view>

namespace superroc::server {

// The one line a refused start prints on the terminal: why the model cannot
// answer, and the two ways out of it. The reason is written without its own
// full stop, so the line never carries two of them.
inline std::string WarmupRefusal(std::string_view reason) {
  std::string text(reason);
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    text.clear();
  } else {
    text = text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
  }
  while (!text.empty() && text.back() == '.')
    text.pop_back();
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t'))
    text.pop_back();
  if (text.empty())
    text = "unknown error";
  return "Error: the model was loaded but cannot answer: " + text +
         ". Use another file of this model, or start with --no-warmup to serve "
         "it anyway.";
}

// Whether the short warm-up may run once more. Only the first failure is
// retried, and only when nothing else has already decided the start: a
// strict run, a signal, or a lost device.
inline bool RetryWarmup(int failures, bool strict, bool stop_requested,
                        bool device_lost) {
  if (failures != 1)
    return false;
  if (strict || stop_requested || device_lost)
    return false;
  return true;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_WARMUP_REFUSAL_HPP_
