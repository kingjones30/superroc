#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace superroc::models::minicpmo::speech {

using Id = std::int32_t;
enum class Mode { kReply, kSimplex, kDuplex };

struct Generation {
  Mode mode = Mode::kReply;
  bool final = true;
  bool greedy = false;
  // Zero uses the maker's budget for the selected mode.
  std::uint32_t draws = 0;
  // Fixed-length silent startup pass only.
  bool suppress_eos = false;
};

struct Trace {
  std::vector<float> input, layer1, layer20, norm, logits, scores;
};

class Talker {
public:
  explicit Talker(const std::filesystem::path& file);
  ~Talker();
  // This checkpoint carries voice in the LLM rows and Token2Wav prompt.
  // No separate speaker rows are accepted.
  void Start(std::span<const float> voice = {}, std::uint32_t seed = 0);
  void Push(std::span<const Id> ids, std::span<const float> hidden);
  // Consumes queued text. Optional forced draws replay reference prefixes.
  // A sink sees each accepted code before the next draw. False stops the turn.
  std::vector<Id> Next(Generation options = {}, Trace* trace = nullptr,
                       std::span<const Id> forced = {},
                       const std::function<bool(Id)>& sink = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::minicpmo::speech
