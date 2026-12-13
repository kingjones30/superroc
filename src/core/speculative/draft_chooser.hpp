#ifndef SUPERROC_CORE_SPECULATIVE_DRAFT_CHOOSER_HPP_
#define SUPERROC_CORE_SPECULATIVE_DRAFT_CHOOSER_HPP_

#include <cstdint>
#include <optional>

namespace superroc::speculative {

struct DraftChooserConfig {
  // Proposer steps between probes of the non-incumbent drafter.
  std::uint32_t probe_steps{32};
  // EMA smoothing in (0, 1]; values outside fall back to the default.
  float ema_alpha{0.2F};
};

/// Picks which of two drafters proposes the next step. Plain host code:
/// the caller reports each verified proposer step's accepted count, and
/// the chooser keeps an EMA of accepted tokens per step per drafter.
/// Drafter 0 starts as the incumbent; after `probe_steps` proposer steps
/// the next choice is a probe of the other drafter, after which the
/// higher EMA is the incumbent (ties keep the incumbent).
class DraftChooser {
public:
  explicit DraftChooser(DraftChooserConfig config = {}) : config_(config) {
    if (config_.probe_steps == 0) {
      config_.probe_steps = 32;
    }
    if (!(config_.ema_alpha > 0.0F && config_.ema_alpha <= 1.0F)) {
      config_.ema_alpha = 0.2F;
    }
  }

  /// Index (0 or 1) of the drafter that proposes next.
  [[nodiscard]] std::uint32_t Choose() const noexcept {
    return probing_ ? 1U - incumbent_ : incumbent_;
  }

  /// True when the next choice is a probe of the non-incumbent.
  [[nodiscard]] bool Probing() const noexcept { return probing_; }

  /// Index of the incumbent drafter (the probe target is 1 - incumbent).
  [[nodiscard]] std::uint32_t Incumbent() const noexcept { return incumbent_; }

  /// The EMA for a drafter, or nothing before its first observed step.
  [[nodiscard]] std::optional<float> Ema(std::uint32_t drafter) const noexcept {
    return ema_[drafter & 1U];
  }

  /// Records one verified step proposed by `drafter` (the value Choose()
  /// returned for that step) with `accepted` accepted draft tokens.
  void Observe(std::uint32_t drafter, std::uint32_t accepted) noexcept {
    const std::uint32_t index = drafter & 1U;
    const float value = static_cast<float>(accepted);
    if (ema_[index].has_value()) {
      *ema_[index] += config_.ema_alpha * (value - *ema_[index]);
    } else {
      ema_[index] = value;
    }
    if (probing_) {
      probing_ = false;
      steps_since_probe_ = 0;
      const std::uint32_t other = 1U - index;
      if (ema_[other].has_value() && *ema_[index] > *ema_[other]) {
        incumbent_ = index;
      }
      return;
    }
    ++steps_since_probe_;
    if (steps_since_probe_ >= config_.probe_steps) {
      probing_ = true;
    }
  }

  void Reset() noexcept {
    ema_[0].reset();
    ema_[1].reset();
    incumbent_ = 0;
    probing_ = false;
    steps_since_probe_ = 0;
  }

private:
  DraftChooserConfig config_;
  std::optional<float> ema_[2];
  std::uint32_t incumbent_{0};
  std::uint32_t steps_since_probe_{0};
  bool probing_{false};
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_DRAFT_CHOOSER_HPP_
