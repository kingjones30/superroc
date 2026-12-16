#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>

#include "src/core/sampling.hpp"

namespace superroc::models::qwen38_flash_next::exact72 {

struct Entry {
  std::uint32_t id{UINT32_MAX};
  float raw{-std::numeric_limits<float>::infinity()};
  double adjusted{-std::numeric_limits<double>::infinity()};
  std::uint32_t generated{0}, repeated{0};
};
struct Report {
  Entry raw, chosen;
  std::array<Entry, 4> best{};
  std::uint64_t logits{14695981039346656037ULL};
  std::uint64_t history{14695981039346656037ULL};
};

inline void Mix(std::uint64_t& h, std::uint32_t v) {
  h = (h ^ v) * 1099511628211ULL;
}

// Read-only independent replay of CPU Penalize and PenaltyArgmaxPartialKernel.
// Preserve the FP64 intermediate after each step, including near ties.
// Visit tokens in ascending order, so equality keeps the lowest ID.
inline Report Rank(std::span<const float> logits,
                   std::span<const sampling::TokenPenalty> penalties,
                   const sampling::SamplingConfig& config,
                   std::uint32_t selected) {
  Report r;
  for (const auto& h : penalties) {
    Mix(r.history, h.token);
    Mix(r.history, h.generated_count);
    Mix(r.history, h.repeated);
  }
  auto it = penalties.begin();
  for (std::uint32_t id = 0; id < logits.size(); ++id) {
    const float raw = logits[id];
    Mix(r.logits, std::bit_cast<std::uint32_t>(raw));
    if (!std::isfinite(raw))
      continue;
    while (it != penalties.end() && it->token < id)
      ++it;
    Entry x{id, raw, raw};
    if (it != penalties.end() && it->token == id) {
      x.generated = it->generated_count;
      x.repeated = it->repeated;
      if (x.repeated && config.repeat_penalty != 1.F)
        x.adjusted = raw <= 0 ? double(raw) * config.repeat_penalty
                              : double(raw) / config.repeat_penalty;
      const volatile double frequency =
          double(config.frequency_penalty) * x.generated;
      x.adjusted -= frequency;
      if (x.generated)
        x.adjusted -= config.presence_penalty;
    }
    if (id == selected)
      r.chosen = x;
    if (raw > r.raw.raw)
      r.raw = x;
    if (x.adjusted <= r.best.back().adjusted)
      continue;
    std::size_t i = r.best.size() - 1;
    while (i && x.adjusted > r.best[i - 1].adjusted) {
      r.best[i] = r.best[i - 1];
      --i;
    }
    r.best[i] = x;
  }
  return r;
}

inline void Log(std::span<const float> logits,
                const sampling::SamplerState& sampler, std::size_t pos,
                std::uint32_t chosen, const char* origin) {
  const auto& cfg = sampler.config();
  const auto r = Rank(logits, sampler.penalties(), cfg, chosen);
  // One line per emitted decision. Never log proposed but rejected tokens
  // as committed or change the selected token when the shadow disagrees.
  char buf[1536];
  int used = std::snprintf(
      buf, sizeof(buf),
      "Q4_EXACT72 pos=%zu origin=%s chosen=%u logits=%016llx history=%016llx "
      "repeat=%.9g frequency=%.9g presence=%.9g gap=%.17g",
      pos, origin, chosen, static_cast<unsigned long long>(r.logits),
      static_cast<unsigned long long>(r.history), cfg.repeat_penalty,
      cfg.frequency_penalty, cfg.presence_penalty,
      r.best[0].adjusted - r.best[1].adjusted);
  const auto append = [&](const char* label, const Entry& a) {
    if (used < 0 || static_cast<std::size_t>(used) >= sizeof(buf))
      return;
    const int n =
        std::snprintf(buf + used, sizeof(buf) - used, " %s=%u,%.9g,%.17g,%u,%u",
                      label, a.id, a.raw, a.adjusted, a.generated, a.repeated);
    used = n < 0 ? -1 : used + n;
  };
  append("raw", r.raw);
  append("actual", r.chosen);
  append("a", r.best[0]);
  append("b", r.best[1]);
  append("c", r.best[2]);
  append("d", r.best[3]);
  if (used > 0 && static_cast<std::size_t>(used) < sizeof(buf))
    std::fprintf(stderr, "%s\n", buf);
  else
    std::fprintf(stderr, "Q4_EXACT72 error=format\n");
}
}  // namespace superroc::models::qwen38_flash_next::exact72
