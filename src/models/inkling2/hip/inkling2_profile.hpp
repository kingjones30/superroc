// Host-side brackets for one Inkling 2 decode token.
// SUPERROC_INK_PROFILE=<pos> times that position; unset or 0 leaves the
// decode step unchanged (no events, no extra launches).
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_PROFILE_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_PROFILE_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace superroc::hip {

enum class InkProfGroup : int {
  kProjections = 0,
  kAttention = 1,
  kConvs = 2,
  kNormsMix = 3,
  kRouter = 4,
  kExperts = 5,
  kControl = 6,
  kHead = 7,
  kOther = 8,
  kCount = 9
};

inline const char* InkProfGroupName(InkProfGroup group) {
  switch (group) {
    case InkProfGroup::kProjections:
      return "projections";
    case InkProfGroup::kAttention:
      return "attention";
    case InkProfGroup::kConvs:
      return "convs";
    case InkProfGroup::kNormsMix:
      return "norms_mix";
    case InkProfGroup::kRouter:
      return "router";
    case InkProfGroup::kExperts:
      return "experts";
    case InkProfGroup::kControl:
      return "control";
    case InkProfGroup::kHead:
      return "head";
    case InkProfGroup::kOther:
      return "other";
    default:
      return "unknown";
  }
}

/// Decode position to bracket, or -1 when profiling is off.
inline int InkProfilePos() {
  static const int pos = [] {
    const char* env = std::getenv("SUPERROC_INK_PROFILE");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) {
      return -1;
    }
    char* end = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value < 0 || value > 1000000L) {
      return -1;
    }
    return static_cast<int>(value);
  }();
  return pos;
}

/// hipEvent spans for one token. Each Launch* that enqueues one kernel is
/// counted with Kern(). Device copies are counted with Copy() and timed in
/// whichever span is open (the decode step opens kOther around them).
/// Events are created in the constructor, before Begin(), so creation is
/// outside the measured interval.
class InkDecodeProfile {
public:
  static constexpr int kSlots = 128;
  static constexpr int kGroups = static_cast<int>(InkProfGroup::kCount);
  // A multi-row verify pass opens ~170-190 spans per visit (per-row stage
  // brackets times 8 rows plus the rows-family spans), so 48 visits need
  // ~9k events; 16k leaves headroom. Events are created before Begin().
  static constexpr int kPool = 16384;

  explicit InkDecodeProfile(hipStream_t stream) : stream_(stream) {
    for (int i = 0; i < kPool; ++i) {
      hipEvent_t event = nullptr;
      if (hipEventCreate(&event) != hipSuccess) {
        std::fprintf(stderr, "INKFUSE_PROFILE event create failed at %d\n", i);
        pool_[i] = nullptr;
        break;
      }
      pool_[i] = event;
      pool_n_ = i + 1;
    }
  }

  ~InkDecodeProfile() {
    for (int i = 0; i < pool_n_; ++i) {
      if (pool_[i] != nullptr) {
        (void)hipEventDestroy(pool_[i]);
      }
    }
  }

  InkDecodeProfile(const InkDecodeProfile&) = delete;
  InkDecodeProfile& operator=(const InkDecodeProfile&) = delete;

  /// Drain the stream, then start the host clock. Call once, before the
  /// embedding launch, so wall_ms is idle-GPU to drained step.
  void Begin() {
    if (began_) {
      return;
    }
    (void)hipStreamSynchronize(stream_);
    host_start_ = std::chrono::steady_clock::now();
    began_ = true;
  }

  void Open(InkProfGroup group, int slot) {
    if (!began_) {
      Begin();
    }
    if (open_ && group == group_ && slot == slot_) {
      return;
    }
    Boundary();
    spans_.push_back(Span{static_cast<int>(group), slot, 0, 0});
    labels_.push_back("");
    group_ = group;
    slot_ = slot;
    open_ = true;
  }

  void Kern(int n = 1) {
    if (!open_ || spans_.empty() || n <= 0) {
      return;
    }
    spans_.back().kernels += n;
  }

  /// Fine per-launch split. Null by default: when
  /// SUPERROC_INK_FINE_PROFILE is not "1" this is a no-op and the spans
  /// (and every group ms) are bit-identical to the unfine run. When on,
  /// it closes the current span and opens a new one with the same
  /// group/slot, so group totals do not move and each launch's time is
  /// the span dt printed as an fspan line with its label.
  void Split(const char* label) {
    if (!open_ || spans_.empty() || !FineOn()) {
      return;
    }
    Boundary();
    spans_.push_back(Span{static_cast<int>(group_), slot_, 0, 0});
    labels_.push_back(label != nullptr ? label : "");
  }

  static bool FineOn() {
    static const bool on = [] {
      const char* env = std::getenv("SUPERROC_INK_FINE_PROFILE");
      return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return on;
  }

  void Copy() {
    if (!open_ || spans_.empty()) {
      return;
    }
    spans_.back().copies += 1;
  }

  void End() {
    if (!began_ || ended_) {
      return;
    }
    Boundary();
    const auto enqueued = std::chrono::steady_clock::now();
    (void)hipStreamSynchronize(stream_);
    const auto done = std::chrono::steady_clock::now();
    ended_ = true;
    const double host_ms =
        std::chrono::duration<double, std::milli>(enqueued - host_start_)
            .count();
    const double wall_ms =
        std::chrono::duration<double, std::milli>(done - host_start_).count();
    Publish(host_ms, wall_ms);
  }

private:
  struct Span {
    int group = 0;
    int slot = -1;
    int kernels = 0;
    int copies = 0;
  };

  void Boundary() {
    if (used_ >= pool_n_ || pool_[used_] == nullptr) {
      if (!truncated_) {
        std::fprintf(stderr, "INKFUSE_PROFILE event pool exhausted at %d\n",
                     used_);
        truncated_ = true;
      }
      return;
    }
    if (hipEventRecord(pool_[used_], stream_) != hipSuccess) {
      std::fprintf(stderr, "INKFUSE_PROFILE event record failed\n");
    }
    ++used_;
  }

  void Publish(double host_ms, double wall_ms) {
    int kern[kSlots][kGroups]{};
    int copies[kSlots]{};
    double ms[kSlots][kGroups]{};
    int token_kern[kGroups]{};
    double token_ms[kGroups]{};
    int token_copies = 0;
    int slot_kern[kSlots]{};
    double slot_ms[kSlots]{};
    int max_slot = -1;
    const int nspan = static_cast<int>(spans_.size());
    for (int i = 0; i < nspan; ++i) {
      float dt = 0.0F;
      if (i + 1 < used_ && pool_[i] != nullptr && pool_[i + 1] != nullptr) {
        (void)hipEventElapsedTime(&dt, pool_[i], pool_[i + 1]);
      }
      const Span& span = spans_[i];
      if (span.group < 0 || span.group >= kGroups) {
        continue;
      }
      token_kern[span.group] += span.kernels;
      token_ms[span.group] += static_cast<double>(dt);
      token_copies += span.copies;
      if (span.slot >= 0 && span.slot < kSlots) {
        kern[span.slot][span.group] += span.kernels;
        ms[span.slot][span.group] += static_cast<double>(dt);
        copies[span.slot] += span.copies;
        slot_kern[span.slot] += span.kernels;
        slot_ms[span.slot] += static_cast<double>(dt);
        if (span.slot > max_slot) {
          max_slot = span.slot;
        }
      }
    }
    int total_kern = 0;
    double total_gpu = 0.0;
    for (int g = 0; g < kGroups; ++g) {
      total_kern += token_kern[g];
      total_gpu += token_ms[g];
    }
    std::printf(
        "INKFUSE_PROFILE token kernels=%d copies=%d gpu_ms=%.4f "
        "host_enqueue_ms=%.4f wall_ms=%.4f spans=%d truncated=%d\n",
        total_kern, token_copies, total_gpu, host_ms, wall_ms, nspan,
        truncated_ ? 1 : 0);
    for (int g = 0; g < kGroups; ++g) {
      std::printf("INKFUSE_PROFILE group %s kernels=%d gpu_ms=%.4f\n",
                  InkProfGroupName(static_cast<InkProfGroup>(g)), token_kern[g],
                  token_ms[g]);
    }
    std::vector<int> per_slot;
    per_slot.reserve(static_cast<std::size_t>(max_slot + 1));
    for (int s = 0; s <= max_slot; ++s) {
      if (slot_kern[s] == 0 && copies[s] == 0) {
        continue;
      }
      per_slot.push_back(slot_kern[s]);
      std::printf(
          "INKFUSE_PROFILE slot %d kernels=%d copies=%d gpu_ms=%.4f "
          "proj_k=%d proj_ms=%.4f attn_k=%d attn_ms=%.4f "
          "conv_k=%d conv_ms=%.4f norm_k=%d norm_ms=%.4f "
          "route_k=%d route_ms=%.4f exp_k=%d exp_ms=%.4f "
          "ctrl_k=%d ctrl_ms=%.4f other_k=%d other_ms=%.4f\n",
          s, slot_kern[s], copies[s], slot_ms[s], kern[s][0], ms[s][0],
          kern[s][1], ms[s][1], kern[s][2], ms[s][2], kern[s][3], ms[s][3],
          kern[s][4], ms[s][4], kern[s][5], ms[s][5], kern[s][6], ms[s][6],
          kern[s][8], ms[s][8]);
    }
    if (!per_slot.empty()) {
      std::sort(per_slot.begin(), per_slot.end());
      const int n = static_cast<int>(per_slot.size());
      std::printf(
          "INKFUSE_PROFILE slots_with_launches=%d min_kernels=%d "
          "median_kernels=%d max_kernels=%d\n",
          n, per_slot.front(), per_slot[static_cast<std::size_t>(n / 2)],
          per_slot.back());
    }
    if (FineOn()) {
      const int nspan = static_cast<int>(spans_.size());
      for (int i = 0; i < nspan; ++i) {
        float dt = 0.0F;
        if (i + 1 < used_ && pool_[i] != nullptr && pool_[i + 1] != nullptr) {
          (void)hipEventElapsedTime(&dt, pool_[i], pool_[i + 1]);
        }
        const Span& span = spans_[i];
        const char* label =
            i < static_cast<int>(labels_.size()) ? labels_[i].c_str() : "";
        std::printf(
            "INKFUSE_PROFILE fspan %d group=%d slot=%d kernels=%d ms=%.4f "
            "label=%s\n",
            i, span.group, span.slot, span.kernels, static_cast<double>(dt),
            label);
      }
    }
    std::fflush(stdout);
  }

  hipStream_t stream_ = nullptr;
  hipEvent_t pool_[kPool]{};
  int pool_n_ = 0;
  int used_ = 0;
  std::vector<Span> spans_;
  std::vector<std::string> labels_;
  std::chrono::steady_clock::time_point host_start_{};
  InkProfGroup group_ = InkProfGroup::kOther;
  int slot_ = -1;
  bool open_ = false;
  bool began_ = false;
  bool ended_ = false;
  bool truncated_ = false;
};

inline void InkProfOpen(InkDecodeProfile* profile, InkProfGroup group,
                        int slot) {
  if (profile != nullptr) {
    profile->Open(group, slot);
  }
}

inline void InkProfKern(InkDecodeProfile* profile, int n = 1) {
  if (profile != nullptr) {
    profile->Kern(n);
  }
}

inline void InkProfCopy(InkDecodeProfile* profile) {
  if (profile != nullptr) {
    profile->Copy();
  }
}

inline void InkProfSplit(InkDecodeProfile* profile, const char* label) {
  if (profile != nullptr) {
    profile->Split(label);
  }
}

inline void InkProfEnd(InkDecodeProfile* profile) {
  if (profile != nullptr) {
    profile->End();
  }
}

/// Owns the profile object for one decode step. Construction (event pool)
/// happens before Begin().
class InkProfileHold {
public:
  InkProfileHold(hipStream_t stream, bool enabled) {
    if (enabled) {
      profile_ = new InkDecodeProfile(stream);
    }
  }
  ~InkProfileHold() { delete profile_; }
  InkProfileHold(const InkProfileHold&) = delete;
  InkProfileHold& operator=(const InkProfileHold&) = delete;
  InkDecodeProfile* get() const { return profile_; }

private:
  InkDecodeProfile* profile_ = nullptr;
};

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_PROFILE_HPP_
