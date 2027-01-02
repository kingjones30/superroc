#pragma once

#include <chrono>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <utility>

#include "src/models/minicpmo/speech/sampling.hpp"
#include "src/models/minicpmo/speech/token2wav.hpp"

namespace superroc::models::minicpmo {

using AudioSink = std::function<void(std::span<const float>)>;
using VoiceCancelled = std::function<bool()>;

struct VoiceTiming {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = Clock::now();
  Clock::duration talker{}, render{}, setup{};
  long long first_row = -1, first_codes = -1, first_sound = -1;
  std::size_t codes = 0, samples = 0;

  static long long Ms(Clock::duration elapsed) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed)
        .count();
  }
  long long Elapsed() const { return Ms(Clock::now() - start); }
};

template<class Talker, class Renderer>
class VoiceSequence {
public:
  VoiceSequence(Talker& talker, Renderer& renderer, std::uint32_t seed,
                AudioSink output, VoiceCancelled cancelled,
                VoiceTiming* timing = nullptr)
      : talker_(talker),
        renderer_(renderer),
        output_(std::move(output)),
        cancelled_(std::move(cancelled)),
        timing_(timing) {
    talker_.Start({}, seed);
  }

  void Push(speech::Id id, std::span<const float> row) {
    if (closed_ || row.size() != speech::kHidden)
      throw std::invalid_argument("Expected one hidden row for a live voice.");
    if (Cancelled())
      return;
    ids_.push_back(id);
    rows_.insert(rows_.end(), row.begin(), row.end());
    if (ids_.size() == (started_ ? 10 : 5))
      Generate(false);
  }

  void Finish() {
    if (closed_ || Cancelled())
      return;
    closed_ = true;
    if (started_ || !ids_.empty())
      Generate(true);
  }

private:
  bool Cancelled() {
    if (cancelled_ && cancelled_()) {
      closed_ = aborted_ = true;
      return true;
    }
    return false;
  }

  void Generate(bool final) {
    auto begin = VoiceTiming::Clock::now();
    talker_.Push(ids_, rows_);
    started_ = true;
    talker_.Next({.mode = speech::Mode::kSimplex, .final = final}, nullptr, {},
                 [&](speech::Id code) {
                   if (timing_) {
                     timing_->talker += VoiceTiming::Clock::now() - begin;
                     if (!timing_->codes)
                       timing_->first_codes = timing_->Elapsed();
                     ++timing_->codes;
                   }
                   const bool more = !Cancelled() && Emit(code);
                   begin = VoiceTiming::Clock::now();
                   return more;
                 });
    if (timing_)
      timing_->talker += VoiceTiming::Clock::now() - begin;
    ids_.clear();
    rows_.clear();
    if (final && !aborted_ && !Cancelled())
      for (const auto& tail : stream_.Push({}, true))
        Render(tail);
  }

  bool Emit(speech::Id code) {
    for (const auto& piece : stream_.Push({&code, 1}, false))
      if (!Render(piece))
        return false;
    return true;
  }

  bool Render(const speech::Piece& piece) {
    if (Cancelled())
      return false;
    const auto begin = VoiceTiming::Clock::now();
    renderer_.RenderInto(piece, pcm_);
    if (timing_)
      timing_->render += VoiceTiming::Clock::now() - begin;
    if (Cancelled())
      return false;
    output_(pcm_);
    if (timing_) {
      if (!pcm_.empty() && !timing_->samples)
        timing_->first_sound = timing_->Elapsed();
      timing_->samples += pcm_.size();
    }
    return !Cancelled();
  }

  Talker& talker_;
  Renderer& renderer_;
  AudioSink output_;
  VoiceCancelled cancelled_;
  VoiceTiming* timing_;
  speech::CodeStream stream_{15};
  std::vector<float> pcm_;
  std::vector<speech::Id> ids_;
  std::vector<float> rows_;
  bool closed_ = false, started_ = false, aborted_ = false;
};

// The first request either preempts a pending warm-up or waits for one
// already in progress. Loading files itself never holds this lock.
class VoiceWarmup {
public:
  void BeforeRequest() {
    std::lock_guard lock(mutex_);
    requested_ = true;
  }

  template<class Run>
  void IfIdle(Run run) {
    std::lock_guard lock(mutex_);
    if (!requested_)
      run();
  }

private:
  std::mutex mutex_;
  bool requested_ = false;
};

struct VoiceAssets {
  void Warm();
  std::map<std::string, std::shared_ptr<speech::Token2Wav>> weights;
  std::unique_ptr<speech::Talker> idle;
};

// The loader builds a private set. Only the scheduler adopts it and uses
// the live bank. Destruction joins an outstanding async load.
struct VoiceBank {
  VoiceAssets assets;
  std::shared_ptr<VoiceWarmup> warmup = std::make_shared<VoiceWarmup>();
  std::future<VoiceAssets> loading;
  static VoiceAssets Load(const std::filesystem::path& directory,
                          const std::vector<std::string>& voices);
  std::unique_ptr<speech::Talker> Take(const std::filesystem::path& directory);
};

std::shared_ptr<const std::vector<float>> ReadRecording(
    const std::filesystem::path& path);

class Voice {
public:
  Voice(VoiceBank& bank, const std::filesystem::path& directory,
        const std::string& name, std::uint32_t seed, AudioSink output,
        VoiceCancelled cancelled, VoiceTiming& timing);
  void Push(speech::Id id, std::span<const float> row);
  void Finish();

private:
  VoiceBank& bank_;
  std::unique_ptr<speech::Talker> talker_;
  std::shared_ptr<speech::Token2Wav> weights_;
  speech::SoundStream renderer_;
  VoiceSequence<speech::Talker, speech::SoundStream> sequence_;
};

}  // namespace superroc::models::minicpmo
