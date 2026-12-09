// gemma4_lookup.cpp — implementation of gemma4_lookup.hpp.
//
// The index chains the occurrences of every key: head_ maps a key to the end
// of its most recent occurrence, prev_[end] to the end of the previous one.
// A key is the last kKeyTokens tokens before the occurrence's continuation,
// so an occurrence ending at `end` proposes committed[end...].

#include "src/models/gemma4/gemma4_lookup.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace superroc::models::gemma4 {

void Gemma4Lookup::Clear() {
  ClearIndex();
  request_start_ = kNoResume;
}

void Gemma4Lookup::BeginRequest() {
  resume_ = kNoResume;
  request_start_ = kNoResume;
}

bool Gemma4Lookup::Step(std::size_t position) {
  if (request_start_ != kNoResume) {
    return true;
  }
  request_start_ = position;
  return false;
}

void Gemma4Lookup::Observe(std::size_t start, std::size_t proposed,
                           std::size_t accepted) {
  resume_ = 2 * accepted < proposed ? kNoResume : start + accepted;
}

void Gemma4Lookup::ClearIndex() {
  head_.Clear();
  prev_.clear();
  resume_ = kNoResume;
}

bool Gemma4Lookup::Continues(std::size_t start) const {
  return resume_ != kNoResume && start + kResumeBack >= resume_ &&
         start <= resume_ + kResumeWindow;
}

std::size_t Gemma4Lookup::IndexedTokens() const {
  return prev_.size();
}

void Gemma4Lookup::Extend(std::span<const std::int32_t> committed) {
  if (committed.size() < prev_.size() ||
      (!prev_.empty() && committed[prev_.size() - 1] != last_)) {
    // BeginRequest may already have established the new request's boundary
    // before its shorter restored history is indexed.
    ClearIndex();
  }
  for (std::size_t end = prev_.size(); end < committed.size(); ++end) {
    std::uint32_t previous = kNone;
    if (end >= kKeyTokens) {
      previous =
          head_.Exchange(Key(committed.subspan(end - kKeyTokens, kKeyTokens)),
                         static_cast<std::uint32_t>(end));
    }
    prev_.push_back(previous);
  }
  if (!prev_.empty()) {
    last_ = committed[prev_.size() - 1];
  }
  // The newest key (ending at committed.size()) has no continuation yet; it
  // is indexed once the next token commits.
}

Gemma4Lookup::Match Gemma4Lookup::Find(std::span<const std::int32_t> committed,
                                       std::span<const std::int32_t> tail,
                                       std::size_t minimum) const {
  const std::size_t context = committed.size() + tail.size();
  const std::size_t available =
      request_start_ == kNoResume ? context
                                  : context - std::min(context, request_start_);
  const std::size_t max_match = std::min(kMaxMatch, available);
  if (max_match < kKeyTokens) {
    return {};
  }
  const auto at = [&](std::size_t i) {
    return i < committed.size() ? committed[i] : tail[i - committed.size()];
  };
  std::int32_t key_tokens[kKeyTokens];
  for (std::size_t i = 0; i < kKeyTokens; ++i) {
    key_tokens[i] = at(context - kKeyTokens + i);
  }
  Match best;
  std::uint32_t end =
      head_.Find(Key(std::span<const std::int32_t>(key_tokens)));
  for (std::size_t n = 0; n < kMaxCandidates && end != kNone; ++n) {
    // An occurrence ending at `end` proposes committed[end...]. The key
    // itself matched; extend backwards against the context.
    std::size_t length = kKeyTokens;
    while (length < max_match && end > length &&
           committed[end - length - 1] == at(context - length - 1)) {
      ++length;
    }
    const bool resumes = Continues(end);
    if (end < prev_.size() && length > best.length &&
        (length >= minimum || (resumes && length >= kResumeMinMatch))) {
      best.start = end;
      best.length = length;
    }
    end = end < prev_.size() ? prev_[end] : kNone;
  }
  return best;
}

std::size_t Gemma4Lookup::Propose(std::span<const std::int32_t> committed,
                                  std::uint32_t max_draft,
                                  std::vector<std::int32_t>* out) {
  if (out == nullptr) {
    return 0;
  }
  out->clear();
  if (max_draft == 0) {
    return 0;
  }
  if (!Step(committed.size())) {
    return 0;
  }
  Extend(committed);
  const Match match = Find(committed, {}, kMinMatch);
  if (match.length == 0 || match.start >= committed.size()) {
    return 0;
  }
  const std::size_t want = std::min<std::size_t>(
      static_cast<std::size_t>(max_draft), committed.size() - match.start);
  out->reserve(want);
  for (std::size_t s = 0; s < want; ++s) {
    out->push_back(committed[match.start + s]);
  }
  return out->size();
}

std::uint64_t Gemma4Lookup::Key(std::span<const std::int32_t> tokens) {
  std::uint64_t key = 0;
  for (const auto t : tokens) {
    key =
        (key << 21) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)) & 0x1FFFFF);
  }
  return key;
}

std::uint32_t Gemma4Lookup::Heads::Exchange(std::uint64_t key,
                                            std::uint32_t value) {
  if (2 * (size_ + 1) > keys_.size()) {
    Grow();
  }
  std::size_t i = Slot(key);
  while (keys_[i] != kEmpty && keys_[i] != key) {
    i = (i + 1) & (keys_.size() - 1);
  }
  if (keys_[i] == kEmpty) {
    keys_[i] = key;
    ++size_;
    values_[i] = value;
    return kNone;
  }
  const std::uint32_t previous = values_[i];
  values_[i] = value;
  return previous;
}

std::uint32_t Gemma4Lookup::Heads::Find(std::uint64_t key) const {
  if (size_ == 0) {
    return kNone;
  }
  for (std::size_t i = Slot(key);; i = (i + 1) & (keys_.size() - 1)) {
    if (keys_[i] == key) {
      return values_[i];
    }
    if (keys_[i] == kEmpty) {
      return kNone;
    }
  }
}

void Gemma4Lookup::Heads::Clear() {
  if (size_ != 0) {
    std::fill(keys_.begin(), keys_.end(), kEmpty);
    size_ = 0;
  }
}

std::size_t Gemma4Lookup::Heads::Slot(std::uint64_t key) const {
  // Fibonacci hashing: the multiply's top bits index the table.
  return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
}

void Gemma4Lookup::Heads::Grow() {
  const std::size_t capacity = keys_.empty() ? 1024 : 2 * keys_.size();
  std::vector<std::uint64_t> keys(capacity, kEmpty);
  std::vector<std::uint32_t> values(capacity);
  keys.swap(keys_);
  values.swap(values_);
  shift_ = 64;
  for (std::size_t c = capacity; c > 1; c >>= 1) {
    --shift_;
  }
  size_ = 0;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i] != kEmpty) {
      std::size_t j = Slot(keys[i]);
      while (keys_[j] != kEmpty) {
        j = (j + 1) & (keys_.size() - 1);
      }
      keys_[j] = keys[i];
      values_[j] = values[i];
      ++size_;
    }
  }
}

}  // namespace superroc::models::gemma4
