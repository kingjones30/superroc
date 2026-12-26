// A family's two-stage output head on the host; see split_head.hpp.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/split_head_host.hpp"

namespace superroc::hip::split_head {
namespace {

/// The row code against the full head on `most` random inputs and every
/// smaller pass.
bool MatchesFull(const Rows& code, int rows, int width, int most,
                 hipStream_t stream) {
  std::vector<float> h(static_cast<std::size_t>(most) * width);
  std::uint32_t random = 1;
  for (auto& value : h) {
    random = random * 1664525U + 1013904223U;
    value = static_cast<float>(random >> 8) * 0x1p-23F - 1.0F;
  }
  const auto padded = [](std::size_t bytes) {
    return (bytes + 255) & ~std::size_t{255};
  };
  const std::size_t floats = padded(h.size() * sizeof(float));
  const std::size_t inputs = padded(code.InputBytes(most));
  const std::size_t logits =
      padded(sizeof(float) * static_cast<std::size_t>(most) * rows);
  std::uint8_t* memory = nullptr;
  if (hipMalloc(&memory, floats + inputs + logits + sizeof(std::int32_t)) !=
      hipSuccess) {
    (void)hipGetLastError();  // sticky, as in Allocate
    return false;
  }
  auto* device_h = reinterpret_cast<float*>(memory);
  std::uint8_t* x = memory + floats;
  auto* full = reinterpret_cast<float*>(x + inputs);
  auto* different =
      reinterpret_cast<std::int32_t*>(memory + floats + inputs + logits);
  std::int32_t count = 0;
  bool ok = hipMemcpyAsync(device_h, h.data(), h.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess &&
            hipMemcpyAsync(different, &count, sizeof(count),
                           hipMemcpyHostToDevice, stream) == hipSuccess;
  for (int n = 1; ok && n <= most; ++n)
    ok = code.MakeInput(device_h, x, n, stream) &&
         code.Full(x, full, n, stream) &&
         code.Compare(x, full, n, rows, different, stream);
  ok = ok && hipMemcpyAsync(&count, different, sizeof(count),
                            hipMemcpyDeviceToHost, stream) == hipSuccess;
  const bool drained = hipStreamSynchronize(stream) == hipSuccess;
  (void)hipFree(memory);
  return ok && drained && count == 0;
}

/// Bytes at the front of a Top that hold the lists of `n` inputs.
std::size_t KeptBytes(int n) {
  return offsetof(Top, entries) +
         sizeof(Entry) * kTop * static_cast<std::size_t>(n);
}

}  // namespace

void ReadKept(const Top& top, int i, std::size_t vocab,
              sampling::PartialLogitRow* row) {
  row->ids.clear();
  row->logits.clear();
  row->vocab = vocab;
  row->floor = top.floor[i];
  row->complete = top.open == 0 && top.count[i] > 0 && top.count[i] <= kTop;
  if (!row->complete)
    return;
  // The second stage appends in any order.
  std::vector<Entry> kept(top.entries[i], top.entries[i] + top.count[i]);
  std::ranges::sort(kept, {}, &Entry::token);
  row->ids.reserve(kept.size());
  row->logits.reserve(kept.size());
  for (const auto& entry : kept) {
    row->ids.push_back(static_cast<sampling::TokenId>(entry.token));
    row->logits.push_back(entry.logit);
  }
}

std::unique_ptr<Head> Head::Create(std::unique_ptr<Rows> code,
                                   const void* weights, core::GgmlType type,
                                   std::size_t rows, std::size_t width,
                                   const HeadOptions& options,
                                   hipStream_t stream, std::string* log) {
  const auto stay = [&](const std::string& why) {
    if (log != nullptr)
      *log = std::string(options.name) + ": two-stage head off: " + why;
    return std::unique_ptr<Head>();
  };
  if (code == nullptr || weights == nullptr || options.inputs < 1 ||
      options.inputs > kMaxInputs ||
      !ValidShape(static_cast<std::int64_t>(rows),
                  static_cast<std::int64_t>(width)) ||
      !SupportedType(type))
    return stay("not built for this head");
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<Head> head(new Head);
  head->code_ = std::move(code);
  head->name_ = options.name;
  head->rows_ = static_cast<int>(rows);
  head->width_ = static_cast<int>(width);
  head->tops_ = options.inputs > kInputs ? 2 : 1;
  if (!MatchesFull(*head->code_, head->rows_, head->width_,
                   std::min(options.inputs, kInputs), stream))
    return stay("its rows are not the full head's, or no room to compare them");
  head->memory_ =
      Allocate(rows, head->width_, options.beside, nullptr, head->tops_);
  if (head->memory_.copy == nullptr)
    return stay("no room for a copy of " +
                std::to_string(CopyBytes(rows, head->width_) >> 20) + " MiB");
  if (hipHostMalloc(reinterpret_cast<void**>(&head->host_),
                    sizeof(Top) * static_cast<std::size_t>(head->tops_)) !=
      hipSuccess) {
    (void)hipGetLastError();
    return stay("no host memory");
  }
  std::memset(head->host_, 0, sizeof(Top) * head->tops_);
  if (!Build(weights, type, head->memory_.copy, head->rows_, head->width_,
             stream) ||
      hipStreamSynchronize(stream) != hipSuccess)
    return stay("the copy could not be built");
  const char* check = std::getenv("SUPERROC_SPLIT_HEAD_CHECK");
  if (check != nullptr && std::strcmp(check, "1") == 0) {
    const Audit none{};
    if (hipMalloc(&head->audit_logits_, sizeof(float) * kMaxInputs * rows) !=
            hipSuccess ||
        hipMalloc(&head->audit_, sizeof(Audit)) != hipSuccess ||
        hipMemcpy(head->audit_, &none, sizeof(none), hipMemcpyHostToDevice) !=
            hipSuccess)
      return stay("no room for the check");
  }
  if (log != nullptr) {
    char line[256];
    std::snprintf(
        line, sizeof(line),
        "%s: two-stage head on: %zu x %zu, copy %.1f MiB, ready in %.0f ms%s",
        options.name, rows, width,
        static_cast<double>(CopyBytes(rows, head->width_)) / 1048576.0,
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count(),
        head->audit_ != nullptr ? ", every pass checked" : "");
    *log = line;
  }
  return head;
}

Head::~Head() {
  Settle();
  if (stats_.passes != 0)
    std::fprintf(
        stderr,
        "%s: two-stage head: %llu passes with %llu rows; undecided, taken by "
        "the whole head: %llu passes (%.3f %%); rows with more tokens in reach "
        "than kept: %llu; %.0f tokens computed a pass\n",
        name_.c_str(), static_cast<unsigned long long>(stats_.passes),
        static_cast<unsigned long long>(stats_.inputs),
        static_cast<unsigned long long>(stats_.open),
        100.0 * static_cast<double>(stats_.open) /
            static_cast<double>(stats_.passes),
        static_cast<unsigned long long>(stats_.over),
        static_cast<double>(stats_.computed) /
            static_cast<double>(stats_.passes));
  if (audit_ != nullptr) {
    Audit audit{};
    if (hipMemcpy(&audit, audit_, sizeof(audit), hipMemcpyDeviceToHost) ==
        hipSuccess)
      std::fprintf(stderr,
                   "%s: split head check: %llu rows of logits, lost %llu, "
                   "changed %llu, open passes %llu of %llu\n",
                   name_.c_str(), static_cast<unsigned long long>(audit.inputs),
                   static_cast<unsigned long long>(audit.lost),
                   static_cast<unsigned long long>(audit.changed),
                   static_cast<unsigned long long>(stats_.open),
                   static_cast<unsigned long long>(stats_.passes));
  }
  if (audit_ != nullptr)
    (void)hipFree(audit_);
  if (audit_logits_ != nullptr)
    (void)hipFree(audit_logits_);
  if (host_ != nullptr)
    (void)hipHostFree(host_);
  if (memory_.copy != nullptr)
    Free(&memory_);
}

void Head::Settle() const {
  if (!unsettled_)
    return;
  unsettled_ = false;
  for (int first = 0, i = 0; first < inputs_; first += kInputs, ++i) {
    ++stats_.passes;
    stats_.inputs += std::min(kInputs, inputs_ - first);
    stats_.open += host_[i].open != 0;
    if (host_[i].open != 0)
      continue;
    stats_.computed += host_[i].computed;
    for (int t = 0; t < std::min(kInputs, inputs_ - first); ++t)
      stats_.over += host_[i].count[t] > kTop;
  }
}

bool Head::Launch(const void* x, int n, float slack, bool kept,
                  std::uint32_t* token, hipStream_t stream, float* estimates) {
  if (x == nullptr || n < 1 || n > tops_ * kInputs)
    return false;
  Settle();
  inputs_ = n;
  kept_ = kept;
  bool ok = true;
  for (int first = 0, i = 0; ok && first < n; first += kInputs, ++i) {
    RowsPass pass;
    pass.input = code_->At(x, first);
    pass.n = std::min(kInputs, n - first);
    pass.rows = rows_;
    pass.slack = slack;
    pass.scratch = memory_.scratch;
    pass.top = memory_.top + i;
    pass.token = token == nullptr ? nullptr : token + first;
    pass.stream = stream;
    ok = LaunchBounds(
             memory_.copy, code_->InputOf(pass.input), rows_, pass.n, width_,
             memory_.scratch, stream,
             estimates == nullptr
                 ? nullptr
                 : estimates + static_cast<std::size_t>(first) * rows_) &&
         code_->Launch(pass) &&
         hipMemcpyAsync(host_ + i, pass.top,
                        kept ? KeptBytes(pass.n) : offsetof(Top, entries),
                        hipMemcpyDeviceToHost, stream) == hipSuccess;
    if (ok && audit_ != nullptr)
      ok = code_->Full(pass.input, audit_logits_, pass.n, stream) &&
           LaunchAudit(pass.top, audit_logits_, rows_, pass.n, audit_, stream);
  }
  unsettled_ = ok;
  if (!ok)
    inputs_ = 0;
  return ok;
}

bool Head::open() const noexcept {
  Settle();
  for (int first = 0, i = 0; first < inputs_; first += kInputs, ++i)
    if (host_[i].open != 0)
      return true;
  return inputs_ == 0;
}

std::optional<std::uint32_t> Head::Best(int i) const noexcept {
  Settle();
  if (i < 0 || i >= inputs_ || host_[i / kInputs].token[i % kInputs] < 0)
    return std::nullopt;
  return static_cast<std::uint32_t>(host_[i / kInputs].token[i % kInputs]);
}

void Head::Read(int i, std::size_t vocab,
                sampling::PartialLogitRow* row) const {
  Settle();
  if (i < 0 || i >= inputs_ || !kept_) {
    *row = {};
    return;
  }
  ReadKept(host_[i / kInputs], i % kInputs, vocab, row);
}

std::size_t Head::DraftBytes(int rows) {
  return ((ScratchBytes(static_cast<std::size_t>(rows)) + 255) &
          ~std::size_t{255}) +
         sizeof(Top);
}

bool Head::Draft(const void* x, int rows, float slack, void* memory,
                 float* logits, hipStream_t stream) const {
  if (x == nullptr || memory == nullptr || logits == nullptr || rows < 1 ||
      rows > rows_)
    return false;
  RowsPass pass;
  pass.input = x;
  pass.n = 1;
  pass.rows = rows;
  pass.slack = slack;
  pass.scratch = memory;
  pass.top = reinterpret_cast<Top*>(static_cast<std::uint8_t*>(memory) +
                                    DraftBytes(rows) - sizeof(Top));
  pass.best = false;
  pass.stream = stream;
  return LaunchBounds(memory_.copy, code_->InputOf(x), rows, 1, width_, memory,
                      stream, logits) &&
         code_->Launch(pass) && LaunchPlace(pass.top, logits, stream);
}

bool Head::Full(const void* x, float* logits, int n, hipStream_t stream) {
  ++stats_.full;
  return code_->Full(x, logits, n, stream);
}

}  // namespace superroc::hip::split_head
