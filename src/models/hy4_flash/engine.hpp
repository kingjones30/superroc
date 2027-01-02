// Hy4 Flash device engine: one GGUF artifact bound and uploaded once, and
// one state per sequence. Compiled only with HIP: the kernel launchers in
// kernels/rocm/*.hpp are implemented by other lanes, and this translation
// unit calls them through those headers without linking them here.
//
// The loader reuses the package's own config and weight binding (the same
// checks the CPU tests run), then copies every tensor of the file to the
// device exactly once, in its stored packed form, except the Engram table,
// which stays in the file and is read with positional reads. Small F32
// matrices stored as Q8_0 or BF16 (the hc mixers, the indexer projection,
// the compressor gate and value) are decoded to F32 at load.
//
// A session owns the mutable state of one sequence (CONTRACT-hy41.md, the
// state section): per window block a linear buffer of 512 + 2048 + 64 cache
// rows of 576 halves with `first` naming the position of row 0; per sparse
// block the cache rows for the whole context, the group keys, the token
// keys of the last 16 positions plus the pass, and the count of pooled
// leading groups; the last two token ids; the position.
#ifndef SUPERROC_MODELS_HY4_FLASH_ENGINE_HPP_
#define SUPERROC_MODELS_HY4_FLASH_ENGINE_HPP_

#if defined(ENGINE_ENABLE_HIP)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/dfly.hpp"
#include "src/models/hy4_flash/weights.hpp"

namespace superroc::models::hy4_flash {

class Hy4FlashModel;

// Load-time options.
struct ModelOptions {
  // The default context of a session created with a zero `max_context`.
  // Zero selects the artifact's own `context_length`.
  std::uint32_t max_context{0};
};

// What one load moved to the device. `tensor_bytes` is the payload the GGUF
// holds (the table excluded); `device_bytes` is the arena allocation.
struct LoadReport {
  std::uint64_t tensors{0};
  std::uint64_t tensor_bytes{0};
  std::uint64_t device_bytes{0};
};

// One conversation's state. The buffers live on the device; the forward
// path owns their interpretation, this type owns their life and their size.
// A session keeps its model alive and must not outlive the device.
class Hy4FlashSession final {
public:
  ~Hy4FlashSession();
  Hy4FlashSession(const Hy4FlashSession&) = delete;
  Hy4FlashSession& operator=(const Hy4FlashSession&) = delete;

  // Forwards `tokens` consecutive positions (any count the context has room
  // for; a longer prompt is cut into passes of 2048) through the contract's
  // One block list and returns the last position's logits. A failure
  // leaves the caches partially updated: call Reset before forwarding
  // again.
  [[nodiscard]] bool Forward(std::span<const std::uint32_t> tokens,
                             std::vector<float>* logits_of_last,
                             std::string* error_msg = nullptr);

  // Forwards `tokens` like Forward and returns every row's logits
  // ([rows][vocab_size], in order). Used by the probe.
  [[nodiscard]] bool ForwardAllRows(std::span<const std::uint32_t> tokens,
                                    std::vector<float>* logits_of_every_row,
                                    std::string* error_msg = nullptr);

  // One verify pass: forwards 1..8 tokens and returns every row's logits.
  // The session's state is left covering the whole pass. A failure leaves
  // the caches partially updated: call Reset before verifying again.
  [[nodiscard]] bool Verify(std::span<const std::uint32_t> tokens,
                            std::vector<float>* logits_of_every_row,
                            std::string* error_msg = nullptr);

  // Retires the last `n` forwarded rows: the position moves back and the
  // next pass overwrites them; pooled groups at and after the first
  // changed position are pooled again when complete. Fails when `n` is
  // past the start.
  [[nodiscard]] bool TakeBack(std::uint32_t n,
                              std::string* error_msg = nullptr);

  // Tokens forwarded so far: the next position.
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept;

  // Lets BlockPass copy the sparse row lists behind KpoolSelect into the
  // session's draft buffers. The runner calls it once when a drafter is
  // loaded; without it no list is kept.
  void ArmDrafter();

  // Fills `view` for a Propose call anchored at the last committed token:
  // false when s.h holds no row for position - 1, or when position + 7 >
  // 2048 without lists for that row (between 2041 and 2048 the caller uses
  // fewer slots instead, see DraftMaxSlots). `rows[l]` is the sparse cache
  // of the target layer, `position` the anchor's place; the drafter writes
  // its own rows behind the committed ones and the next pass overwrites
  // them.
  [[nodiscard]] bool Drafts(DflyView* view);
  // How many drafts fit behind the anchor: 7, or fewer without lists near
  // the 2,048th row, or 0 when Drafts would refuse.
  [[nodiscard]] std::uint32_t DraftMaxSlots() const noexcept;

  // Device memory of this sequence: its caches and the buffers of a pass.
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;

  // Clears every cache and the position.
  void Reset();

  // Calls `tap` after every block of every pass with the block, the pass's
  // first position and its streams ([rows][4][hidden_size]) on the host. For
  // the probe: each call waits for the device. Before block 0 of a pass the
  // tap fires once with block == trunk_block_count and the embedding output.
  using BlockTap = std::function<void(std::uint32_t block, std::uint32_t first,
                                      std::span<const float> streams)>;
  void TapBlocks(BlockTap tap);

private:
  friend class Hy4FlashModel;
  Hy4FlashSession() = default;

  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::uint32_t max_context_{0};
};

// One resident artifact: every tensor on the device except the Engram
// table, any number of sessions.
class Hy4FlashModel final : public std::enable_shared_from_this<Hy4FlashModel> {
  friend class Hy4FlashSession;

public:
  ~Hy4FlashModel();
  Hy4FlashModel(const Hy4FlashModel&) = delete;
  Hy4FlashModel& operator=(const Hy4FlashModel&) = delete;

  // Opens `model_path`, parses and binds it with the package's config and
  // weight code, and uploads every tensor except the table into one device
  // arena. Fails closed with a message naming the missing key, tensor or
  // unsupported geometry.
  [[nodiscard]] static std::shared_ptr<Hy4FlashModel> Load(
      const std::string& model_path, const ModelOptions& options = {},
      std::string* error_msg = nullptr);

  // Allocates one sequence's state for at most `max_context` positions.
  // Zero selects the load-time default; a request beyond the artifact's own
  // `context_length` fails rather than being clamped silently.
  [[nodiscard]] std::shared_ptr<Hy4FlashSession> CreateSession(
      std::uint32_t max_context, std::string* error_msg = nullptr);

  // Device pointers of the target for the DFly2.1 drafter: the token table
  // and the output projection with their storage types, theta 1e7.
  [[nodiscard]] DflyTarget DrafterTarget() const;

  // The exact byte size of the image `SaveSession` writes for `session`
  // and `RestoreSession` reads: a header (magic, version, position, the
  // last two ids), then per sparse block the pooled group count, the
  // cache rows and group keys up to the position and the last token keys,
  // and per window block the base position and the last rows.
  [[nodiscard]] std::size_t SessionBytes(const Hy4FlashSession& session) const;
  // The most that image takes for a session of `position` tokens.
  [[nodiscard]] std::size_t SessionBytesAt(std::uint32_t position) const;
  // Copies the state of `session` into `image`. Returns false when the
  // span is not exactly SessionBytes(session) bytes or a copy fails.
  [[nodiscard]] bool SaveSession(const Hy4FlashSession& session,
                                 std::span<std::uint8_t> image,
                                 std::string* error_msg = nullptr) const;
  // Restores `session` from an image this model saved. The session is
  // reset first. Returns false when the header is not this format and
  // geometry, or a copy fails.
  [[nodiscard]] bool RestoreSession(Hy4FlashSession& session,
                                    std::span<const std::uint8_t> image,
                                    std::string* error_msg = nullptr) const;

  [[nodiscard]] const Hy4FlashConfig& config() const noexcept;
  [[nodiscard]] const LoadReport& load_report() const noexcept;
  // The largest context a session may request.
  [[nodiscard]] std::uint32_t MaxContext() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  Hy4FlashModel() = default;
  [[nodiscard]] bool Init(const std::string& model_path,
                          const ModelOptions& options, std::string* error_msg);

  // One trunk block of one pass. `s` carries the session buffers.
  [[nodiscard]] static bool BlockPass(
      Hy4FlashSession::Impl& s, const Hy4FlashModel::Impl& m,
      const DeviceWeights& d, const Hy4FlashConfig& c, std::uint32_t block,
      std::uint32_t pos, std::uint32_t rows, const std::int32_t* pos_d,
      std::string* error_msg);
  // One pass of up to 2048 rows at the session position.
  [[nodiscard]] static bool RunPass(Hy4FlashSession::Impl& s,
                                    const Hy4FlashModel::Impl& m,
                                    std::span<const std::uint32_t> tokens,
                                    std::string* error_msg);
  // Starts the four per-layer Engram gathers of one pass into `set`.
  [[nodiscard]] static bool StartEngramSet(
      Hy4FlashSession::Impl& s, const Hy4FlashModel::Impl& m,
      std::span<const std::uint32_t> tokens, std::uint32_t pos, int set,
      std::string* error_msg);
  // Head rows of X rows [first, first + count).
  [[nodiscard]] static bool HeadRows(Hy4FlashSession::Impl& s,
                                     const Hy4FlashModel::Impl& m,
                                     std::uint32_t first, std::uint32_t count,
                                     std::string* error_msg);
  // Forwards `tokens` in passes of 2048, keeping every row's logits when
  // `all_rows` and only the last row's otherwise.
  [[nodiscard]] static bool ForwardSlice(Hy4FlashSession::Impl& s,
                                         const Hy4FlashModel::Impl& m,
                                         std::span<const std::uint32_t> tokens,
                                         std::vector<float>* logits,
                                         bool all_rows, std::string* error_msg);
};

}  // namespace superroc::models::hy4_flash

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_HY4_FLASH_ENGINE_HPP_
