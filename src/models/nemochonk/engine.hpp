// engine.hpp — the NemoChonk device-resident model: one GGUF artifact bound
// and uploaded once, and one state per sequence.
//
// The loader reuses the package's own config and weight binding (the same
// checks the float32 reference runs), then copies every tensor of the file to
// the device exactly once, in its stored packed form (F32, Q8_0, MXFP4). No
// weight is decoded at load: the kernels read the packed blocks. The mapped
// file is released once the upload has finished.
//
// A session owns the mutable state of one sequence (CONTRACT-nemochonk.md §7):
// the three residual streams of the last position, the f16 key/value rows of
// every sparse-attention block and of the trailing prediction block, the f16
// indexer key rows of those blocks, the convolution history and the delta
// state of every gated-delta-product block, and the position counters. The
// state is allocated for a requested context and zeroed; the forward and draft
// paths read and update it through the model's device tensors.

#ifndef SUPERROC_MODELS_NEMOCHONK_ENGINE_HPP_
#define SUPERROC_MODELS_NEMOCHONK_ENGINE_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/weights.hpp"

namespace superroc::models::nemochonk {

namespace vision {
class Encoder;
struct Prompt;
}  // namespace vision

/// Load-time options.
struct ModelOptions {
  /// The default context of a session created with a zero `max_context`.
  /// Zero selects the artifact's own `context_length`.
  std::uint32_t max_context{0};
  /// The projector GGUF for image input. Empty loads the language model only.
  std::string vision_path;
};

/// What one load moved to the device. `tensor_bytes` is the encoded payload
/// the GGUF holds (header and alignment excluded); `device_bytes` is the
/// allocation the engine made for it, each tensor starting on a 64-byte
/// boundary.
struct LoadReport {
  std::uint64_t tensors{0};
  std::uint64_t tensor_bytes{0};
  std::uint64_t device_bytes{0};
};

/// What one forward pass returns: the last position's logits and the hidden
/// row it was read from (the input the trailing prediction block drafts from).
struct ForwardOutput {
  std::vector<float> logits;  ///< [vocab_size]
  std::vector<float> hidden;  ///< [hidden_size]
  /// [tokens][hidden]: every position's head row, in order. Filled only when
  /// the call asks for it; the trailing block drafts from these rows.
  std::vector<float> rows;
};

/// What one draft step returns: the draft logits and the block's own hidden
/// row, which the next draft step uses as its `h`.
struct DraftOutput {
  std::vector<float> logits;  ///< [vocab_size]
  std::vector<float> hidden;  ///< [hidden_size]
};

/// What one draft chain of `depth` steps returns: every step's draft output
/// and the chain's proposed tokens — the chain's input token, then one argmax
/// per step, each the next step's input token.
struct DraftChainOutput {
  std::vector<DraftOutput> steps;     ///< [depth]
  std::vector<std::uint32_t> tokens;  ///< [depth + 1]
};

/// What one verify pass returns: every row's logits and head row. Row i is
/// the pass's i-th token (the last accepted token first, then the drafts);
/// row i's logits predict the pass's token i+1.
struct VerifyOutput {
  std::vector<float> logits;  ///< [rows][vocab_size] (empty if not requested)
  std::vector<float> rows;    ///< [rows][hidden_size]
  /// [rows]: each row's greedy argmax token, read on the device. Filled only
  /// when the call asks for tokens without logits.
  std::vector<std::uint32_t> argmax;
};

/// Device time per stage of one forward pass, in milliseconds, measured with
/// hipEvent pairs on the session's stream. `projections_ms` covers every
/// weight projection and the float-to-half staging that feeds it; `gdp_ms`,
/// `dsa_ms` and `moe_ms` cover those blocks' own kernels; `streams_ms` the
/// residual stream reads and writes; `head_ms` the final stream read, output
/// norm and head projection; `other_ms` the embedding and activations. The
/// copies out of the session are not part of it.
struct StageTimes {
  double streams_ms{0.0};
  double projections_ms{0.0};
  double gdp_ms{0.0};
  double dsa_ms{0.0};
  double moe_ms{0.0};
  double head_ms{0.0};
  double other_ms{0.0};
};

/// The width, in elements, of the half-precision staging row a batched pass
/// needs: the widest float row any projection casts, over two hidden rows,
/// the dense and the shared feed-forward rows, the sparse-attention row and
/// the delta-rule gate row. A session allocates `tokens` rows of it, and every
/// cast checks its width against it, so a call site that grows past the
/// buffer fails closed instead of running into the next arena buffer. Exposed
/// so a test pins the width to every batched call site.
[[nodiscard]] std::uint32_t ScratchStagingWidth(
    std::uint32_t hidden, std::uint32_t dense_ff,
    std::uint32_t shared_ff) noexcept;

/// Rows a session's working memory is first sized for, and the next size: the
/// two take 1.8 and 6.6 GB on the 95B model.
inline constexpr std::uint32_t kFirstWorkRows = 4096;
inline constexpr std::uint32_t kWideWorkRows = 16384;

/// The rows to make room for when a pass of `tokens` rows needs more working
/// memory than a session holds. `widest` is the widest pass the caller will
/// ever ask for; the result is never above it (nor below `tokens`). A growth
/// stops the device and takes tens of milliseconds, so room is made in few,
/// large steps: 256 rows, kFirstWorkRows, kWideWorkRows, then powers of two.
/// Passes that only check drafts get exactly what they ask for.
[[nodiscard]] std::uint32_t WorkRoomRows(std::uint32_t tokens,
                                         std::uint32_t widest) noexcept;

/// The rows the next prompt pass takes when `rows` are wanted: all of them, or
/// kFirstWorkRows when the `need` bytes of working memory for them are above
/// `limit` (0: no limit) or would leave less than 4 GiB of the machine's
/// memory free. A session that already holds `held` >= `need` bytes takes all.
[[nodiscard]] std::uint32_t PassRowsInMemory(std::uint32_t rows,
                                             std::uint64_t need,
                                             std::uint64_t held,
                                             std::uint64_t free,
                                             std::uint64_t limit) noexcept;

/// Whether a session takes the room for wide prompt passes (`need` bytes) when
/// it starts: at least 32 GiB of the machine's memory stay free then and
/// `limit` (0: no limit) allows it. Otherwise the first long prompt waits for
/// it, a third of a second on the 95B model.
[[nodiscard]] bool WideWorkAtStart(std::uint64_t need, std::uint64_t free,
                                   std::uint64_t limit) noexcept;

class Session;

// A RAM snapshot may borrow immutable trunk attention rows. Offsets
// describe insertions in the compact payload, including its runner header.
struct SharedRows {
  struct Prefix {
    std::uint32_t count{};
    std::vector<std::uint8_t> data;
  };
  struct Slice {
    std::size_t at, bytes;
  };
  std::shared_ptr<const Prefix> prefix;
  std::vector<Slice> slices;
  std::size_t Bytes() const noexcept {
    return prefix ? prefix->data.size() : 0;
  }
  void Expand(std::span<const std::uint8_t> src,
              std::span<std::uint8_t> dst) const;
};

/// One resident artifact: every tensor on the device, any number of sessions.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// Opens `model_path`, parses and binds it with the package's config and
  /// weight code, validates the geometry the device kernels are written for,
  /// and uploads every tensor once. Fails closed with a message naming the
  /// missing key, tensor or unsupported geometry.
  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options = {},
      std::string* error_msg = nullptr);

  /// Allocates one sequence's state for at most `max_context` positions.
  /// Zero selects the load-time default; a request beyond the artifact's own
  /// `context_length` fails rather than being clamped silently.
  [[nodiscard]] std::shared_ptr<Session> CreateSession(
      std::uint32_t max_context, std::string* error_msg = nullptr);

  /// The exact byte size of the image `SaveSession` writes for `session` and
  /// `RestoreSession` reads: a header (magic, version, position, the block
  /// counts and the section byte counts), the three residual streams of the
  /// last position, the sparse blocks' K/V and indexer rows up to their
  /// position (the trailing prediction block's rows included), and every
  /// delta-rule block's convolution and delta state. A session's scratch is
  /// not part of it.
  [[nodiscard]] std::size_t SessionBytes(const Session& session) const;
  /// Device bytes of one sequence state for `max_context` positions: the
  /// stream, attention-cache and recurrent state `CreateSession` allocates
  /// for that context. The forward scratch is not part of it: it grows later
  /// and a short memory only narrows the prompt pass.
  [[nodiscard]] std::size_t StateBytesForContext(
      std::uint32_t max_context) const;
  /// Copies the state of `session` into `image`. Throws std::invalid_argument
  /// when the span is not exactly SessionBytes(session) bytes, and
  /// std::runtime_error when a device copy fails.
  void SaveSession(const Session& session, std::span<std::uint8_t> image) const;
  void AppendSession(const Session&, std::vector<std::uint8_t>& payload,
                     SharedRows&) const;
  /// Restores `session` from an image this model saved. The session is reset
  /// first. Throws std::invalid_argument when the header is not this format
  /// or not this model's geometry, and std::runtime_error when a device copy
  /// fails.
  void RestoreSession(Session& session,
                      std::span<const std::uint8_t> image) const;

  [[nodiscard]] const NemoChonkConfig& config() const noexcept;
  [[nodiscard]] const LoadReport& load_report() const noexcept;
  /// The largest context a session may request.
  [[nodiscard]] std::uint32_t MaxContext() const noexcept;
  /// Device bytes held by this model (the weight arena and the image tower).
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// The image tower, or null when the model was loaded without a projector.
  [[nodiscard]] const std::shared_ptr<vision::Encoder>& vision() const noexcept;

private:
  void SaveImage(const Session&, std::span<std::uint8_t>, SharedRows*,
                 SharedRows::Prefix*, std::size_t) const;
  Model() = default;
  [[nodiscard]] bool Init(const std::string& model_path,
                          const ModelOptions& options, std::string* error_msg);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// One conversation's state. The buffers live on the device; the forward path
/// owns their interpretation, this type owns their life and their size. A
/// session keeps its model alive and must not outlive the device.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Forwards `tokens` consecutive positions (any count the context has room
  /// for; one token is the decode step) through the trunk in CONTRACT §2 order
  /// and returns the last position's logits and hidden row; `keep_rows` also
  /// returns every position's head row. The session's position advances by the
  /// count on success. A failure leaves the caches partially updated: call
  /// Reset before forwarding again.
  [[nodiscard]] bool Forward(std::span<const std::uint32_t> tokens,
                             ForwardOutput* out, bool keep_rows = false,
                             std::string* error_msg = nullptr);

  /// Forward one prompt chunk and prime its internal MTP pairs directly
  /// from device rows. Prime any prior-chunk boundary first. The callback
  /// may publish the frontier logits but must not reenter this session.
  /// As for Forward, reset after failure. out->rows remains empty.
  [[nodiscard]] bool ForwardPrimed(std::span<const std::uint32_t> tokens,
                                   ForwardOutput* out,
                                   const std::function<void()>& on_logits,
                                   std::string* error_msg);

  /// Populate only prediction keys and values from aligned (h[i], id[i+1]).
  /// `token_position` is the prompt position of tokens[0]. Only a prompt with
  /// pictures needs it: it finds the rows of picture cells.
  [[nodiscard]] bool PrimeMtp(std::span<const float> rows,
                              std::span<const std::uint32_t> tokens,
                              std::string* error_msg = nullptr,
                              std::uint32_t token_position = 0);

  /// Makes room now for prompt passes of up to `rows` rows: kWideWorkRows at
  /// most when WideWorkAtStart allows it, else kFirstWorkRows; without it the
  /// first long prompt waits for the memory. `rows` is the widest pass the
  /// caller will ask for from now on.
  /// False when the memory is short; the session still works and tries again
  /// when a pass needs it.
  [[nodiscard]] bool ReservePass(std::uint32_t rows,
                                 std::string* error_msg = nullptr);
  /// Makes room for the next prompt pass and says how many of its `rows` rows
  /// one pass takes: all, or kFirstWorkRows when the memory for more cannot be
  /// had (or is above SUPERROC_NEMO_WORK_MIB). The caller cuts its prompt
  /// there. 0 when even those do not fit.
  [[nodiscard]] std::uint32_t FitPass(std::uint32_t rows,
                                      std::string* error_msg = nullptr);
  /// Bytes of working memory held now. They stay until the session goes.
  [[nodiscard]] std::size_t WorkBytes() const noexcept;

  /// The pictures of the prompt the next forward passes read; null for a
  /// text prompt. They stay until the next call. Throws
  /// std::invalid_argument when the model has no image tower.
  void SetImages(std::shared_ptr<const vision::Prompt> prompt);
  /// Encodes the next picture at or after prompt position `position`, for
  /// about `slice`. True when it worked: call again before the pass that
  /// starts there, after giving other sessions their turn. Throws when the
  /// picture cannot be used or the GPU fails.
  [[nodiscard]] bool PrepareImages(std::uint32_t position,
                                   std::chrono::milliseconds slice);
  /// How many of `tokens` prompt positions from `offset` one pass takes, so
  /// that it needs one picture at most.
  [[nodiscard]] std::size_t ImagePassTokens(std::size_t offset,
                                            std::size_t tokens) const;
  /// Polled between the blocks of the image tower; a pass whose check turns
  /// true fails.
  void SetCancellationCheck(std::function<bool()> check);

  /// Runs the trailing prediction block for `next_token` on hidden row `h`
  /// (the row a forward pass returned, or the previous draft's) in CONTRACT §6
  /// order, against the block's own cache, and returns the draft logits and
  /// the row the next draft step takes. A failure leaves the block's cache
  /// partially updated: call Reset before drafting again.
  [[nodiscard]] bool Draft(std::span<const float> h, std::uint32_t next_token,
                           DraftOutput* out, std::string* error_msg = nullptr);

  /// Runs `depth` draft steps as one chain in CONTRACT §6 order: step i
  /// drafts `tokens[i]` from hidden row `h_i` against the block's own cache
  /// and returns its draft logits and the row the next step takes (`hm`, the
  /// block's output after the shared head norm); the next step's input token
  /// is the argmax of the previous step's draft logits. `tokens` holds the
  /// chain's proposed tokens: the input token first, then one argmax per
  /// step. Every drafted row stays in the block's own cache at its position;
  /// RollbackMtp undoes them when a verify rejects the chain. The chain is
  /// checked against the cache's room before its first step runs, so a
  /// capacity failure writes no row; a mid-chain failure leaves the earlier
  /// steps' rows in place (call RollbackMtp or Reset before drafting again).
  [[nodiscard]] bool DraftChain(std::span<const float> h,
                                std::uint32_t next_token, std::uint32_t depth,
                                DraftChainOutput* out,
                                std::string* error_msg = nullptr);

  /// Runs `depth` draft steps like DraftChain, keeping each step on the
  /// device: the next step's input row stays resident and each step's next
  /// token is the device argmax of its draft logits. `tokens` receives the
  /// chain's proposed tokens: the input token first, then one argmax per
  /// step. With a prior and band mode the chain may stop early. Same cache and
  /// rollback semantics as DraftChain; the step logits and hidden rows are not
  /// returned.
  struct LeafProposal {
    std::uint32_t ids[16]{};
    float scores[16]{};
    bool valid = false;
  };
  [[nodiscard]] bool DraftChainTokens(
      std::span<const float> h, std::uint32_t next_token, std::uint32_t depth,
      std::vector<std::uint32_t>* tokens, std::string* error_msg = nullptr,
      std::span<const float> prior = {}, std::uint32_t* alternate = nullptr,
      bool reuse_prior = false, LeafProposal* proposal = nullptr);

  /// Rolls the trailing prediction block's own cache back to `rows` rows (a
  /// verify that rejects drafted rows undoes them; the rows are written
  /// position-indexed, so only the row counter moves and later rows
  /// overwrite the retired ones). Moving forward is refused.
  void RollbackMtp(std::uint32_t rows) noexcept;

  /// The most rows of a verify pass, and of one that keeps the inputs of its
  /// recurrent blocks. A longer pass runs the kernels of a prompt; when some of
  /// its rows are rejected, the kept ones run again. It is meant for text
  /// copied from the conversation.
  static constexpr std::uint32_t kVerifyRows = 48;
  static constexpr std::uint32_t kSmallVerifyRows = 8;

  /// One verify pass (CONTRACT §7): forwards `tokens` — 1..48 rows, the last
  /// accepted token first, then the drafted ones — through the trunk and
  /// returns every row's logits and head row. The session's state is left
  /// covering the whole pass; the caller greedy-accepts the longest prefix
  /// where the draft of row i equals the argmax of row i-1's logits and
  /// settles with CommitVerify. With `copy_logits` false the rows' logits
  /// stay on the device: `out->logits` is left empty and `out->argmax`
  /// carries each row's greedy argmax token instead; `out->rows` is always
  /// returned. A failure leaves the caches partially updated: call Reset
  /// before verifying again.
  [[nodiscard]] bool Verify(std::span<const std::uint32_t> tokens,
                            VerifyOutput* out, std::string* error_msg = nullptr,
                            bool copy_logits = true, bool fork_leaf = false,
                            float shortlist_margin = 0);

  /// Settles the last Verify pass to `accepted` drafts (at most rows-1): the
  /// trunk keeps rows 0..accepted, so the position advances by accepted + 1
  /// and the trunk's KV and indexer rows past it are retired (later passes
  /// overwrite them). When drafts were rejected, the convolution and delta
  /// state and the residual streams are first restored to the pre-pass
  /// snapshot and recomputed over the kept rows exactly, so the state equals
  /// a plain decode of the kept tokens; the head row Verify returned for the
  /// last kept row stays valid (the recomputation reproduces it). The
  /// prediction block's cache is rolled back to the last kept row's position
  /// (rejected drafts' rows are undone; nothing moves forward). Fails when no
  /// verify pass is open.
  [[nodiscard]] bool CommitVerify(std::uint32_t accepted,
                                  std::string* error_msg = nullptr,
                                  bool alternate = false,
                                  bool retain_prior = false);

  /// Materialize a full retained target row for a snapshot or sampler.
  [[nodiscard]] bool ReadPrior(std::vector<float>* out) const;

  /// The full output head on one head row, as a plain step runs it. A verify
  /// pass with a `shortlist_margin` lowers the scores of the tokens far below
  /// the best one; its head row gives them back. Not between Verify and
  /// CommitVerify.
  [[nodiscard]] bool HeadRow(std::span<const float> row,
                             std::vector<float>* out,
                             std::string* error_msg = nullptr) const;

  /// The same for up to eight head rows at once ([count][hidden] in,
  /// [count][vocab] out): the head's weights are read once for all of them.
  [[nodiscard]] bool HeadRows(std::span<const float> rows,
                              std::vector<float>* out,
                              std::string* error_msg = nullptr) const;

  /// Tokens forwarded so far: the next position.
  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  /// Rows written to the trailing prediction block's own cache.
  [[nodiscard]] std::uint32_t MtpRows() const noexcept { return mtp_rows_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }
  /// Device bytes of every buffer this session owns.
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;

  /// Records block `layer` (0..block_count-1; the trailing block included) on
  /// every forward from now on: its two reads, the row a mixer returned and
  /// the residual streams, taken at the last position of each call. The last
  /// capture wins.
  void SetDumpLayer(std::uint32_t layer);
  /// Writes the last capture as layer_<layer>_{a,sc,y,streams}.bin (raw f32)
  /// into `dir`. Fails when that block was not captured.
  [[nodiscard]] bool DumpLayer(std::uint32_t layer, const std::string& dir,
                               std::string* error_msg = nullptr) const;

  /// Turns per-stage hipEvent timing on or off for later forwards. Off by
  /// default; measuring drains the stream once at the end of each forward.
  void SetStageTiming(bool enabled);
  /// The per-stage device time of the last forward, in milliseconds. Every
  /// field is zero when timing is off or before the first timed forward.
  [[nodiscard]] StageTimes LastStageTimes() const;

  /// Clears every cache and both position counters.
  void Reset();

private:
  friend class Model;
  bool PrimeImpl(std::span<const float> rows,
                 std::span<const std::uint32_t> tokens,
                 std::uint32_t token_position, bool from_forward,
                 std::string* error_msg);
  Session() = default;

  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::uint32_t max_context_{0};
  std::uint32_t position_{0};
  std::uint32_t mtp_rows_{0};
};

}  // namespace superroc::models::nemochonk

#endif  // SUPERROC_MODELS_NEMOCHONK_ENGINE_HPP_
