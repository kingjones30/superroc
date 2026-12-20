#ifndef SUPERROC_MODELS_NEMOCHONK_REFERENCE_HPP_
#define SUPERROC_MODELS_NEMOCHONK_REFERENCE_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/weights.hpp"

namespace superroc::models::nemochonk {

/// Float32 CPU reference of the nemochonk graph: one sequence, incremental.
/// It pins the arithmetic every accelerated path must reproduce: the three
/// hyper-connection residual streams, the gated delta-product linear
/// attention, the sparse attention with its indexer, the latent mixture of
/// experts, the dense branch and the MTP block (CONTRACT sections 2-6).
///
/// Weights are decoded row by row from the mapped artifact; matrix-vector
/// products run one output row per task under OpenMP. The FFN activation is
/// `relu(limit * tanh(x / limit))^2` with limit 16, the model's clamped
/// squared ReLU (CONTRACT section 5's plain `relu(x)^2` is the unclamped
/// form; the reference engine's clamp of 16 is what the artifact was
/// converted for).
///
/// State per sequence: the token embedding of the last position, the three
/// streams, the per-GDP-block convolution history and delta state, the
/// per-DSA-block key/value and indexer-key caches, and the MTP block's own
/// key/value and indexer-key caches. `Prefill` resets all of it.
class NemoChonkReference {
 public:
  /// The MTP block's draft at one position.
  struct Draft {
    std::vector<float> logits;  ///< `vocab_size` next-token logits.
    std::vector<float> hm;      ///< `hidden_size`; the block's output hidden.
  };

  /// Binds `reader`, whose mapping must outlive the reference. Fails with a
  /// message when the artifact cannot be parsed or bound.
  [[nodiscard]] static std::unique_ptr<NemoChonkReference> Create(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Clears every cache and stream, forwards `tokens` from position 0, and
  /// returns the last position's logits. An empty prompt returns no logits
  /// and leaves the caches empty. While it runs it primes the MTP block's
  /// cache with the pair (h of position t-1, token of position t) for every
  /// t >= 1, exactly as `MtpDraft` would.
  [[nodiscard]] std::vector<float> Prefill(
      std::span<const std::uint32_t> tokens);

  /// Forwards one token at the next position and returns its logits.
  [[nodiscard]] std::vector<float> Step(std::uint32_t token);

  /// The MTP block's first draft at the next position: pairs the trunk
  /// hidden `h` (the `LastHfin()` of the position before `next_token`) with
  /// `next_token`, appends one row to the MTP block's own cache, and returns
  /// the draft logits and the block's normalized output `hm` (which a
  /// chained draft step pairs with the next token).
  [[nodiscard]] Draft MtpDraft(std::span<const float> h,
                               std::uint32_t next_token);

  /// The trunk's final hidden state for the last forwarded position, the
  /// value the MTP block pairs with the following token.
  [[nodiscard]] std::span<const float> LastHfin() const { return hfin_; }

  /// Tokens forwarded so far: the next position.
  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }

  /// MTP rows written so far (the MTP block's own position count).
  [[nodiscard]] std::uint32_t MtpPosition() const noexcept {
    return mtp_rows_;
  }

  /// Records block `il` (a trunk block or the MTP block) on every forward
  /// call for DumpLayer; `std::nullopt` stops recording.
  void SetDumpLayer(std::optional<std::uint32_t> il) { dump_layer_ = il; }

  /// Writes the recorded tensors of block `il` as raw little-endian f32:
  ///   layer_<il>_a.bin        hidden floats: the mixer's input (for the MTP
  ///                           block, the attention's normalized input);
  ///   layer_<il>_sc.bin       hidden floats: the pre-attention mixture-of-
  ///                           experts read (the MTP block's routed input);
  ///                           zeros on blocks without either;
  ///   layer_<il>_y.bin        hidden floats: the mixer output before its
  ///                           write (for the MTP block, the attention out);
  ///   layer_<il>_streams.bin  streams*hidden floats: the input streams after
  ///                           both writes (for the MTP block, which has no
  ///                           streams, its returned `hm`, hidden floats).
  /// Fails when no forward of `il` has been recorded or a file cannot be
  /// opened or written.
  [[nodiscard]] bool DumpLayer(std::uint32_t il, const std::string& dir,
                               std::string* error_msg = nullptr) const;

  [[nodiscard]] const NemoChonkConfig& Config() const noexcept {
    return c_;
  }
  [[nodiscard]] const Weights& BoundWeights() const noexcept { return w_; }

 private:
  explicit NemoChonkReference(Weights weights);

  /// The GDP mixer's per-block state: the previous `kernel - 1` convolution
  /// inputs (channel-major, oldest first) and the delta state of every head
  /// as [head][value][key].
  struct GdpState {
    std::vector<float> conv;
    std::vector<float> delta;
    std::uint32_t channels{0};
    std::uint32_t kernel{0};
  };

  /// The sparse-attention mixer's per-block cache: one key, one value and
  /// one indexer key per position, appended in position order.
  struct DsaState {
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> indexer;
    std::uint32_t count{0};
  };

  /// Everything one forwarded position records for DumpLayer.
  struct Dump {
    std::vector<float> a;
    std::vector<float> sc;
    std::vector<float> y;
    std::vector<float> streams;
    std::uint32_t layer{0};
    bool valid{false};
  };

  void ResetState();
  /// Forwards one trunk token at `position_` and returns its logits.
  [[nodiscard]] std::vector<float> ForwardToken(std::uint32_t token);
  /// The MTP block through its block output; fills `hm` when not null.
  void RunMtp(std::uint32_t next_token, std::span<const float> h,
              std::vector<float>* hm);
  /// The pair (h, next_token) at the next MTP row.
  void MtpFeed(std::span<const float> h, std::uint32_t next_token);

  [[nodiscard]] std::vector<float> LogitsOf(std::span<const float> h) const;

  /// Embedding row of `token`, `hidden_size` floats.
  void Embed(std::uint32_t token, float* out) const;

  /// a = rmsnorm(sum_s w[s] * X[s]) * gain.
  void ReadStream(const VectorRef& read, const VectorRef& gain,
                  const float* streams, float* out) const;
  /// X_i = sum_k mix[i][k] * X_k + w[i] * u.
  void WriteStreams(const StreamWeights& hc, float* streams,
                    const float* u) const;

  /// y = W * x over every output row of `t` (expert `e` of a stacked
  /// tensor).
  void MatVec(const TensorRef& t, std::uint64_t expert, const float* x,
              float* y) const;

  void RunGdp(const LayerWeights& l, GdpState& state, const float* x,
              float* y);
  void RunDsa(const LayerWeights& l, DsaState& state, const float* x,
              float* y);
  void RunMoe(const LayerWeights& l, const float* x, const float* routed,
              float* y) const;
  void RunDense(const LayerWeights& l, const float* x, float* y) const;

  Weights w_;
  const NemoChonkConfig& c_;

  std::uint32_t position_{0};
  std::uint32_t mtp_rows_{0};
  std::vector<float> hfin_;  ///< hidden_size, the last position's h.

  std::vector<GdpState> gdp_;  ///< block_count entries; empty on DSA blocks.
  std::vector<DsaState> dsa_;  ///< block_count entries; empty on GDP blocks.
  DsaState mtp_dsa_;           ///< the MTP block's own attention cache.

  std::optional<std::uint32_t> dump_layer_;
  Dump dump_;
};

}  // namespace superroc::models::nemochonk

#endif  // SUPERROC_MODELS_NEMOCHONK_REFERENCE_HPP_
