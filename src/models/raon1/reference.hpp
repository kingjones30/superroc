#ifndef SUPERROC_MODELS_RAON1_REFERENCE_HPP_
#define SUPERROC_MODELS_RAON1_REFERENCE_HPP_

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/models/raon1/weights.hpp"

namespace superroc::models::raon1 {

/// Single-token, float32, scalar reference of the Raon-1 mini graph. It
/// exists to pin the semantics of every operator the GPU runtime must
/// reproduce: the 4-stream hyper-connection residual (selector, Helmert
/// combination matrix, post gate), the RDA linear-attention block (causal
/// conv, low-rank decay gate, erase/write gate on V, delta-rule scan, output
/// norm and gate), the absorbed NoPE MLA over an F16 latent cache with its
/// per-channel output gate, the SiTU FFN, and the sigmoid router with
/// selection-only bias. Speed is irrelevant here.
///
/// Every intermediate is float32. Each dot product and sum of squares
/// accumulates in double (the reference engine's generic `ggml_float` path);
/// elementwise products and in-place updates are float32 ops in the order the
/// reference engine issues them. Weights are decoded on the fly from the
/// mapped GGUF rows with the core dequantizers. Speed is irrelevant here.
///
/// Persistent state follows the contract layout so a GPU state can be handed
/// over or compared directly: the RDA conv history is
/// [q,k,v][channel][tap] with the tap index fastest (oldest first) and the
/// RDA state is [head][value][key] with the key channel fastest; the MLA K
/// cache holds F16 rows of [512 normalized latent | 64 raw extra].
class ReferenceModel {
public:
  /// Called once per traced tensor with (block, name, data, count). The names
  /// are the reference engine's callback names, so a dump can be diffed
  /// layer by layer; empty by default.
  using Trace = std::function<void(std::uint32_t, const char*, const float*,
                                   std::size_t)>;

  explicit ReferenceModel(const ModelWeights& weights,
                          std::uint32_t max_context);

  void SetTrace(Trace trace) { trace_ = std::move(trace); }

  /// Runs one token at the next position. `logits` is resized to the
  /// vocabulary and receives the output distribution.
  [[nodiscard]] bool Step(std::int32_t token, std::vector<float>& logits,
                          std::string* error_msg = nullptr);

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  /// Bytes of persistent state (F16 latent cache plus recurrent state and
  /// conv history) at the current context length.
  [[nodiscard]] std::uint64_t StateBytes() const noexcept;
  void Reset();

private:
  struct RdaState {
    /// 3 * (conv_kernel - 1) * inner: [q|k|v], inside each slice channel
    /// major with the tap fastest, oldest first.
    std::vector<float> conv;
    /// heads * head_dim * head_dim: s[h][j][i] = S[i][j], i the key channel.
    std::vector<float> state;
  };
  struct MlaState {
    /// [pos][kv_lora_rank + rotary_dim], F16.
    std::vector<std::uint16_t> cache;
  };

  void HcPre(const HcWeights& h, const float* x, std::uint32_t block,
             const char* site);
  void HcPost(const float* x, const float* branch, float* out) const;
  void RdaLayer(const RdaWeights& k, RdaState& s, std::uint32_t block,
                std::span<const float> x, std::span<float> out);
  void MlaLayer(const MlaWeights& m, MlaState& s, std::uint32_t block,
                std::span<const float> x, std::span<float> out);
  void SituFfn(const FfnWeights& f, std::span<const float> x,
               std::span<float> out, std::uint32_t block);
  void MoeFfn(const MoeWeights& m, std::span<const float> x,
              std::span<float> out, std::uint32_t block);
  void Emit(std::uint32_t block, const char* name, const float* data,
            std::size_t n) const;

  const ModelWeights& w_;
  const Config& c_;
  std::uint32_t max_context_;
  std::uint32_t position_{0};
  Trace trace_;
  std::vector<RdaState> rda_;
  std::vector<MlaState> mla_;
  /// Helmert matrix [hc][hc-1], row i column j.
  std::vector<float> helmert_;

  // Block-level scratch, sized once so Step allocates nothing.
  std::vector<float> emb_, streams_, streams_out_, branch_, cur_, tail_;
  // Hyper-connection scratch.
  std::vector<float> flat_, mixes_, base_, scale_, pre_, post_, comb_, z_, e1_,
      e_;
  // RDA scratch.
  std::vector<float> q_, k_, v_, proj_, taps_, f_a_, gate_, beta_, delta_,
      vfac_, a_, dt_bias_, g2_, o_, o_norm_, decay_, delta_v_;
  // MLA scratch.
  std::vector<float> q_a_, q_a_norm_, q_all_, kv_, kv_a_norm_, latent_, extra_,
      q_abs_, q_cat_, out_latent_, head_out_, ml_gate_, cache_f32_;
  /// Attention scores, one per cached position (resized per step).
  std::vector<float> scores_;
  // FFN scratch.
  std::vector<float> ff_gate_, ff_up_, ff_h_, ff_down_;
  std::vector<float> probs_, probs_bias_, sel_, expert_w_;
  std::vector<std::uint32_t> expert_order_;
};

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_REFERENCE_HPP_
