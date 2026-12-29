// Inkling 2 Loop: cache-slot geometry shared by the forward pass's host side
// and the GPU kernels. Header only, no HIP types.
#ifndef SUPERROC_MODELS_INKLING2_INKLING2_STATE_HPP_
#define SUPERROC_MODELS_INKLING2_INKLING2_STATE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/core/model_config.hpp"

namespace superroc::models::inkling2 {

/// Cross-session batched decode switch (SUPERROC_INK_BATCH_SESSIONS, exact
/// "1"): lets the decode-rows pass run K sessions' next tokens as one rows
/// pass, each row against its own KV / conv state at its own position. Read
/// once; unset, "0" or anything else keeps the serial default (the guard).
[[nodiscard]] inline bool Inkling2BatchSessionsEnabled() noexcept {
  static const bool enabled = []() {
    const char* e = std::getenv("SUPERROC_INK_BATCH_SESSIONS");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return enabled;
}

/// Verify-pass rebuild switch (SUPERROC_INK_ROWS2=<bitmask>, unset = today).
/// Bit 1 runs the routed experts per row, bit 2 the decode attention per row,
/// bit 4 the control, mixes, norms, router, convolutions, residuals and
/// gather/scatter of the rows pass, bit 8 keeps the drafter round on the GPU:
/// the verify rows pass writes its tap rows into a device buffer the drafter
/// inject reads, with one host wait per round. Read fresh on every call so one
/// test run can compare both.
static constexpr std::uint32_t kInkling2Rows2Control = 4u;
[[nodiscard]] inline std::uint32_t Inkling2Rows2Mask() {
  const char* e = std::getenv("SUPERROC_INK_ROWS2");
  if (e == nullptr || e[0] == '\0') {
    return 0u;
  }
  char* end = nullptr;
  const long v = std::strtol(e, &end, 0);
  if (end == e || v < 0) {
    return 0u;
  }
  return static_cast<std::uint32_t>(v);
}

/// Plan-fed routed experts (SUPERROC_INK_MOE_PLAN, exact "1"): the wide
/// expert step builds the union plan first and the gate + up and down
/// kernels read it (weights loaded a step ahead, all of an expert's pairs in
/// one down walk). Outputs byte-equal to the default kernels, for the plain
/// step and the rows pass alike. Read once.
[[nodiscard]] inline bool Inkling2MoePlanEnabled() noexcept {
  static const bool enabled = []() {
    const char* e = std::getenv("SUPERROC_INK_MOE_PLAN");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return enabled;
}

/// Shared-tile verify attention switch (SUPERROC_INK_VATTN_SHARED, exact
/// "1"): on the S2 attention path of a rows pass (windowed visits, and
/// full-context visits up to 1024 cells) and on the V6 path (full-context
/// visits past 1024 cells), rows that share one split count run the
/// production kernel's arithmetic in one launch that stages the rows' K and V
/// tiles once; each row's bits equal the one-row kernel's.
/// Read once.
[[nodiscard]] inline bool Inkling2VattnSharedEnabled() noexcept {
  static const bool enabled = []() {
    const char* e = std::getenv("SUPERROC_INK_VATTN_SHARED");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return enabled;
}

/// One entry of the slot walk: the cache slot, its position inside the pass
/// (block starts are `ip % mix_block_size == 0`), the pass (0 = the physical
/// pass, >= 1 = a re-entered pass whose inputs get the cross-pass control), and
/// the physical layer whose weights the slot runs.
struct WalkEntry {
  std::uint32_t slot = 0;
  std::uint32_t ip = 0;
  std::uint32_t pass = 0;
  std::uint32_t physical = 0;
};

/// The order the forward pass walks the cache slots: the prelude, the core in
/// pass 0, every further pass over the re-entered core, then the physical
/// layers after the core. The outro slots run last although their ids sit in
/// the middle (llama.cpp inkling2-loop.cpp build_arch_graph).
struct Walk {
  std::array<WalkEntry, 128> entries{};
  std::uint32_t count = 0;

  [[nodiscard]] const WalkEntry* begin() const noexcept {
    return entries.data();
  }
  [[nodiscard]] const WalkEntry* end() const noexcept {
    return entries.data() + count;
  }
};

[[nodiscard]] inline Walk WalkOrder(const core::ModelConfig& config) {
  Walk walk;
  const auto push = [&](std::uint32_t slot, std::uint32_t ip,
                        std::uint32_t pass) {
    if (walk.count >= walk.entries.size()) {
      return;
    }
    auto& entry = walk.entries[walk.count++];
    entry.slot = slot;
    entry.ip = ip;
    entry.pass = pass;
    entry.physical = config.LoopPhysicalLayer(slot);
  };
  for (std::uint32_t ip = 0; ip < config.loop_start; ++ip) {
    push(ip, ip, 0);
  }
  const std::uint32_t core = config.loop_end - config.loop_start;
  for (std::uint32_t pass = 0; pass < config.loop_count; ++pass) {
    for (std::uint32_t ip = config.loop_start; ip < config.loop_end; ++ip) {
      const std::uint32_t slot = pass == 0
                                     ? ip
                                     : config.num_layers + (pass - 1) * core +
                                           (ip - config.loop_start);
      push(slot, ip, pass);
    }
  }
  for (std::uint32_t ip = config.loop_end; ip < config.num_layers; ++ip) {
    push(ip, ip, 0);
  }
  return walk;
}

/// Rows of the block-start pool. Copy-fold keeps every block-start row alive
/// for the rest of the walk (the pass bank is that row, not a copy), so the
/// pool is one row per block start rather than the five live pointers the
/// mix holds. The old path still indexes by the live count and only needs 5.
[[nodiscard]] inline std::size_t Inkling2BlockRows(
    const core::ModelConfig& config) noexcept {
  std::size_t n = 0;
  const std::uint32_t mbs =
      config.mix_block_size == 0 ? 1u : config.mix_block_size;
  const auto bump = [&](std::uint32_t ip) {
    if (ip % mbs == 0) {
      ++n;
    }
  };
  for (std::uint32_t ip = 0; ip < config.loop_start; ++ip) {
    bump(ip);
  }
  for (std::uint32_t pass = 0; pass < config.loop_count; ++pass) {
    for (std::uint32_t ip = config.loop_start; ip < config.loop_end; ++ip) {
      bump(ip);
    }
  }
  for (std::uint32_t ip = config.loop_end; ip < config.num_layers; ++ip) {
    bump(ip);
  }
  if (n < 5) {
    n = 5;
  }
  return n;
}

/// Convolution segments inside one slot's conv state, in llama.cpp's order:
/// K, V, the attention output and the FFN output of the widest layer.
[[nodiscard]] inline std::uint32_t ConvSegK() noexcept {
  return 0;
}
[[nodiscard]] inline std::uint32_t ConvSegV(
    const core::ModelConfig& c) noexcept {
  return c.num_key_value_heads * c.head_dim;
}
[[nodiscard]] inline std::uint32_t ConvSegAttnOut(
    const core::ModelConfig& c) noexcept {
  return 2 * c.num_key_value_heads * c.head_dim;
}
[[nodiscard]] inline std::uint32_t ConvSegFfnOut(
    const core::ModelConfig& c) noexcept {
  return 2 * c.num_key_value_heads * c.head_dim + c.hidden_size;
}
[[nodiscard]] inline std::uint32_t ConvStateChannels(
    const core::ModelConfig& c) noexcept {
  return 2 * c.num_key_value_heads * c.head_dim + 2 * c.hidden_size;
}
[[nodiscard]] inline std::uint32_t ConvStateFloats(
    const core::ModelConfig& c) noexcept {
  return ConvStateChannels(c) * (c.conv_width - 1);
}

/// KV cache geometry for the loop: the full-attention slots keep one linear
/// row per position, the local (sliding-window) slots keep a ring of
/// window + 2048 rows (window 1024 + chunk 2048) so a batched prompt chunk
/// never overwrites the window it still attends. Both planes are head-major,
/// [head][row][head_dim], with the V plane stored after all K planes. K/V
/// planes are F16 (see LaunchInkling2KvWriteF16).
struct KvGeometry {
  std::uint32_t full_slots = 0;
  std::uint32_t local_slots = 0;
  std::size_t full_plane_elements = 0;
  std::size_t local_plane_elements = 0;
  /// slot -> ordinal within its kind; 0xff when the slot is of the other kind.
  std::array<std::uint8_t, 128> full_ordinal{};
  std::array<std::uint8_t, 128> local_ordinal{};
};

/// Prompt-pass chunk width (SUPERROC_INK_PREFILL_CHUNK, "2048" or "4096").
/// Read once per process (first use = arena/session creation), default 2048.
/// A batched prompt pass runs at most this many rows, so it is also the extra
/// rows every local (sliding-window) ring must hold beyond the window.
[[nodiscard]] inline std::uint32_t Inkling2PrefillChunk() {
  static const std::uint32_t kChunk = [] {
    // Experimental larger prompt passes. Keep the legacy variable's
    // fallback unchanged. KV ring allocation uses this same helper.
    const char* large = std::getenv("SUPERROC_INK_LARGE_PASS");
    if (large != nullptr && std::strcmp(large, "12288") == 0) {
      return std::uint32_t{12288};
    }
    if (large != nullptr && std::strcmp(large, "8192") == 0) {
      return std::uint32_t{8192};
    }
    const char* env = std::getenv("SUPERROC_INK_PREFILL_CHUNK");
    if (env != nullptr && std::strcmp(env, "4096") == 0) {
      return std::uint32_t{4096};
    }
    return std::uint32_t{2048};
  }();
  return kChunk;
}

/// GPU memory the workspace of one prompt pass over `rows` tokens takes: the
/// buffers LaunchInkling2Prefill lays out, both optional groups included.
[[nodiscard]] inline std::size_t PromptWorkspaceBytes(
    const core::ModelConfig& c, std::uint32_t rows) noexcept {
  const std::size_t hidden = c.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(c.num_attention_heads) * c.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(c.num_key_value_heads) * c.head_dim;
  const std::size_t floats =
      24 * hidden + 3 * attn + 2 * kv + std::max(hidden, kv) +
      static_cast<std::size_t>(c.relative_dims) * c.num_attention_heads +
      static_cast<std::size_t>(c.conv_width) * c.num_key_value_heads +
      c.loop_gate_rank + c.num_attention_heads + 2 * c.expert_count +
      2 * c.expert_used_count + 2;
  const std::size_t halves = 3 * hidden + std::max(hidden, attn);
  return rows * (floats * sizeof(float) + halves * sizeof(std::uint16_t));
}

/// Local-slot ring rows: the attention window plus one prompt chunk.
[[nodiscard]] inline std::uint32_t KvLocalPlaneRows(
    std::uint32_t window) noexcept {
  return window + Inkling2PrefillChunk();
}

[[nodiscard]] inline KvGeometry KvGeometryFor(const core::ModelConfig& config,
                                              std::uint32_t max_context,
                                              std::uint32_t window) {
  KvGeometry geometry;
  geometry.full_ordinal.fill(0xff);
  geometry.local_ordinal.fill(0xff);
  const std::uint32_t slots = config.LoopSlotCount();
  for (std::uint32_t s = 0; s < slots && s < geometry.full_ordinal.size();
       ++s) {
    if (config.LayerIsInklingSwa(config.LoopPhysicalLayer(s))) {
      geometry.local_ordinal[s] =
          static_cast<std::uint8_t>(geometry.local_slots++);
    } else {
      geometry.full_ordinal[s] =
          static_cast<std::uint8_t>(geometry.full_slots++);
    }
  }
  geometry.full_plane_elements = static_cast<std::size_t>(geometry.full_slots) *
                                 config.num_key_value_heads * max_context *
                                 config.head_dim;
  geometry.local_plane_elements =
      static_cast<std::size_t>(geometry.local_slots) *
      config.num_key_value_heads * KvLocalPlaneRows(window) * config.head_dim;
  return geometry;
}

/// Total KV elements of both kinds: K planes plus V planes.
[[nodiscard]] inline std::size_t KvElements(
    const KvGeometry& geometry) noexcept {
  return (geometry.full_plane_elements + geometry.local_plane_elements) * 2;
}

/// Opt-in int8 shadow of the 8 full-attention slots' F16 K/V
/// planes (SUPERROC_INK_KV8_FULL=1, read once). The lazy catch-up runs on the
/// host right before each V6 launch, so it cannot work under a captured
/// decode graph: SUPERROC_INK_DECODE_GRAPH=1 leaves the feature off (one
/// stderr line). Returns false when the switch is unset or not exactly "1".
[[nodiscard]] inline bool Inkling2Kv8FullEnabled() {
  static const bool kEnabled = [] {
    const char* kv8 = std::getenv("SUPERROC_INK_KV8_FULL");
    if (kv8 == nullptr || !(kv8[0] == '1' && kv8[1] == '\0')) {
      return false;
    }
    const char* graph = std::getenv("SUPERROC_INK_DECODE_GRAPH");
    if (graph != nullptr && graph[0] == '1' && graph[1] == '\0') {
      std::fprintf(stderr,
                   "INK_KV8 full-slot int8 shadow: off "
                   "(SUPERROC_INK_DECODE_GRAPH=1, host catch-up counter)\n");
      return false;
    }
    return true;
  }();
  return kEnabled;
}

/// One decode step's transient workspaces over one arena allocation. The
/// offsets are derived from the config, so the arena only stores the base.
/// Plain pointers, no HIP types: the arena hands them out in its header.
struct Scratch {
  float* hidden = nullptr;
  float* normed = nullptr;
  float* inp_sa = nullptr;
  float* blocks = nullptr;  // one row per walk block start (at least 5)
  float* prelude = nullptr;
  float* in0 = nullptr;
  float* in1 = nullptr;
  float* in2 = nullptr;
  float* msg = nullptr;       // 4 message columns
  float* bank = nullptr;      // the current pass's bank, copied at pass start
  float* bank_out = nullptr;  // the previous pass's final stream
  float* mix_out = nullptr;   // depth-mix output, 3 columns
  float* q = nullptr;
  float* k = nullptr;
  float* v = nullptr;
  float* rel = nullptr;
  float* attn = nullptr;  // attention output [heads * head_dim]
  float* proj = nullptr;  // attention output projection [hidden]
  float* conv_x = nullptr;
  float* conv_tap = nullptr;
  float* gate_up = nullptr;
  float* mid = nullptr;
  float* down = nullptr;
  float* table = nullptr;
  float* sinks = nullptr;
  float* scores = nullptr;
  /// Split-K decode (V2) partials: [heads][Inkling2DattnSplitRoom][head_dim
  /// + 2] (per head and split: max, sum, then the unnormalized out row).
  float* dattn_partials = nullptr;
  float* gate = nullptr;       // control gate concat [2 * hidden]
  float* ctrl_gate = nullptr;  // control down projection [loop_gate_rank]
  float* ctrl_gain = nullptr;
  float* ctrl_forget = nullptr;
  float* ffn_out = nullptr;
  float* logits = nullptr;
  int* ids = nullptr;
  float* weights = nullptr;
  /// Debug sums, 11 per slot, matching llama.cpp's callback names: [0] the
  /// attention output after its conv (attn_out), [1] the FFN output after its
  /// conv (ffn_out), [2] the layer output (l_out), [3..6] Q/K/V/R after their
  /// clips/norm/tau, [7] the attention output before the projection
  /// (kqv_out), [8] the FFN mix output (ffn_inp), [9] the weighted MoE sum
  /// (ffn_moe_out), [10] the gated attention before the projection, [11] the
  /// attention row projection before its conv, [12] the router weights sum,
  /// [13] the grouped gate_up output, [14] the SITU output, [15] the grouped
  /// down output. The last two entries are result_norm and result_output.
  float* dump = nullptr;
  /// One Q8_0-quantized activation region holding three rows of the largest
  /// width the step quantizes (row `i` starts at byte `i *` the stride the
  /// decode step computes from Inkling2QuantRowBytes). Used when
  /// SUPERROC_INK_QACT switches the dense Q8_0 matmuls to llama.cpp's
  /// quantized-activation arithmetic.
  float* qact = nullptr;
  /// One uint32: the greedy argmax of the step (the chassis sampling epoch's
  /// buffer is sized by ssm_time_step_rank, which is 0 for this family).
  std::uint32_t* sampled = nullptr;
};

/// Debug sums kept per cache slot (see Scratch::dump for the layout).
/// TRANSIENT i32 probe (revert to 18 after the run): index 18 carries the
/// saved block-input (slot_block) sum of block-start slots.
inline constexpr std::uint32_t kInkling2DumpPerSlot = 19;

/// Upper bound on the split-K decode (V2) position splits of one launch; the
/// launcher uses 16 splits for n_cells <= 1024, ceil(n_cells / 1024)
/// for 1024 < n_cells < 4608 at group <= 4 (the older rule),
/// ceil(n_cells / 2048) at n_cells >= 4608 and group <= 4,
/// ceil(n_cells / 1024) for 1024 < n_cells <= 8192 at group >= 5, and
/// ceil(n_cells / 512) above n_cells = 8192 at group >= 5,
/// clamped to kInkling2DattnMaxSplits. The kernels keep the scores of at most
/// 512 cells a split, so above 8192 cells a split must never hold more: 2,048
/// splits cover the longest context of the model, 1,048,576 cells.
inline constexpr std::uint32_t kInkling2DattnMaxSplits = 2048;
/// Splits that the partials buffer of a state has room for: one for every 512
/// cells of its context, and at least the 128 the short-chat kernels may take.
inline constexpr std::uint32_t kInkling2DattnMinSplits = 128;
[[nodiscard]] inline constexpr std::uint32_t Inkling2DattnSplitRoom(
    std::uint32_t max_context) noexcept {
  const std::uint32_t need =
      max_context / 512U + (max_context % 512U != 0 ? 1U : 0U);
  return need < kInkling2DattnMinSplits   ? kInkling2DattnMinSplits
         : need > kInkling2DattnMaxSplits ? kInkling2DattnMaxSplits
                                          : need;
}

/// S2 decode-attention last-block counters: one device uint32 per kv head
/// (sized for 64 heads; the model uses 8), zeroed once at allocation. One
/// buffer per arena/session: the last finisher of each launch resets its own
/// counter, so two sessions must never share the block.
inline constexpr std::uint32_t kInkling2DattnS2DoneCap = 64;

/// Bytes of one Q8_0-quantized activation row: ggml's block_q8_0 is an f16
/// scale plus 32 int8 values.
[[nodiscard]] inline std::size_t Inkling2QuantRowBytes(std::size_t n) noexcept {
  return (n / 32) * 34;
}

/// Elements of one scratch allocation in floats (`ids` aliases the tail).
[[nodiscard]] inline std::size_t ScratchElements(
    const core::ModelConfig& config, std::uint32_t max_context) noexcept {
  const std::size_t hidden = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t rel = static_cast<std::size_t>(config.num_attention_heads) *
                          config.relative_dims;
  const std::size_t slots = config.LoopSlotCount();
  const std::size_t used = config.expert_used_count;
  const std::size_t expert_ff = config.expert_feed_forward_length;
  std::size_t total = 0;
  total += 4 * hidden + hidden;  // hidden, normed, inp_sa
  total += Inkling2BlockRows(config) * hidden + hidden;  // blocks, prelude
  total += 3 * hidden + 4 * hidden;                      // in0/in1/in2, msg
  total += 2 * hidden + hidden;                   // bank (2 columns), bank_out
  total += 3 * hidden;                            // mix_out
  total += attn + kv + kv + rel + attn + hidden;  // q, k, v, rel, attn, proj
  total += hidden + 2 * config.conv_width * kv;   // conv_x, conv_tap x2
  // (the K and V dynamic taps side by side for the fused K+V conv)
  total += used * 2 * expert_ff;  // gate_up
  total += used * expert_ff;      // mid
  total += used * hidden;         // down
  total += static_cast<std::size_t>(config.num_attention_heads) *
           (config.relative_extent + 1);  // table
  total += config.num_attention_heads;    // sinks
  total += static_cast<std::size_t>(config.num_attention_heads) * max_context;
  // Split-K decode (V2) partials: [heads][max splits][head_dim + 2].
  total += static_cast<std::size_t>(Inkling2DattnSplitRoom(max_context)) *
           config.num_attention_heads * (config.head_dim + 2);
  // gate (2 * hidden), the control down output, its gain and forget pair and
  // the FFN output.
  total += 2 * hidden + config.loop_gate_rank + 2 * hidden + hidden;
  total += config.vocab_size_unpadded;  // logits
  // weights, the dump accumulators (three sums per slot: attention output,
  // FFN output, layer output; plus result_norm and result_output) and `ids`,
  // which aliases the tail as ints.
  total += used + (kInkling2DumpPerSlot * slots + 2) + used + 1;
  // Three Q8_0-quantized activation rows (q/k/v inputs, the attention
  // output before wo, the expert activations); each holds the largest
  // row the step quantizes.
  total += 3 * (Inkling2QuantRowBytes(used * expert_ff) + 3) / 4;
  return total;
}

/// Carves the scratch pointers out of `base` (at least ScratchElements floats).
[[nodiscard]] inline Scratch ScratchAt(const core::ModelConfig& config,
                                       std::uint32_t max_context,
                                       float* base) noexcept {
  const std::size_t hidden = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t rel = static_cast<std::size_t>(config.num_attention_heads) *
                          config.relative_dims;
  const std::size_t slots = config.LoopSlotCount();
  const std::size_t used = config.expert_used_count;
  const std::size_t expert_ff = config.expert_feed_forward_length;
  const std::size_t table =
      static_cast<std::size_t>(config.num_attention_heads) *
      (config.relative_extent + 1);
  const std::size_t scores =
      static_cast<std::size_t>(config.num_attention_heads) * max_context;
  Scratch s;
  float* p = base;
  auto take = [&](std::size_t n) {
    float* at = p;
    p += n;
    return at;
  };
  s.hidden = take(hidden);
  s.normed = take(hidden);
  s.inp_sa = take(hidden);
  s.blocks = take(Inkling2BlockRows(config) * hidden);
  s.prelude = take(hidden);
  s.in0 = take(hidden);
  s.in1 = take(hidden);
  s.in2 = take(hidden);
  s.msg = take(4 * hidden);
  s.bank = take(2 * hidden);
  s.bank_out = take(hidden);
  s.mix_out = take(3 * hidden);
  s.q = take(attn);
  s.k = take(kv);
  s.v = take(kv);
  s.rel = take(rel);
  s.attn = take(attn);
  s.proj = take(hidden);
  s.conv_x = take(hidden);
  s.conv_tap = take(2 * config.conv_width * kv);
  s.gate_up = take(used * 2 * expert_ff);
  s.mid = take(used * expert_ff);
  s.down = take(used * hidden);
  s.table = take(table);
  s.sinks = take(config.num_attention_heads);
  s.scores = take(scores);
  s.dattn_partials =
      take(static_cast<std::size_t>(Inkling2DattnSplitRoom(max_context)) *
           config.num_attention_heads * (config.head_dim + 2));
  s.gate = take(2 * hidden);
  s.ctrl_gate = take(config.loop_gate_rank);
  s.ctrl_gain = take(hidden);
  s.ctrl_forget = take(hidden);
  s.ffn_out = take(hidden);
  s.logits = take(config.vocab_size_unpadded);
  s.weights = take(used);
  s.dump = take(kInkling2DumpPerSlot * slots + 2);
  s.ids = reinterpret_cast<int*>(p);
  s.sampled = reinterpret_cast<std::uint32_t*>(take(1));
  // Three quantized-activation rows, each able to hold the largest row the
  // step quantizes (the expert activations are the widest).
  s.qact = take(3 * (Inkling2QuantRowBytes(used * expert_ff) + 3) / 4);
  return s;
}

/// Carves one row's scratch for ExecuteInkling2DecodeRows out of a block of
/// rows * ScratchElements floats: the same buffers as ScratchAt, each laid
/// out as [rows][n] with row r of buffer X at base_X + r * n_X, so every
/// row's buffers stay contiguous for the multi-row kernels. Row r
/// aliases the sampled/ids union exactly as ScratchAt does.
[[nodiscard]] inline Scratch ScratchAtRows(const core::ModelConfig& config,
                                           std::uint32_t max_context,
                                           float* base, std::uint32_t rows,
                                           std::uint32_t r) noexcept {
  const std::size_t hidden = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t rel = static_cast<std::size_t>(config.num_attention_heads) *
                          config.relative_dims;
  const std::size_t slots = config.LoopSlotCount();
  const std::size_t used = config.expert_used_count;
  const std::size_t expert_ff = config.expert_feed_forward_length;
  const std::size_t table =
      static_cast<std::size_t>(config.num_attention_heads) *
      (config.relative_extent + 1);
  const std::size_t scores =
      static_cast<std::size_t>(config.num_attention_heads) * max_context;
  Scratch s;
  float* p = base;
  auto take = [&](std::size_t n) {
    float* at = p + static_cast<std::size_t>(r) * n;
    p += static_cast<std::size_t>(rows) * n;
    return at;
  };
  s.hidden = take(hidden);
  s.normed = take(hidden);
  s.inp_sa = take(hidden);
  s.blocks = take(Inkling2BlockRows(config) * hidden);
  s.prelude = take(hidden);
  s.in0 = take(hidden);
  s.in1 = take(hidden);
  s.in2 = take(hidden);
  s.msg = take(4 * hidden);
  s.bank = take(2 * hidden);
  s.bank_out = take(hidden);
  s.mix_out = take(3 * hidden);
  s.q = take(attn);
  s.k = take(kv);
  s.v = take(kv);
  s.rel = take(rel);
  s.attn = take(attn);
  s.proj = take(hidden);
  s.conv_x = take(hidden);
  s.conv_tap = take(2 * config.conv_width * kv);
  s.gate_up = take(used * 2 * expert_ff);
  s.mid = take(used * expert_ff);
  s.down = take(used * hidden);
  s.table = take(table);
  s.sinks = take(config.num_attention_heads);
  s.scores = take(scores);
  s.dattn_partials =
      take(static_cast<std::size_t>(Inkling2DattnSplitRoom(max_context)) *
           config.num_attention_heads * (config.head_dim + 2));
  s.gate = take(2 * hidden);
  s.ctrl_gate = take(config.loop_gate_rank);
  s.ctrl_gain = take(hidden);
  s.ctrl_forget = take(hidden);
  s.ffn_out = take(hidden);
  s.logits = take(config.vocab_size_unpadded);
  s.weights = take(used);
  s.dump = take(kInkling2DumpPerSlot * slots + 2);
  // ids aliases the sampled + qact union (reused at different times, as in
  // ScratchAt); each row gets its own union slice.
  const std::size_t tail =
      1 + 3 * (Inkling2QuantRowBytes(used * expert_ff) + 3) / 4;
  float* tail_r = p + static_cast<std::size_t>(r) * tail;
  s.ids = reinterpret_cast<int*>(tail_r);
  s.sampled = reinterpret_cast<std::uint32_t*>(tail_r);
  s.qact = tail_r + 1;
  return s;
}

}  // namespace superroc::models::inkling2

#endif  // SUPERROC_MODELS_INKLING2_INKLING2_STATE_HPP_
