#include "src/models/qwen38_flash_next/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/compact_head.hpp"

namespace superroc::models::qwen38_flash_next {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kI32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
    case GgmlType::kQ4_0:
      return {32, 18};
    case GgmlType::kQ4_1:
      return {32, 20};
    case GgmlType::kIQ4_XS:
      return {256, 136};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    // FLASHNEXT: the ROCmFP4 pair carried by the STRIX_LEAN quantizer --
    // dual per-16-weight UE4M3 scales (18 B) and the single-scale fast form
    // (17 B, deliberately unaligned), both 32 values per block.
    case GgmlType::kQ4_0_ROCMFP4:
      return {32, 18};
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return {32, 17};
    case GgmlType::kQ5_0_ROCMFP5:
      return {32, 21};
    default:
      return {0, 0};
  }
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, std::initializer_list<GgmlType> types,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }

  /// Rows [row0, row0 + rows) of a bound 2D tensor: whole encoded rows,
  /// so the slice is byte-exact for every format.
  static TensorRef Rows(const TensorRef& t, std::uint64_t row0,
                        std::uint64_t rows) {
    TensorRef s = t;
    if (t.empty()) {
      return s;
    }
    const std::uint64_t offset = row0 * t.RowBytes();
    s.data = static_cast<const std::uint8_t*>(t.data) + offset;
    s.file_offset = t.file_offset + offset;
    s.rows = rows;
    return s;
  }

  /// Two projections of one input. The Qwen4 GGUF converter writes them as
  /// one `merged` tensor, `a`'s rows then `b`'s; older files carry them
  /// separately. Either way the caller gets two views.
  void Pair(const std::string& merged, const std::string& name_a,
            const std::string& name_b, std::uint64_t cols, std::uint64_t rows_a,
            std::uint64_t rows_b, std::initializer_list<GgmlType> types_a,
            std::initializer_list<GgmlType> types_b, TensorRef* a,
            TensorRef* b) {
    if (reader.FindTensor(merged) != nullptr) {
      std::vector<GgmlType> both(types_a);
      for (const GgmlType t : types_b) {
        if (std::find(both.begin(), both.end(), t) == both.end()) {
          both.push_back(t);
        }
      }
      TensorRef m = GetAny(merged, cols, rows_a + rows_b, 1, both);
      *a = Rows(m, 0, rows_a);
      *b = Rows(m, rows_a, rows_b);
      return;
    }
    *a = Get(name_a, cols, rows_a, 1, types_a);
    *b = Get(name_b, cols, rows_b, 1, types_b);
  }

  /// Binds one stack of a two-level expert block. The file decides the
  /// stack width: high stacks hold H experts in ROCmFP5, low stacks L
  /// experts in ROCmFP4_FAST. Writes the file's width to `stack` and fails
  /// with the tensor named when the first two dimensions disagree.
  TensorRef GetStack(const std::string& name, std::uint64_t cols,
                     std::uint64_t rows, GgmlType type, std::uint64_t* stack) {
    *stack = 0;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + name);
      return TensorRef{};
    }
    const auto& d = info->dimensions;
    if (d.size() != 3 || d[0] != cols || d[1] != rows) {
      const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
      const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
      const std::uint64_t got_stack = d.size() > 2 ? d[2] : 1;
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_stack) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", H]");
      return TensorRef{};
    }
    *stack = d[2];
    return Get(name, cols, rows, d[2], {type});
  }

  TensorRef GetAny(const std::string& name, std::uint64_t cols,
                   std::uint64_t rows, std::uint64_t experts,
                   const std::vector<GgmlType>& types) {
    // Get() takes an initializer_list; check the type here instead.
    const auto* info = reader.FindTensor(name);
    if (info != nullptr &&
        std::find(types.begin(), types.end(), info->type) == types.end()) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return TensorRef{};
    }
    return Get(name, cols, rows, experts,
               {info != nullptr ? info->type : GgmlType::kF32});
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    const auto down_types = {
        GgmlType::kQ8_0, GgmlType::kBF16,         GgmlType::kF16,
        GgmlType::kF32,  GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST};
    const auto inject_types = {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kBF16,
                               GgmlType::kQ4_0_ROCMFP4,
                               GgmlType::kQ4_0_ROCMFP4_FAST};
    if (with_inject) {
      // Qwen4 GGUFs merge the down and inject rows of one mixer.
      Pair(prefix + "_down_inject.weight", prefix + "_down.weight",
           prefix + "_inject.weight", hc_dim, c.hc_low_rank, c.hc_count,
           down_types, inject_types, &m.down, &m.inject);
    } else {
      m.down =
          Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1, down_types);
    }
    m.up = Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1,
               {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                GgmlType::kF32, GgmlType::kQ4_0_ROCMFP4,
                GgmlType::kQ4_0_ROCMFP4_FAST, GgmlType::kQ6_K});
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    // Qwen4 Q4_K_M files store the dense projections as K-quants.
    const auto dense = {
        GgmlType::kQ8_0, GgmlType::kBF16,         GgmlType::kF16,
        GgmlType::kF32,  GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST,
        GgmlType::kQ4_K, GgmlType::kQ5_K,         GgmlType::kQ6_K};
    const auto attention = {
        GgmlType::kQ8_0,         GgmlType::kBF16,
        GgmlType::kF16,          GgmlType::kF32,
        GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST,
        GgmlType::kQ5_0_ROCMFP5, GgmlType::kQ4_K,
        GgmlType::kQ5_K,         GgmlType::kQ6_K};
    const auto experts = {GgmlType::kQ4_K,         GgmlType::kQ5_K,
                          GgmlType::kQ6_K,         GgmlType::kQ5_1,
                          GgmlType::kQ8_0,         GgmlType::kIQ4_XS,
                          GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST,
                          GgmlType::kQ5_0_ROCMFP5};

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      Pair(p + "attn_qkv_gate.weight", p + "attn_qkv.weight",
           p + "attn_gate.weight", hidden, c.SsmConvChannels(), c.SsmValueDim(),
           attention, attention, &l.ssm_qkv, &l.ssm_gate);
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                         c.SsmConvChannels(), 1, {GgmlType::kF32});
      const auto gates = {GgmlType::kF32, GgmlType::kBF16, GgmlType::kQ8_0,
                          GgmlType::kQ4_0_ROCMFP4,
                          GgmlType::kQ4_0_ROCMFP4_FAST};
      // Qwen4 GGUFs merge them as beta rows, then alpha rows.
      Pair(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight",
           p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, c.ssm_num_v_heads,
           gates, gates, &l.ssm_beta, &l.ssm_alpha);
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out =
          Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, attention);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, attention);
      l.attn_k =
          Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, attention);
      l.attn_v =
          Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, attention);
      l.attn_out =
          Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1, dense);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, dense);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, dense);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16});
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32, GgmlType::kQ8_0});
    if (reader.FindTensor(p + "ffn_exps_place.weight") == nullptr) {
      l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                            c.num_experts, experts);
      l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts);
      l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                            c.num_experts, experts);
    } else {
      // Two levels of experts: the per-block check below binds the high
      // stacks under the old names, the low stacks under _low, and the
      // high-first place tensor.
      auto two = BindTwoLevelBlock(reader, il, hidden, c.expert_ff,
                                   c.num_experts, error);
      if (!two.has_value()) {
        ok = false;
        return l;
      }
      l.ffn_gate_exps = two->gate;
      l.ffn_up_exps = two->up;
      l.ffn_down_exps = two->down;
      l.ffn_gate_low = two->gate_low;
      l.ffn_up_low = two->up_low;
      l.ffn_down_low = two->down_low;
      l.ffn_exps_place = two->place;
    }
    l.shexp_gate_inp = Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1,
                           {GgmlType::kF32, GgmlType::kQ8_0});
    l.shexp_gate =
        Get(p + "ffn_gate_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_up =
        Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_down =
        Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden, 1, dense);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      // Stock shared sidecar. The ROC sidecar has no nextn.hc_head_*;
      // MtpWeights::Bind fills the mixer from top-level output_hc_*.
      if (reader.FindTensor(p + "nextn.hc_head_norm.weight") != nullptr) {
        l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
      }
    }
    return l;
  }
};

}  // namespace

using core::GgmlType;

std::optional<TwoLevelStacks> BindTwoLevelBlock(const core::GgufReader& reader,
                                                std::uint32_t block,
                                                std::uint64_t hidden_size,
                                                std::uint64_t expert_ff,
                                                std::uint64_t num_experts,
                                                std::string* error_msg) {
  Binder b{reader, error_msg};
  TwoLevelStacks s;
  const std::string p = "blk." + std::to_string(block) + ".";
  const std::string gate_name = p + "ffn_gate_exps.weight";
  const std::string up_name = p + "ffn_up_exps.weight";
  const std::string down_name = p + "ffn_down_exps.weight";
  std::uint64_t high_gate = 0, high_up = 0, high_down = 0;
  std::uint64_t low_gate = 0, low_up = 0, low_down = 0;
  s.gate = b.GetStack(gate_name, hidden_size, expert_ff,
                      GgmlType::kQ5_0_ROCMFP5, &high_gate);
  s.up = b.GetStack(up_name, hidden_size, expert_ff, GgmlType::kQ5_0_ROCMFP5,
                    &high_up);
  s.down = b.GetStack(down_name, expert_ff, hidden_size,
                      GgmlType::kQ5_0_ROCMFP5, &high_down);
  s.gate_low = b.GetStack(p + "ffn_gate_exps_low.weight", hidden_size,
                          expert_ff, GgmlType::kQ4_0_ROCMFP4_FAST, &low_gate);
  s.up_low = b.GetStack(p + "ffn_up_exps_low.weight", hidden_size, expert_ff,
                        GgmlType::kQ4_0_ROCMFP4_FAST, &low_up);
  s.down_low = b.GetStack(p + "ffn_down_exps_low.weight", expert_ff,
                          hidden_size, GgmlType::kQ4_0_ROCMFP4_FAST, &low_down);
  s.place =
      b.Get(p + "ffn_exps_place.weight", num_experts, 1, 1, {GgmlType::kI32});
  if (!b.ok) {
    return std::nullopt;
  }
  // Every refusal below names the block through its tensor.
  const std::string at = "two-level block " + std::to_string(block) + ": ";
  if (high_gate != high_up || high_gate != high_down) {
    b.Fail(at + up_name + " holds " + std::to_string(high_up) + " experts, " +
           gate_name + " holds " + std::to_string(high_gate));
    return std::nullopt;
  }
  if (low_gate != low_up || low_gate != low_down) {
    b.Fail(at + p + "ffn_up_exps_low.weight holds " + std::to_string(low_up) +
           " experts, " + p + "ffn_gate_exps_low.weight holds " +
           std::to_string(low_gate));
    return std::nullopt;
  }
  const std::uint64_t high = high_gate;
  const std::uint64_t low = low_gate;
  if (high < 1 || low < 1 || high + low != num_experts) {
    b.Fail(at + "high (" + std::to_string(high) + ") + low (" +
           std::to_string(low) + ") != " + std::to_string(num_experts) +
           " experts (" + gate_name + ")");
    return std::nullopt;
  }
  const auto* place = static_cast<const std::int32_t*>(s.place.data);
  std::vector<char> seen_high(high, 0);
  std::vector<char> seen_low(low, 0);
  for (std::uint64_t e = 0; e < num_experts; ++e) {
    const std::int64_t v = place[e];
    if (v >= 0) {
      if (static_cast<std::uint64_t>(v) >= high) {
        b.Fail(at + p + "ffn_exps_place.weight value " + std::to_string(v) +
               " is not a high index below " + std::to_string(high));
        return std::nullopt;
      }
      if (seen_high[static_cast<std::size_t>(v)]) {
        b.Fail(at + p + "ffn_exps_place.weight reuses high index " +
               std::to_string(v));
        return std::nullopt;
      }
      seen_high[static_cast<std::size_t>(v)] = 1;
    } else {
      // v is negative, so -(v + 1) cannot overflow.
      const std::uint64_t j = static_cast<std::uint64_t>(-(v + 1));
      if (j >= low) {
        b.Fail(at + p + "ffn_exps_place.weight value " + std::to_string(v) +
               " is not a low index below -" + std::to_string(low));
        return std::nullopt;
      }
      if (seen_low[static_cast<std::size_t>(j)]) {
        b.Fail(at + p + "ffn_exps_place.weight reuses low index -" +
               std::to_string(j + 1));
        return std::nullopt;
      }
      seen_low[static_cast<std::size_t>(j)] = 1;
    }
  }
  // The file keeps its high experts first: expert e sits at stack slot e
  // below H and at low slot e - H above. Any other order is refused.
  for (std::uint64_t e = 0; e < num_experts; ++e) {
    const std::int64_t want = e < high
                                  ? static_cast<std::int64_t>(e)
                                  : -1 - static_cast<std::int64_t>(e - high);
    if (place[e] != want) {
      b.Fail(at + p + "ffn_exps_place.weight puts expert " + std::to_string(e) +
             " at " + std::to_string(place[e]) + ", high experts come first");
      return std::nullopt;
    }
  }
  return s;
}

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  auto config = Config::FromGguf(reader, true, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;
  const auto dense = {GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kQ5_K,
                      GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32};

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return std::nullopt;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
  }
  // The device upload expands a block-quantized embedding table to F32 rows
  // (HostF32Rows), so every format the host decoder reads is accepted here:
  // stock files store it as a K-quant, IQ4_NL or IQ4_XS, ROCm-FP4 builds as
  // ROCmFP4.
  const auto embedding = {
      GgmlType::kQ8_0,         GgmlType::kQ6_K,
      GgmlType::kQ5_K,         GgmlType::kQ4_K,
      GgmlType::kIQ4_NL,       GgmlType::kIQ4_XS,
      GgmlType::kQ4_0,         GgmlType::kQ4_1,
      GgmlType::kQ5_0,         GgmlType::kBF16,
      GgmlType::kF16,          GgmlType::kF32,
      GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST};
  w.token_embd =
      b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1, embedding);
  // The head may also be stored as ROCmFP4: its decode and prompt readers take
  // the FP4 projection paths. The embedding table keeps the list above.
  const auto head = {GgmlType::kQ8_0,         GgmlType::kQ6_K,
                     GgmlType::kQ5_K,         GgmlType::kBF16,
                     GgmlType::kF16,          GgmlType::kF32,
                     GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST};
  w.output =
      b.Get("output.weight", c.hidden_size, c.vocab_size, 1, head, false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    // The converter may pad the table beyond the hashed range, so take the
    // row count from the file and only check that it covers every head.
    const auto* info = reader.FindTensor("per_layer_token_embd.weight");
    const std::uint64_t rows = info != nullptr && info->dimensions.size() == 2
                                   ? info->dimensions[1]
                                   : 0;
    if (rows < c.ple_rows) {
      b.Fail("per_layer_token_embd.weight is missing or too short");
    } else {
      w.ple_table = b.Get(
          "per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
          {GgmlType::kIQ4_NL, GgmlType::kBF16, GgmlType::kQ5_1, GgmlType::kQ5_0,
           GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST});
    }
  }
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& reader,
                                           const Config& trunk,
                                           std::string* error_msg) {
  auto config = Config::FromGguf(reader, false, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  if (!config->MtpMatches(trunk)) {
    b.Fail(
        "MTP sidecar architecture or inference constants differ from the "
        "trunk");
    return std::nullopt;
  }
  MtpWeights m;
  m.config = *config;
  m.config.vocab_size = trunk.vocab_size;
  // The draft block is a full-attention layer at index num_layers.
  m.block = b.Layer(m.config, m.config.num_layers, false, false, true);
  if (!b.ok) {
    return std::nullopt;
  }
  if (m.block.nextn_head.norm.empty()) {
    // ROC sidecar: fork graph_mtp's final mixer is model.hc_head (output_hc_*)
    // and its logits are model.output, both stored in the sidecar. The fork
    // loads nextn.shared_head_norm and does not apply it; neither do we.
    const std::string head = "blk." + std::to_string(m.config.num_layers) +
                             ".nextn.hc_head_norm.weight";
    if (reader.FindTensor("output_hc_norm.weight") == nullptr ||
        reader.FindTensor("output.weight") == nullptr ||
        reader.FindTensor("token_embd.weight") == nullptr) {
      b.Fail("missing tensor " + head);
      return std::nullopt;
    }
    m.block.nextn_head = b.Mixer("output_hc", m.config, false);
    const auto head_types = {
        GgmlType::kQ8_0,         GgmlType::kQ6_K,
        GgmlType::kQ5_K,         GgmlType::kBF16,
        GgmlType::kF16,          GgmlType::kF32,
        GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST};
    m.token_embd = b.Get("token_embd.weight", m.config.hidden_size,
                         trunk.vocab_size, 1, head_types);
    m.output = b.Get("output.weight", m.config.hidden_size, trunk.vocab_size, 1,
                     head_types);
    if (!b.ok) {
      return std::nullopt;
    }
    std::fprintf(stderr,
                 "LFN_MTP roc sidecar: output_hc + output.weight + "
                 "token_embd (shared_head_norm is not applied)\n");
  } else if (reader.FindTensor("output.weight") != nullptr) {
    // A draft file with its own nextn head may also carry its own output
    // head; the draft steps then read it instead of the trunk's.
    const auto head_types = {
        GgmlType::kQ8_0,         GgmlType::kQ6_K,
        GgmlType::kQ5_K,         GgmlType::kBF16,
        GgmlType::kF16,          GgmlType::kF32,
        GgmlType::kQ4_0_ROCMFP4, GgmlType::kQ4_0_ROCMFP4_FAST};
    m.output = b.Get("output.weight", m.config.hidden_size, trunk.vocab_size, 1,
                     head_types);
    if (!b.ok) {
      return std::nullopt;
    }
  }
  // The compact draft head binds only when switched on, so an off switch
  // leaves the run exactly as it was (no upload, no memory).
  const auto* proj = reader.FindTensor("nextn_compact_proj.weight");
  const auto* head = reader.FindTensor("nextn_compact_head.weight");
  if (CompactHeadOn() && proj != nullptr && head != nullptr &&
      proj->dimensions.size() == 2 && head->dimensions.size() == 2) {
    const std::uint64_t r = proj->dimensions[1];
    const std::uint64_t rows = head->dimensions[1];
    if (r == 0 || r % 32 != 0 || r > 1024 || head->dimensions[0] != r) {
      b.Fail("compact draft head: width must be a multiple of 32 up to 1024");
      return std::nullopt;
    }
    m.compact_proj = b.Get("nextn_compact_proj.weight", m.config.hidden_size, r,
                           1, {GgmlType::kQ8_0, GgmlType::kF16});
    m.compact_head = b.Get("nextn_compact_head.weight", r, rows, 1,
                           {GgmlType::kQ4_0_ROCMFP4_FAST});
    if (!b.ok) {
      return std::nullopt;
    }
  }
  return m;
}

}  // namespace superroc::models::qwen38_flash_next
