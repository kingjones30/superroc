#include "src/models/gemma4/mtp.hpp"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <utility>

#include "src/models/gemma4/hip/gemma4_head_rows.inc"

namespace superroc::models::gemma4 {
namespace {

using core::GgmlType;

constexpr std::string_view kArch = "gemma4-assistant";

struct Binder {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};
  std::unordered_set<std::string_view> bound;

  void Fail(std::string m) {
    if (ok && error != nullptr) {
      *error = std::move(m);
    }
    ok = false;
  }

  TensorRef Get(const std::string& name, std::uint64_t cols,
                std::uint64_t rows) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + name);
      return {};
    }
    bound.insert(info->name);
    std::size_t dims = info->dimensions.size();
    while (dims > 1 && info->dimensions[dims - 1] == 1) {
      --dims;
    }
    const bool vec = rows == 1;
    if ((vec && dims != 1) || (!vec && dims != 2) ||
        info->dimensions[0] != cols || (!vec && info->dimensions[1] != rows)) {
      Fail(name + " has another shape");
      return {};
    }
    const GgmlType t = info->type;
    if (vec ? t != GgmlType::kF32
            : (t != GgmlType::kQ8_0 && t != GgmlType::kF32)) {
      Fail(name + " has unsupported type " + std::string(core::ToString(t)));
      return {};
    }
    TensorRef r;
    r.data = info->data;
    r.type = t;
    r.cols = cols;
    r.rows = rows;
    r.name = info->name;
    return r;
  }
  VectorRef Vec(const std::string& name, std::uint64_t n) {
    return VectorRef{Get(name, n, 1)};
  }
};

}  // namespace

std::optional<MtpConfig> MtpConfig::FromGguf(const core::GgufReader& gguf,
                                             std::string* error_msg) {
  auto fail = [&](std::string m) -> std::optional<MtpConfig> {
    if (error_msg != nullptr) {
      *error_msg = std::move(m);
    }
    return std::nullopt;
  };
  if (gguf.GetMetadataString("general.architecture") != kArch) {
    return fail("general.architecture is not gemma4-assistant");
  }
  const std::string p = std::string(kArch) + ".";
  MtpConfig c;
  bool ok = true;
  std::string missing;
  auto u32 = [&](const char* key) -> std::uint32_t {
    const auto v = gguf.GetMetadataUint32(p + key);
    if (!v) {
      ok = false;
      missing = p + key;
      return 0;
    }
    return *v;
  };
  auto f32 = [&](const char* key) -> float {
    const auto v = gguf.GetMetadataFloat32(p + key);
    if (!v) {
      ok = false;
      missing = p + key;
      return 0.0F;
    }
    return *v;
  };
  c.block_count = u32("block_count");
  c.hidden_size = u32("embedding_length");
  c.target_hidden_size = u32("embedding_length_out");
  c.feed_forward_length = u32("feed_forward_length");
  c.num_heads = u32("attention.head_count");
  c.sliding_window = u32("attention.sliding_window");
  c.key_length = u32("attention.key_length");
  c.key_length_swa = u32("attention.key_length_swa");
  c.rope_dimension_count = u32("rope.dimension_count");
  c.rope_dimension_count_swa = u32("rope.dimension_count_swa");
  c.rope_freq_base = f32("rope.freq_base");
  c.rope_freq_base_swa = f32("rope.freq_base_swa");
  c.rms_eps = f32("attention.layer_norm_rms_epsilon");
  if (!ok) {
    return fail("missing or malformed " + missing);
  }
  for (const auto v :
       gguf.GetMetadataUintArray(p + "attention.head_count_kv")) {
    c.head_count_kv.push_back(static_cast<std::uint32_t>(v));
  }
  for (const auto v :
       gguf.GetMetadataUintArray(p + "attention.sliding_window_pattern")) {
    c.sliding_window_pattern.push_back(v != 0 ? 1 : 0);
  }
  const auto* embd = gguf.FindTensor("token_embd.weight");
  if (embd == nullptr || embd->dimensions.size() < 2) {
    return fail("missing tensor token_embd.weight");
  }
  c.vocab_size = static_cast<std::uint32_t>(embd->dimensions[1]);
  if (c.block_count == 0 || c.block_count > 16 ||
      c.head_count_kv.size() != c.block_count ||
      c.sliding_window_pattern.size() != c.block_count || c.num_heads == 0 ||
      c.hidden_size == 0 || c.target_hidden_size == 0 ||
      c.rope_dimension_count != c.key_length ||
      c.rope_dimension_count_swa != c.key_length_swa || c.sliding_window == 0) {
    return fail("gemma4-assistant metadata outside the graph's ranges");
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.head_count_kv[b] == 0 || c.num_heads % c.head_count_kv[b] != 0) {
      return fail("head_count_kv of block " + std::to_string(b));
    }
  }
  return c;
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& gguf,
                                           const MtpConfig& c,
                                           std::string* error_msg) {
  Binder b{gguf, error_msg};
  MtpWeights w;
  w.config = c;
  const std::uint64_t H = c.hidden_size;
  w.token_embd = b.Get("token_embd.weight", H, c.vocab_size);
  w.output_norm = b.Vec("output_norm.weight", H);
  w.rope_freqs = b.Vec("rope_freqs.weight", c.key_length / 2);
  w.pre_projection =
      b.Get("nextn.pre_projection.weight", 2ULL * c.target_hidden_size, H);
  w.post_projection =
      b.Get("nextn.post_projection.weight", H, c.target_hidden_size);
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    const std::uint64_t d = c.HeadDim(i);
    const std::uint64_t qw = d * c.num_heads;
    MtpLayerWeights l;
    l.sliding = c.IsSliding(i);
    l.attn_norm = b.Vec(p + "attn_norm.weight", H);
    l.attn_q = b.Get(p + "attn_q.weight", H, qw);
    l.attn_q_norm = b.Vec(p + "attn_q_norm.weight", d);
    l.attn_output = b.Get(p + "attn_output.weight", qw, H);
    l.post_attention_norm = b.Vec(p + "post_attention_norm.weight", H);
    l.ffn_norm = b.Vec(p + "ffn_norm.weight", H);
    l.ffn_gate = b.Get(p + "ffn_gate.weight", H, c.feed_forward_length);
    l.ffn_up = b.Get(p + "ffn_up.weight", H, c.feed_forward_length);
    l.ffn_down = b.Get(p + "ffn_down.weight", c.feed_forward_length, H);
    l.post_ffw_norm = b.Vec(p + "post_ffw_norm.weight", H);
    l.layer_output_scale = b.Vec(p + "layer_output_scale.weight", 1);
    w.layers.push_back(l);
  }
  if (!b.ok) {
    return std::nullopt;
  }
  for (const auto& t : gguf.GetTensors()) {
    if (b.bound.count(t.name) == 0) {
      b.Fail("unbound tensor " + std::string(t.name));
      return std::nullopt;
    }
  }
  return w;
}

std::vector<std::int32_t> DraftHeadRows(std::uint32_t vocab_size) {
  constexpr std::uint32_t kVocabulary = 262144;  // the list's own
  if (vocab_size != kVocabulary) {
    return {};
  }
  // Sorted, so that a tied logit keeps the lower id like the full head.
  std::vector<std::int32_t> ids(kDraftHeadRows,
                                kDraftHeadRows + kDraftHeadRowsCount);
  std::sort(ids.begin(), ids.end());
  return ids;
}

}  // namespace superroc::models::gemma4
