#include "src/models/hy4_flash/weights.hpp"

#include <initializer_list>
#include <string>
#include <unordered_set>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::hy4_flash {
namespace {

using core::GgmlType;

// Dense matrices: Q8_0, BF16, ROCmFP5, the two ROCmFP4 chassis and their
// step sets.
bool IsDenseType(GgmlType type) {
  switch (type) {
    case GgmlType::kQ8_0:
    case GgmlType::kBF16:
    case GgmlType::kQ5_0_ROCMFP5:
    case GgmlType::kQ4_0_ROCMFP4:
    case GgmlType::kQ4_0_ROCMFP4_FAST:
    case GgmlType::kQ4_0_ROCMFP4_STEPS2:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
    case GgmlType::kQ4_0_ROCMFP4_STEPS3:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
    case GgmlType::kQ4_0_ROCMFP4_STEPS4:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
      return true;
    default:
      return false;
  }
}

// Routed experts: the FP4 chassis and step sets, NVFP4, the K-quants, the
// i-quants the files use, and Q8_0. No BF16 or F16 expert runs.
bool IsExpertType(GgmlType type) {
  switch (type) {
    case GgmlType::kQ4_0_ROCMFP4:
    case GgmlType::kQ4_0_ROCMFP4_FAST:
    case GgmlType::kQ4_0_ROCMFP4_STEPS2:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
    case GgmlType::kQ4_0_ROCMFP4_STEPS3:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
    case GgmlType::kQ4_0_ROCMFP4_STEPS4:
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
    case GgmlType::kNVFP4:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kIQ4_NL:
    case GgmlType::kIQ4_XS:
    case GgmlType::kQ8_0:
      return true;
    default:
      return false;
  }
}

// The Engram table's five file types: E4M3 bytes, the i-quant, Q8_0 and the
// two half formats. Only the shape of a row counts (it is normalized), so
// E4M3 bytes need no scale.
bool IsTableType(GgmlType type) {
  return type == kTableE4M3 || type == GgmlType::kIQ4_NL ||
         type == GgmlType::kQ8_0 || type == GgmlType::kF16 ||
         type == GgmlType::kBF16;
}

// The failure message for a quantized row whose width is not block
// aligned, or empty when the geometry binds.
std::string RowAlignmentError(GgmlType type, std::uint64_t cols,
                              std::string_view name) {
  if (type != GgmlType::kF32 &&
      quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols)) == 0) {
    return std::string(name) + " has a row width that is not block aligned";
  }
  return {};
}

enum class TypeSet { kDense, kExpert, kOutput, kF32 };

struct Binder {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};
  std::unordered_set<std::string_view> bound;
  std::uint64_t skipped{0};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  [[nodiscard]] static bool Accepts(TypeSet set, GgmlType type) {
    if (set == TypeSet::kExpert) {
      return IsExpertType(type);
    }
    if (set == TypeSet::kOutput) {
      return type == GgmlType::kBF16 || type == GgmlType::kF16 ||
             type == GgmlType::kQ8_0;
    }
    if (set == TypeSet::kF32) {
      return type == GgmlType::kF32;
    }
    return IsDenseType(type);
  }

  // Binds `name` with exactly the given dimensions (GGUF ne order) and a
  // type the graph reads. Every tensor binds once.
  TensorRef Get(std::string_view name, std::initializer_list<std::uint64_t> ne,
                TypeSet set = TypeSet::kDense) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + std::string(name));
      return {};
    }
    if (!bound.insert(info->name).second) {
      Fail(std::string(name) + " is bound twice");
      return {};
    }
    if (!Accepts(set, info->type)) {
      Fail(std::string(name) + " has unsupported type " +
           std::string(core::ToString(info->type)));
      return {};
    }
    // GGUF keeps trailing unit dimensions on tensors the converter wrote in
    // 3-D or 4-D; they move no element, so ignore them when counting.
    std::size_t file_dims = info->dimensions.size();
    while (file_dims > 1 && info->dimensions[file_dims - 1] == 1) {
      --file_dims;
    }
    if (file_dims != ne.size()) {
      Fail(std::string(name) + " has " +
           std::to_string(info->dimensions.size()) + " dimensions, expected " +
           std::to_string(ne.size()));
      return {};
    }
    std::uint64_t i = 0;
    for (const auto want : ne) {
      if (info->dimensions[i] != want) {
        Fail(std::string(name) + " dimension " + std::to_string(i) + " is " +
             std::to_string(info->dimensions[i]) + ", expected " +
             std::to_string(want));
        return {};
      }
      ++i;
    }
    if (const std::string misaligned =
            RowAlignmentError(info->type, info->dimensions[0], name);
        !misaligned.empty()) {
      Fail(misaligned);
      return {};
    }
    TensorRef ref;
    ref.data = info->data;
    ref.type = info->type;
    ref.cols = info->dimensions[0];
    ref.rows = ne.size() > 1 ? info->dimensions[1] : 1;
    ref.experts = ne.size() > 2 ? info->dimensions[2] : 1;
    ref.name = info->name;
    return ref;
  }

  // Binds a 1-D F32 parameter.
  VectorRef Vec(std::string_view name, std::uint64_t n) {
    VectorRef v;
    v.tensor = Get(name, {n}, TypeSet::kF32);
    if (v.tensor.empty()) {
      return {};
    }
    if (v.tensor.type != GgmlType::kF32) {
      Fail(std::string(name) + " has type " +
           std::string(core::ToString(v.tensor.type)) + ", expected F32");
      return {};
    }
    return v;
  }

  // Binds an F32 matrix.
  TensorRef MatrixF32(std::string_view name,
                      std::initializer_list<std::uint64_t> ne) {
    TensorRef t = Get(name, ne, TypeSet::kF32);
    if (t.empty()) {
      return {};
    }
    if (t.type != GgmlType::kF32) {
      Fail(std::string(name) + " has type " +
           std::string(core::ToString(t.type)) + ", expected F32");
      return {};
    }
    return t;
  }

  // Binds a small matrix the kernels read as F32: stored F32, or Q8_0 or
  // BF16 decoded to F32 at load.
  TensorRef SmallMatrix(std::string_view name,
                        std::initializer_list<std::uint64_t> ne) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + std::string(name));
      return {};
    }
    if (!bound.insert(info->name).second) {
      Fail(std::string(name) + " is bound twice");
      return {};
    }
    if (info->type != GgmlType::kF32 && info->type != GgmlType::kQ8_0 &&
        info->type != GgmlType::kBF16) {
      Fail(std::string(name) + " has unsupported type " +
           std::string(core::ToString(info->type)));
      return {};
    }
    std::size_t file_dims = info->dimensions.size();
    while (file_dims > 1 && info->dimensions[file_dims - 1] == 1) {
      --file_dims;
    }
    if (file_dims != ne.size()) {
      Fail(std::string(name) + " has " +
           std::to_string(info->dimensions.size()) + " dimensions, expected " +
           std::to_string(ne.size()));
      return {};
    }
    std::uint64_t i = 0;
    for (const auto want : ne) {
      if (info->dimensions[i] != want) {
        Fail(std::string(name) + " dimension " + std::to_string(i) + " is " +
             std::to_string(info->dimensions[i]) + ", expected " +
             std::to_string(want));
        return {};
      }
      ++i;
    }
    if (const std::string misaligned =
            RowAlignmentError(info->type, info->dimensions[0], name);
        !misaligned.empty()) {
      Fail(misaligned);
      return {};
    }
    TensorRef ref;
    ref.data = info->data;
    ref.type = info->type;
    ref.cols = info->dimensions[0];
    ref.rows = ne.size() > 1 ? info->dimensions[1] : 1;
    ref.experts = ne.size() > 2 ? info->dimensions[2] : 1;
    ref.name = info->name;
    return ref;
  }

  // Binds the Engram table by file offset: shape and type only, never
  // mapped. E4M3 rows are one byte an element.
  TableRef Table(std::string_view name, std::uint64_t row_dim) {
    const auto* info = gguf.FindTensor(name);
    if (info == nullptr) {
      Fail("missing tensor " + std::string(name));
      return {};
    }
    if (!bound.insert(info->name).second) {
      Fail(std::string(name) + " is bound twice");
      return {};
    }
    if (!IsTableType(info->type)) {
      Fail(std::string(name) + " has unsupported type " +
           std::string(core::ToString(info->type)));
      return {};
    }
    std::size_t file_dims = info->dimensions.size();
    while (file_dims > 1 && info->dimensions[file_dims - 1] == 1) {
      --file_dims;
    }
    if (file_dims != 2 || info->dimensions[0] != row_dim) {
      Fail(std::string(name) + " has shape (" +
           std::to_string(info->dimensions[0]) + ", " +
           (info->dimensions.size() > 1 ? std::to_string(info->dimensions[1])
                                        : "?") +
           "), expected (" + std::to_string(row_dim) + ", rows)");
      return {};
    }
    // Locate the shard so a disk reader can pread the rows directly, and
    // so a payload running past its shard is caught here.
    TableRef ref;
    const auto regions = gguf.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        ref.shard = i;
        ref.file_offset = address - base;
        inside = quant::EncodedSizeBytes(info->type, info->ElementCount()) <=
                 regions[i].size - ref.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail(std::string(name) + " is truncated");
      return {};
    }
    ref.rows = info->dimensions[1];
    ref.type = info->type;
    ref.name = info->name;
    return ref;
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  return quant::EncodedSizeBytes(type, static_cast<std::size_t>(cols));
}

std::string RowAlignmentErrorOf(const TensorRef& ref) {
  return RowAlignmentError(ref.type, ref.cols, ref.name);
}

std::optional<Weights> Weights::Bind(const core::GgufReader& gguf,
                                     const Hy4FlashConfig& c,
                                     std::string* error_msg) {
  if (c.layers.size() != c.trunk_block_count) {
    if (error_msg != nullptr) {
      *error_msg = "config is not a parsed hy_v4_flash config";
    }
    return std::nullopt;
  }

  Binder b{gguf, error_msg, true, {}, 0};

  const std::uint64_t H = c.hidden_size;
  const std::uint64_t V = c.vocab_size;
  const std::uint64_t E = c.expert_count;
  const std::uint64_t L = c.expert_latent_length;
  const std::uint64_t F = c.expert_feed_forward_length;
  const std::uint64_t ff0 = c.feed_forward_length;

  Weights w;
  w.config = c;
  w.output_norm = b.Vec("output_norm.weight", H);
  w.output_hc_base = b.Vec("output_hc_base.weight", c.stream_count);
  w.output_hc_fn =
      b.SmallMatrix("output_hc_fn.weight", {4 * H, c.stream_count});
  w.output_hc_scale = b.Vec("output_hc_scale.weight", 1);
  w.token_embd = b.Get("token_embd.weight", {H, V});
  w.output = b.Get("output.weight", {H, V}, TypeSet::kOutput);
  w.table = b.Table("per_layer_token_embd.weight", c.engram_row_dim);

  w.layers.resize(c.trunk_block_count);
  for (std::uint32_t i = 0; i < c.trunk_block_count; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights* out = &w.layers[i];
    out->sparse = c.layers[i].sparse;
    out->heads = c.layers[i].heads;
    const std::uint64_t heads = out->heads;

    out->attn_norm = b.Vec(p + "attn_norm.weight", H);
    out->attn_q_a = b.Get(p + "attn_q_a.weight", {H, c.q_lora_rank});
    out->attn_q_a_norm = b.Vec(p + "attn_q_a_norm.weight", c.q_lora_rank);
    out->attn_kv_a_mqa = b.Get(p + "attn_kv_a_mqa.weight", {H, c.key_length});
    out->attn_kv_a_norm = b.Vec(p + "attn_kv_a_norm.weight", c.kv_lora_rank);
    out->attn_k_b = b.Get(p + "attn_k_b.weight", {192, 512, heads});
    out->attn_v_b = b.Get(p + "attn_v_b.weight", {512, 256, heads});
    out->attn_gate = b.Get(p + "attn_gate.weight", {H, heads * 256});
    out->attn_q_b = b.Get(p + "attn_q_b.weight", {c.q_lora_rank, heads * 256});
    out->attn_output = b.Get(p + "attn_output.weight", {heads * 256, H});
    out->attn_sinks = b.Vec(p + "attn_sinks.weight", heads);
    out->post_attention_norm = b.Vec(p + "post_attention_norm.weight", H);
    out->ffn_norm = b.Vec(p + "ffn_norm.weight", H);
    out->post_ffw_norm = b.Vec(p + "post_ffw_norm.weight", H);
    out->hc_attn_fn = b.SmallMatrix(p + "hc_attn_fn.weight", {4 * H, 8});
    out->hc_attn_base = b.Vec(p + "hc_attn_base.weight", 8);
    out->hc_attn_scale = b.Vec(p + "hc_attn_scale.weight", 2);
    out->hc_ffn_fn = b.SmallMatrix(p + "hc_ffn_fn.weight", {4 * H, 8});
    out->hc_ffn_base = b.Vec(p + "hc_ffn_base.weight", 8);
    out->hc_ffn_scale = b.Vec(p + "hc_ffn_scale.weight", 2);

    if (out->sparse) {
      out->indexer_attn_k =
          b.Get(p + "indexer.attn_k.weight", {H, c.indexer_key_length});
      out->indexer_attn_q_b =
          b.Get(p + "indexer.attn_q_b.weight",
                {c.q_lora_rank, c.indexer_heads * c.indexer_key_length});
      out->indexer_k_norm =
          b.Vec(p + "indexer.k_norm.weight", c.indexer_key_length);
      out->indexer_proj =
          b.SmallMatrix(p + "indexer.proj.weight", {H, c.indexer_heads});
      out->indexer_compressor_ape =
          b.MatrixF32(p + "indexer_compressor_ape.weight", {128, 4});
      out->indexer_compressor_gate =
          b.SmallMatrix(p + "indexer_compressor_gate.weight", {128, 128});
      out->indexer_compressor_value =
          b.SmallMatrix(p + "indexer_compressor_value.weight", {128, 128});
      out->indexer_compressor_norm =
          b.Vec(p + "indexer_compressor_norm.weight", 128);
    }

    if (i == 0) {
      out->ffn_gate = b.Get(p + "ffn_gate.weight", {H, ff0});
      out->ffn_up = b.Get(p + "ffn_up.weight", {H, ff0});
      out->ffn_down = b.Get(p + "ffn_down.weight", {ff0, H});
    } else {
      out->ffn_gate_inp = b.MatrixF32(p + "ffn_gate_inp.weight", {H, E});
      out->exp_probs_b = b.Vec(p + "exp_probs_b.bias", E);
      out->ffn_gate_exps =
          b.Get(p + "ffn_gate_exps.weight", {L, F, E}, TypeSet::kExpert);
      out->ffn_up_exps =
          b.Get(p + "ffn_up_exps.weight", {L, F, E}, TypeSet::kExpert);
      out->ffn_down_exps =
          b.Get(p + "ffn_down_exps.weight", {F, L, E}, TypeSet::kExpert);
      out->ffn_routed_down = b.Get(p + "ffn_routed_down.weight", {H, L});
      out->ffn_routed_up = b.Get(p + "ffn_routed_up.weight", {L, H});
      out->ffn_gate_shexp = b.Get(p + "ffn_gate_shexp.weight", {H, L});
      out->ffn_up_shexp = b.Get(p + "ffn_up_shexp.weight", {H, L});
      out->ffn_down_shexp = b.Get(p + "ffn_down_shexp.weight", {L, H});
    }

    if (c.layers[i].engram) {
      // kv rows are the keys of streams 0..3 plus the value: 5 x 3072.
      out->engram_kv = b.Get(p + "engram_kv.weight", {L, 5 * H});
      out->engram_kv_b = b.MatrixF32(p + "engram_kv_b.weight", {H, 5});
      out->engram_gate = b.MatrixF32(p + "engram_gate.weight", {H, 4});
      out->engram_hc_scale = b.MatrixF32(p + "engram_hc_scale.weight", {H, 4});
      out->engram_lookup_norm =
          b.MatrixF32(p + "engram_lookup_norm.weight", {c.engram_row_dim, 16});
      out->engram_pre_gamma = b.Vec(p + "engram_pre_gamma.weight", H);
    }
    if (!b.ok) {
      return std::nullopt;
    }
  }

  // Every tensor of the file must be bound, except the nextn block's: block
  // 42 is left on disk and never read, so its tensors are counted out.
  if (b.ok) {
    for (const auto& info : gguf.GetTensors()) {
      if (b.bound.find(info.name) != b.bound.end()) {
        continue;
      }
      if (info.name.starts_with("blk.42.")) {
        ++b.skipped;
        continue;
      }
      b.Fail("tensor " + std::string(info.name) +
             " is in the file but not bound by the hy_v4_flash graph");
      break;
    }
  }

  if (!b.ok) {
    return std::nullopt;
  }
  w.bound_tensors = b.bound.size();
  w.skipped_tensors = b.skipped;
  return w;
}

}  // namespace superroc::models::hy4_flash
