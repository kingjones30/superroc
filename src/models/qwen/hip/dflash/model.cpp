#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/mapped_prefetch.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"

namespace superroc::hip {
namespace {

constexpr std::size_t kPackChunkBytes = 8ULL << 20;

[[nodiscard]] std::uint16_t FloatToBfloat16Bits(float value) noexcept {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
  bits += rounding_bias;
  return static_cast<std::uint16_t>(bits >> 16U);
}

[[nodiscard]] const void* QuantizedRow(const models::QwenTensorRef& tensor,
                                       std::size_t row,
                                       std::size_t columns) noexcept {
  const std::size_t row_bytes = quant::QuantizedRowBytes(tensor.type, columns);
  if (row_bytes == 0) {
    return nullptr;
  }
  return static_cast<const std::uint8_t*>(tensor.data) + (row * row_bytes);
}

void ReadMatrixRow(const models::QwenTensorRef& tensor, std::size_t row,
                   std::size_t columns, float* output) {
  if (tensor.type == core::GgmlType::kF32) {
    const auto* source =
        static_cast<const float*>(tensor.data) + (row * columns);
    std::copy_n(source, columns, output);
    return;
  }
  if (tensor.type == core::GgmlType::kBF16) {
    const std::size_t offset = row * columns;
    for (std::size_t column = 0; column < columns; ++column) {
      const auto bits =
          static_cast<const std::uint16_t*>(tensor.data)[offset + column];
      output[column] =
          std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    }
    return;
  }
  // the loader accepts F16 matrices (IsSupportedMatrixType) but
  // the packer had no F16 reader; F16 drafters failed to load at all.
  if (tensor.type == core::GgmlType::kF16) {
    const std::size_t offset = row * columns;
    for (std::size_t column = 0; column < columns; ++column) {
      output[column] = quant::Fp16ToFloat(
          static_cast<const std::uint16_t*>(tensor.data)[offset + column]);
    }
    return;
  }

  const void* source = QuantizedRow(tensor, row, columns);
  if (source == nullptr) {
    throw std::runtime_error("unsupported DFlash matrix quantization");
  }
  switch (tensor.type) {
    case core::GgmlType::kQ8_0:
      quant::DequantizeQ8_0(source, output, columns);
      return;
    case core::GgmlType::kQ4_K:
      quant::DequantizeQ4_K(source, output, columns);
      return;
    case core::GgmlType::kQ6_K:
      quant::DequantizeQ6_K(source, output, columns);
      return;
    default:
      throw std::runtime_error("unsupported DFlash tensor format for packing");
  }
}

void CopyToDevice(void* destination, const void* source, std::size_t bytes) {
  const auto error =
      hipMemcpy(destination, source, bytes, hipMemcpyHostToDevice);
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("DFlash hipMemcpy failed: ") +
                             hipGetErrorString(error));
  }
}

models::QwenTensorRef CopyVectorF32(const models::QwenTensorRef& source,
                                    std::size_t elements,
                                    std::vector<void*>& allocations,
                                    std::size_t& packed_bytes) {
  if (source.empty() || elements == 0) {
    return {};
  }
  std::vector<float> host(elements);
  for (std::size_t index = 0; index < elements; ++index) {
    host[index] = source.Get(index);
  }
  const std::size_t bytes = elements * sizeof(float);
  void* device = detail::AllocateDevice(bytes);
  allocations.push_back(device);
  CopyToDevice(device, host.data(), bytes);
  packed_bytes += bytes;
  return {
      .data = device,
      .type = core::GgmlType::kF32,
      .num_elements = elements,
  };
}

models::QwenTensorRef PackMatrixBf16(const models::QwenTensorRef& source,
                                     std::size_t rows, std::size_t columns,
                                     std::vector<void*>& allocations,
                                     std::size_t& packed_bytes) {
  if (source.empty() || rows == 0 || columns == 0) {
    return {};
  }
  const std::size_t total_elements = rows * columns;
  const std::size_t total_bytes = total_elements * sizeof(std::uint16_t);
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);

  if (source.type == core::GgmlType::kBF16) {
    CopyToDevice(device, source.data, total_bytes);
    packed_bytes += total_bytes;
    return {.data = device,
            .type = core::GgmlType::kBF16,
            .num_elements = total_elements};
  }

  const std::size_t chunk_rows = std::min(
      rows, std::max<std::size_t>(
                1, kPackChunkBytes / (columns * sizeof(std::uint16_t))));
  std::vector<float> float_rows(chunk_rows * columns);
  std::vector<std::uint16_t> bf16_rows(chunk_rows * columns);
  for (std::size_t start = 0; start < rows; start += chunk_rows) {
    const std::size_t count = std::min(chunk_rows, rows - start);
    for (std::size_t local_row = 0; local_row < count; ++local_row) {
      ReadMatrixRow(source, start + local_row, columns,
                    float_rows.data() + (local_row * columns));
    }
    const std::size_t chunk_elements = count * columns;
    for (std::size_t index = 0; index < chunk_elements; ++index) {
      bf16_rows[index] = FloatToBfloat16Bits(float_rows[index]);
    }
    CopyToDevice(static_cast<std::uint8_t*>(device) +
                     (start * columns * sizeof(std::uint16_t)),
                 bf16_rows.data(), chunk_elements * sizeof(std::uint16_t));
  }

  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = core::GgmlType::kBF16,
      .num_elements = total_elements,
  };
}

models::QwenTensorRef PackBlockMatrix(const models::QwenTensorRef& source,
                                      std::size_t rows, std::size_t columns,
                                      std::vector<void*>& allocations,
                                      std::size_t& packed_bytes) {
  // Keep the quantized formats accepted by the DFlash loader packed: draft
  // matrices are read on every speculation step. The shared Qwen4 and
  // Flash-Next embeddings use the Q5_K reader in BatchedEmbeddingLookup.
  const bool native_block = source.type == core::GgmlType::kQ8_0 ||
                            source.type == core::GgmlType::kQ5_0_ROCMFP5 ||
                            source.type == core::GgmlType::kQ4_K ||
                            source.type == core::GgmlType::kQ5_K ||
                            source.type == core::GgmlType::kQ6_K;
  if (!native_block) {
    return PackMatrixBf16(source, rows, columns, allocations, packed_bytes);
  }

  const std::size_t row_bytes = quant::QuantizedRowBytes(source.type, columns);
  if (source.empty() || rows == 0 || columns == 0 || row_bytes == 0) {
    return {};
  }
  const std::size_t total_bytes = rows * row_bytes;
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);
  CopyToDevice(device, source.data, total_bytes);
  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = source.type,
      .num_elements = rows * columns,
  };
}

/// Builds the draft-private Q8_0 LM head. Halves the largest read in the draft
/// graph; cannot affect an emitted token because the verifier keeps the BF16
/// head.
[[nodiscard]] models::QwenTensorRef QuantizeDraftHead(
    const models::QwenTensorRef& source, std::vector<void*>& allocations,
    std::size_t& packed_bytes) {
  const std::size_t block_elements =
      quant::QuantizedBlockElements(core::GgmlType::kQ8_0);
  const std::size_t blocks = source.num_elements / block_elements;
  const std::size_t total_bytes =
      blocks * quant::QuantizedRowBytes(core::GgmlType::kQ8_0, block_elements);
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);
  kernels::LaunchDFlashQuantizeBf16ToQ8_0(source.data, device,
                                          source.num_elements, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = core::GgmlType::kQ8_0,
      .num_elements = source.num_elements,
  };
}

/// SUPERROC_DFLASH_BLOCK4 (read once): which 4-bit copies are built at
/// load. 1 (or any other enabled value) is the block's feed-forward
/// weights, 2 adds fc, K and V, 3 adds Q and the output projection.
[[nodiscard]] int Block4Level() {
  static const int level = [] {
    const char* value = core::GetEnv("SUPERROC_DFLASH_BLOCK4");
    if (value == nullptr || value[0] == '\0' ||
        (value[0] == '0' && value[1] == '\0')) {
      return 0;
    }
    if (value[1] == '\0' && (value[0] == '2' || value[0] == '3')) {
      return value[0] - '0';
    }
    return 1;
  }();
  return level;
}

/// A fc, K or V matrix that the drafter file itself holds in Q4_K or Q6_K also
/// stays in that format for short injections, so a round reads it once at its
/// own size and not unpacked to BF16. SUPERROC_DFLASH_BLOCK4=0 turns it off.
[[nodiscard]] bool KeepsOwnFormat(const models::QwenTensorRef& source) {
  static const bool unset = [] {
    const char* value = core::GetEnv("SUPERROC_DFLASH_BLOCK4");
    return value == nullptr || value[0] == '\0';
  }();
  return unset && (source.type == core::GgmlType::kQ4_K ||
                   source.type == core::GgmlType::kQ6_K);
}

/// Builds the draft-only Q4_0_ROCMFP4_FAST copy of one packed Q8_0
/// block matrix on the device. Returns an empty ref when the source is
/// not Q8_0 or its rows are not whole 32-value blocks; the executor
/// then keeps the Q8_0 projection.
[[nodiscard]] models::QwenTensorRef BuildBlock4Copy(
    const models::QwenTensorRef& source, std::size_t rows, std::size_t columns,
    std::vector<void*>& allocations, std::size_t& packed_bytes) {
  if (source.empty() || source.type != core::GgmlType::kQ8_0 || rows == 0 ||
      columns == 0 || columns % 32U != 0 ||
      source.num_elements != rows * columns) {
    return {};
  }
  const std::size_t total_bytes = rows * (columns / 32U) * 17U;
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);
  kernels::LaunchDFlashQuantizeQ8_0ToRocmFp4Fast(source.data, device,
                                                 rows * columns, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = core::GgmlType::kQ4_0_ROCMFP4_FAST,
      .num_elements = rows * columns,
  };
}

/// The 4-bit copies of one load, with their bytes and build time.
struct Block4Copies {
  std::vector<void*>& allocations;
  std::size_t& packed_bytes;
  std::size_t bytes{0};
  std::chrono::steady_clock::duration time{};
  std::size_t kept{0};
  std::size_t kept_bytes{0};

  /// The copy of a Q8_0 matrix that is already on the device.
  [[nodiscard]] models::QwenTensorRef Build(const models::QwenTensorRef& source,
                                            std::size_t rows,
                                            std::size_t columns) {
    const auto start = std::chrono::steady_clock::now();
    const std::size_t before = packed_bytes;
    const auto copy =
        BuildBlock4Copy(source, rows, columns, allocations, packed_bytes);
    bytes += packed_bytes - before;
    time += std::chrono::steady_clock::now() - start;
    return copy;
  }

  /// The copy of a Q8_0 matrix of the file, staged on the device only
  /// while the copy is built. A Q4_K or Q6_K matrix of the file is kept
  /// on the device in its own format.
  [[nodiscard]] models::QwenTensorRef BuildStaged(
      const models::QwenTensorRef& source, std::size_t rows,
      std::size_t columns) {
    if (!source.empty() && (source.type == core::GgmlType::kQ4_K ||
                            source.type == core::GgmlType::kQ6_K)) {
      const std::size_t before = packed_bytes;
      const auto copy =
          PackBlockMatrix(source, rows, columns, allocations, packed_bytes);
      if (!copy.empty()) {
        ++kept;
        kept_bytes += packed_bytes - before;
      }
      return copy;
    }
    if (source.empty() || source.type != core::GgmlType::kQ8_0) {
      return {};
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<void*> staging;
    std::size_t staged_bytes = 0;
    const auto release = [&staging] {
      for (void* pointer : staging) {
        (void)hipFree(pointer);
      }
    };
    try {
      const auto staged =
          PackBlockMatrix(source, rows, columns, staging, staged_bytes);
      const std::size_t before = packed_bytes;
      const auto copy =
          BuildBlock4Copy(staged, rows, columns, allocations, packed_bytes);
      bytes += packed_bytes - before;
      release();
      time += std::chrono::steady_clock::now() - start;
      return copy;
    } catch (...) {
      release();
      throw;
    }
  }
};

/// SUPERROC_DFLASH_SHORTLIST builds the draft-only low-precision head
/// copy the shortlist selector ranks with (read once per model load):
/// 1 (or any other enabled value) is the Q4_K copy, 2 is the
/// Q2_K copy with the custom GEMV and the top-64 rescore.
[[nodiscard]] int ShortlistHeadLevel() {
  const char* value = core::GetEnv("SUPERROC_DFLASH_SHORTLIST");
  if (value == nullptr || value[0] == '\0' ||
      (value[0] == '0' && value[1] == '\0')) {
    return 0;
  }
  return (value[0] == '2' && value[1] == '\0') ? 2 : 1;
}

/// Builds the shortlist copy of a Q8_0 draft head on the device (Q4_K at
/// level 1, Q2_K at level 2). Returns an empty ref when the shape cannot
/// take whole 256-value superblocks; the executor then keeps the
/// full-head route.
[[nodiscard]] models::QwenTensorRef BuildShortlistHead(
    const models::QwenTensorRef& source, std::size_t hidden,
    std::vector<void*>& allocations, std::size_t& packed_bytes, int level) {
  if (source.empty() || hidden == 0 || hidden % 256U != 0 ||
      source.num_elements % hidden != 0) {
    return {};
  }
  const core::GgmlType copy_type =
      level >= 2 ? core::GgmlType::kQ2_K : core::GgmlType::kQ4_K;
  const std::size_t rows = source.num_elements / hidden;
  const std::size_t row_bytes = quant::QuantizedRowBytes(copy_type, hidden);
  if (row_bytes == 0 || rows > std::numeric_limits<std::uint32_t>::max()) {
    return {};
  }
  const std::size_t total_bytes = rows * row_bytes;
  void* device = detail::AllocateDevice(total_bytes);
  allocations.push_back(device);
  if (level >= 2) {
    kernels::LaunchDFlashQuantizeQ8_0ToQ2K(
        source.data, device, static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(hidden), nullptr);
  } else {
    kernels::LaunchDFlashQuantizeQ8_0ToQ4K(
        source.data, device, static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(hidden), nullptr);
  }
  HIP_CHECK(hipDeviceSynchronize());
  packed_bytes += total_bytes;
  return {
      .data = device,
      .type = copy_type,
      .num_elements = source.num_elements,
  };
}

/// Capture ids a target accepts: its layers, or for Inkling 2 its loop
/// slots plus the final-norm row (id == LoopSlotCount()).
[[nodiscard]] std::uint32_t TargetCaptureIdLimit(
    const core::ModelConfig& target) noexcept {
  return target.inkling2 ? target.LoopSlotCount() + 1U : target.num_layers;
}

void PackDFlashWeights(speculative::QwenDFlashWeights& weights,
                       std::vector<void*>& allocations,
                       std::size_t& packed_bytes) {
  const auto& cfg = weights.config;
  const auto& df_cfg = weights.dflash_config;
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t intermediate = cfg.intermediate_size;
  const std::size_t attention = cfg.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t enc_in_dim = df_cfg.EncoderInputWidth(hidden);
  const int block4 = Block4Level();
  Block4Copies copies{allocations, packed_bytes};

  // Feature Fusion Encoder
  weights.fc_norm =
      CopyVectorF32(weights.fc_norm, hidden, allocations, packed_bytes);
  if (block4 >= 2 || KeepsOwnFormat(weights.fc_projection)) {
    weights.fc_projection_block4 =
        copies.BuildStaged(weights.fc_projection, hidden, enc_in_dim);
  }
  weights.fc_projection = PackMatrixBf16(weights.fc_projection, hidden,
                                         enc_in_dim, allocations, packed_bytes);

  weights.output_norm =
      CopyVectorF32(weights.output_norm, hidden, allocations, packed_bytes);
  weights.embedding_norm =
      CopyVectorF32(weights.embedding_norm, hidden, allocations, packed_bytes);

  // Candidate selector (dflash2). Absent on the DSpark markov path.
  if (df_cfg.has_selector) {
    weights.selector_predecessor =
        PackMatrixBf16(weights.selector_predecessor, cfg.vocab_size,
                       df_cfg.selector_rank, allocations, packed_bytes);
    weights.selector_successor =
        PackMatrixBf16(weights.selector_successor, cfg.vocab_size,
                       df_cfg.selector_rank, allocations, packed_bytes);
    weights.selector_hidden =
        PackBlockMatrix(weights.selector_hidden, df_cfg.selector_rank, hidden,
                        allocations, packed_bytes);
  }

  if (df_cfg.markov_rank > 0) {
    weights.markov_w1 =
        PackMatrixBf16(weights.markov_w1, cfg.vocab_size, df_cfg.markov_rank,
                       allocations, packed_bytes);
    weights.markov_w2 =
        PackMatrixBf16(weights.markov_w2, cfg.vocab_size, df_cfg.markov_rank,
                       allocations, packed_bytes);
  }
  if (!weights.conf_proj.empty()) {
    weights.conf_proj =
        CopyVectorF32(weights.conf_proj, hidden + df_cfg.markov_rank,
                      allocations, packed_bytes);
  }
  if (!weights.conf_proj_bias.empty()) {
    weights.conf_proj_bias =
        CopyVectorF32(weights.conf_proj_bias, 1, allocations, packed_bytes);
  }

  // Draft Transformer Layers
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    auto& layer = weights.layers[i];
    auto& transformer = layer.transformer;
    transformer.attn_norm =
        CopyVectorF32(transformer.attn_norm, hidden, allocations, packed_bytes);
    transformer.attn_q = PackBlockMatrix(transformer.attn_q, attention, hidden,
                                         allocations, packed_bytes);
    // Prompt target-feature injection projects a full context through K/V
    // with the dense batched GEMM path, so these two matrices retain BF16
    // storage even when the draft artifact is Q8_0.
    if (block4 >= 2 || KeepsOwnFormat(transformer.attn_k)) {
      layer.attn_k_block4 = copies.BuildStaged(transformer.attn_k, kv, hidden);
    }
    if (block4 >= 2 || KeepsOwnFormat(transformer.attn_v)) {
      layer.attn_v_block4 = copies.BuildStaged(transformer.attn_v, kv, hidden);
    }
    transformer.attn_k = PackMatrixBf16(transformer.attn_k, kv, hidden,
                                        allocations, packed_bytes);
    transformer.attn_v = PackMatrixBf16(transformer.attn_v, kv, hidden,
                                        allocations, packed_bytes);
    transformer.attn_output = PackBlockMatrix(
        transformer.attn_output, hidden, attention, allocations, packed_bytes);
    transformer.attn_q_norm = CopyVectorF32(
        transformer.attn_q_norm, cfg.head_dim, allocations, packed_bytes);
    transformer.attn_k_norm = CopyVectorF32(
        transformer.attn_k_norm, cfg.head_dim, allocations, packed_bytes);
    transformer.ffn_norm =
        CopyVectorF32(transformer.ffn_norm, hidden, allocations, packed_bytes);
    transformer.ffn_gate = PackBlockMatrix(transformer.ffn_gate, intermediate,
                                           hidden, allocations, packed_bytes);
    transformer.ffn_up = PackBlockMatrix(transformer.ffn_up, intermediate,
                                         hidden, allocations, packed_bytes);
    transformer.ffn_down = PackBlockMatrix(
        transformer.ffn_down, hidden, intermediate, allocations, packed_bytes);
    if (block4 >= 1) {
      layer.ffn_gate_block4 =
          copies.Build(transformer.ffn_gate, intermediate, hidden);
      layer.ffn_up_block4 =
          copies.Build(transformer.ffn_up, intermediate, hidden);
      layer.ffn_down_block4 =
          copies.Build(transformer.ffn_down, hidden, intermediate);
    }
    if (block4 >= 3) {
      layer.attn_q_block4 = copies.Build(transformer.attn_q, attention, hidden);
      layer.attn_output_block4 =
          copies.Build(transformer.attn_output, hidden, attention);
    }

    if (df_cfg.has_dynamic_conv) {
      const std::size_t dynamic_size = df_cfg.DynamicCoefficientCount(hidden);
      layer.attention_conv_base = CopyVectorF32(
          layer.attention_conv_base, hidden * df_cfg.conv_kernel_size * 2U,
          allocations, packed_bytes);
      layer.ffn_conv_base = CopyVectorF32(layer.ffn_conv_base,
                                          hidden * df_cfg.conv_kernel_size * 2U,
                                          allocations, packed_bytes);
      layer.attention_conv_projection =
          PackBlockMatrix(layer.attention_conv_projection, dynamic_size, hidden,
                          allocations, packed_bytes);
      layer.ffn_conv_projection =
          PackBlockMatrix(layer.ffn_conv_projection, dynamic_size, hidden,
                          allocations, packed_bytes);
    }
  }
  if (copies.kept > 0) {
    std::fprintf(stderr,
                 "dflash loader 4-bit copies: level %d, %zu bytes, built in "
                 "%.1f ms; kept %zu Q4_K/Q6_K matrices, %zu bytes\n",
                 block4, copies.bytes,
                 std::chrono::duration<double, std::milli>(copies.time).count(),
                 copies.kept, copies.kept_bytes);
  } else if (block4 >= 1) {
    std::fprintf(
        stderr,
        "dflash loader 4-bit copies: level %d, %zu bytes, built in "
        "%.1f ms\n",
        block4, copies.bytes,
        std::chrono::duration<double, std::milli>(copies.time).count());
  }
}

}  // namespace

QwenDFlashGpuModel::QwenDFlashGpuModel(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const core::GgufReader> target_reader,
    std::shared_ptr<const QwenGpuModel> target_model,
    speculative::QwenDFlashWeights weights, std::vector<void*> allocations,
    std::size_t packed_weight_bytes)
    : dflash_reader_(std::move(dflash_reader)),
      target_reader_(std::move(target_reader)),
      target_model_(std::move(target_model)),
      weights_(std::move(weights)),
      allocations_(std::move(allocations)),
      packed_weight_bytes_(packed_weight_bytes) {}

QwenDFlashGpuModel::~QwenDFlashGpuModel() {
  for (void* pointer : allocations_) {
    if (pointer != nullptr) {
      (void)hipFree(pointer);
    }
  }
}

std::shared_ptr<const QwenDFlashGpuModel> QwenDFlashGpuModel::Create(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model, std::string* error_msg) {
  if (dflash_reader == nullptr || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash reader and target GPU model are required";
    }
    return nullptr;
  }

  auto raw_weights =
      speculative::QwenDFlashWeights::LoadFromGguf(*dflash_reader, error_msg);
  if (!raw_weights.has_value()) {
    return nullptr;
  }

  const auto& target_config = target_model->GetConfig();
  if (target_config.inkling2) {
    if (!raw_weights->BindInklingTarget(target_config, error_msg)) {
      return nullptr;
    }
  } else {
    // Only an Inkling target normalizes its token embedding.
    raw_weights->embedding_norm = {};
  }
  const auto& draft_config = raw_weights->config;
  if (target_config.hidden_size != draft_config.hidden_size ||
      (target_config.vocab_size != draft_config.vocab_size &&
       !target_config.inkling2)) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target hidden/vocabulary dimensions do not match the "
          "draft";
    }
    return nullptr;
  }
  if (raw_weights->dflash_config.target_layer_ids.empty() ||
      raw_weights->dflash_config.target_layer_ids.back() >=
          TargetCaptureIdLimit(target_config)) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target layer taps exceed the target model layer count";
    }
    return nullptr;
  }
  // One place stays free for the final layer that an MTP head reads.
  if (raw_weights->dflash_config.target_layer_ids.size() >=
      QwenGpuArena::kMaxTargetLayerTaps) {
    if (error_msg != nullptr) {
      const auto taps = raw_weights->dflash_config.target_layer_ids.size();
      *error_msg = "the drafter reads " + std::to_string(taps) +
                   " layers of the model, more than the " +
                   std::to_string(QwenGpuArena::kMaxTargetLayerTaps - 1) +
                   " this version keeps";
    }
    return nullptr;
  }

  std::vector<void*> allocations;
  std::size_t packed_bytes = 0;
  try {
    speculative::QwenDFlashWeights weights = *raw_weights;
    for (const auto& region : dflash_reader->GetMappedRegions())
      core::PrefaultMappedRange(region.data, region.size);

    // Pack all private DFlash matrices and vectors into GPU device memory
    PackDFlashWeights(weights, allocations, packed_bytes);

    // Unconditionally bind GPU device pointers from the target model for tied
    // weights
    weights.token_embedding = target_model->GetWeights().token_embd;
    weights.output = target_model->GetWeights().output;
    if (target_config.inkling2) {
      const char* rows = "normalized with the drafter file's own copy";
      if (weights.embedding_norm_from_target) {
        const auto& norm = target_model->GetWeights().token_embd_norm;
        if (norm.empty() || norm.type != core::GgmlType::kF32 ||
            norm.num_elements != weights.config.hidden_size) {
          throw std::runtime_error(
              "the DFlash-2 drafter's rows need the target's "
              "token_embd_norm.weight and the target has none that fits");
        }
        weights.embedding_norm = norm;
        rows = "normalized with the target's norm (the drafter carries none)";
      } else if (weights.embedding_norm.empty()) {
        rows = "raw (the drafter was trained on the raw token table)";
      }
      if (weights.token_rows_by_switch) {
        rows = weights.embedding_norm_from_target
                   ? "normalized with the target's norm "
                     "(SUPERROC_DFLASH_TOKEN_ROWS=target)"
                   : "raw (SUPERROC_DFLASH_TOKEN_ROWS=raw)";
      }
      std::fprintf(stderr, "dflash loader token rows: %s\n", rows);
    }
    if (weights.output.type == core::GgmlType::kBF16 &&
        weights.output.num_elements %
                quant::QuantizedBlockElements(core::GgmlType::kQ8_0) ==
            0) {
      weights.output =
          QuantizeDraftHead(weights.output, allocations, packed_bytes);
    }
    if (const int shortlist_level = ShortlistHeadLevel();
        shortlist_level > 0 && weights.dflash_config.has_selector &&
        weights.output.type == core::GgmlType::kQ8_0) {
      weights.output_shortlist =
          BuildShortlistHead(weights.output, weights.config.hidden_size,
                             allocations, packed_bytes, shortlist_level);
    }

    return std::shared_ptr<const QwenDFlashGpuModel>(new QwenDFlashGpuModel(
        std::move(dflash_reader), nullptr, std::move(target_model),
        std::move(weights), std::move(allocations), packed_bytes));
  } catch (const std::exception& ex) {
    for (void* ptr : allocations) {
      if (ptr != nullptr)
        (void)hipFree(ptr);
    }
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return nullptr;
  }
}

std::shared_ptr<const QwenDFlashGpuModel>
QwenDFlashGpuModel::CreateWithSharedTarget(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const core::GgufReader> target_reader,
    std::string* error_msg) {
  if (dflash_reader == nullptr || target_reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash reader and target GGUF are required";
    }
    return nullptr;
  }

  auto raw_weights = speculative::QwenDFlashWeights::LoadFromGguf(
      *dflash_reader, error_msg,
      target_reader->GetMetadataString("general.architecture") == "qwen4exp");
  if (!raw_weights.has_value()) {
    return nullptr;
  }
  if (raw_weights->dflash_config.target_layer_ids.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash-2 draft declares no target layer taps";
    }
    return nullptr;
  }
  // Only an Inkling target normalizes its token embedding, and it is always
  // resident (Create).
  raw_weights->embedding_norm = {};
  // Tied token embedding and LM head come from the target file. Only these
  // two ranges are prefaulted; the target is otherwise far larger than the
  // drafter and stays on disk.
  if (!raw_weights->BindSharedTargetTensors(*target_reader, error_msg)) {
    return nullptr;
  }

  std::vector<void*> allocations;
  std::size_t packed_bytes = 0;
  try {
    speculative::QwenDFlashWeights weights = *raw_weights;
    for (const auto& region : dflash_reader->GetMappedRegions())
      core::PrefaultMappedRange(region.data, region.size);
    const std::size_t hidden = weights.config.hidden_size;
    const std::size_t vocab = weights.config.vocab_size;
    const auto target_bytes = [hidden](const models::QwenTensorRef& tensor) {
      const std::size_t row_bytes =
          quant::QuantizedRowBytes(tensor.type, hidden);
      const std::size_t rows = tensor.num_elements / hidden;
      return row_bytes * rows;
    };
    core::PrefaultMappedRange(weights.token_embedding.data,
                              target_bytes(weights.token_embedding));
    core::PrefaultMappedRange(weights.output.data,
                              target_bytes(weights.output));

    PackDFlashWeights(weights, allocations, packed_bytes);

    weights.token_embedding = PackBlockMatrix(
        weights.token_embedding, vocab, hidden, allocations, packed_bytes);
    weights.output = PackBlockMatrix(weights.output, vocab, hidden, allocations,
                                     packed_bytes);
    if (weights.token_embedding.empty() || weights.output.empty()) {
      throw std::runtime_error("DFlash-2 shared target tensors failed to pack");
    }
    if (weights.output.type == core::GgmlType::kBF16 &&
        weights.output.num_elements %
                quant::QuantizedBlockElements(core::GgmlType::kQ8_0) ==
            0) {
      weights.output =
          QuantizeDraftHead(weights.output, allocations, packed_bytes);
    }
    if (const int shortlist_level = ShortlistHeadLevel();
        shortlist_level > 0 && weights.dflash_config.has_selector &&
        weights.output.type == core::GgmlType::kQ8_0) {
      weights.output_shortlist = BuildShortlistHead(
          weights.output, hidden, allocations, packed_bytes, shortlist_level);
    }

    return std::shared_ptr<const QwenDFlashGpuModel>(new QwenDFlashGpuModel(
        std::move(dflash_reader), std::move(target_reader), nullptr,
        std::move(weights), std::move(allocations), packed_bytes));
  } catch (const std::exception& ex) {
    for (void* ptr : allocations) {
      if (ptr != nullptr)
        (void)hipFree(ptr);
    }
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return nullptr;
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
