#ifndef SUPERROC_CORE_GGUF_READER_HPP_
#define SUPERROC_CORE_GGUF_READER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "src/core/model_config.hpp"

namespace superroc::core {

/// GGML tensor types used by supported model artifacts.
enum class GgmlType : std::uint16_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  /// IQ2_XS: 2.3125 bits per weight, 74 bytes per 256 elements.
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  /// IQ1_S: 1.5625 bits per weight, 50 bytes per 256 elements.
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  /// IQ2_S: 2.5625 bits per weight, 82 bytes per 256 elements.
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kI32 = 26,
  /// IQ1_M: 1.75 bits per weight, 56 bytes per 256 elements.
  kIQ1_M = 29,
  kBF16 = 30,
  /// MXFP4: E2M1 4-bit codes with one shared E8M0 exponent per block of 32
  /// elements. 17 bytes per 32 elements (4.25 BPW).
  kMXFP4 = 39,
  /// NVFP4: E2M1 4-bit codes with one UE4M3-like scale byte per group of 16
  /// elements. 36 bytes per 64 elements (4.5 BPW).
  kNVFP4 = 40,
  /// Q2_0: fp16 scale and two-bit codes, 18 bytes per 64 elements
  /// (2.25 BPW). The scale is subtracted from the code: value =
  /// (code - 1) * d with code in 0..3.
  kQ2_0 = 42,
  /// E4M3: one signed 8-bit float (four exponent, three mantissa bits) per
  /// element, no blocks.
  kE4M3 = 43,
  /// ROCmFP4: E2M1-derived 4-bit codes plus dual half-block UE4M3
  /// scales. 18 bytes per 32 elements (4.5 BPW).
  kQ4_0_ROCMFP4 = 100,
  /// ROCmFP4 with a single per-block UE4M3 scale.
  /// 17 bytes per 32 elements (4.25 BPW).
  kQ4_0_ROCMFP4_FAST = 101,
  /// ROCmFPX Q8_0 variant: int8 values with a UE4M3 exponent scale.
  /// 33 bytes per 32 elements; load-time repacked to Q8_0 (lossless).
  kQ8_0_ROCMFPX = 103,
  /// The two ROCmFP4 types with step set 2 (rocm_fp4/fp4_steps.hpp): the same
  /// bytes with other step values. Only in files: OpenFile makes them types
  /// 100 and 101 and selects the set for the process.
  kQ4_0_ROCMFP4_STEPS2 = 130,
  kQ4_0_ROCMFP4_FAST_STEPS2 = 131,
  /// The same with step set 3.
  kQ4_0_ROCMFP4_STEPS3 = 132,
  kQ4_0_ROCMFP4_FAST_STEPS3 = 133,
  /// The same with step set 4.
  kQ4_0_ROCMFP4_STEPS4 = 134,
  kQ4_0_ROCMFP4_FAST_STEPS4 = 135,
  /// Dual 4-bit blocks with the fine scale byte (3 exponent, 5 fraction
  /// bits). 18 bytes for 32 weights, like type 100. Only the routed experts
  /// use it; the file still counts as step set 4.
  kQ4_0_ROCMFP4_FINE = 136,
  /// ROCmFP5: 32 even steps and one scale for 32 weights
  /// (rocm_fp4/fp5_block.hpp). 21 bytes per 32 elements (5.25 BPW).
  kQ5_0_ROCMFP5 = 141,
};

[[nodiscard]] constexpr std::string_view ToString(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return "F32";
    case GgmlType::kF16:
      return "F16";
    case GgmlType::kQ4_0:
      return "Q4_0";
    case GgmlType::kQ4_1:
      return "Q4_1";
    case GgmlType::kQ5_0:
      return "Q5_0";
    case GgmlType::kQ5_1:
      return "Q5_1";
    case GgmlType::kQ8_0:
      return "Q8_0";
    case GgmlType::kQ8_1:
      return "Q8_1";
    case GgmlType::kQ2_K:
      return "Q2_K";
    case GgmlType::kQ3_K:
      return "Q3_K";
    case GgmlType::kQ4_K:
      return "Q4_K";
    case GgmlType::kQ5_K:
      return "Q5_K";
    case GgmlType::kQ6_K:
      return "Q6_K";
    case GgmlType::kQ8_K:
      return "Q8_K";
    case GgmlType::kIQ2_XXS:
      return "IQ2_XXS";
    case GgmlType::kIQ2_XS:
      return "IQ2_XS";
    case GgmlType::kIQ3_XXS:
      return "IQ3_XXS";
    case GgmlType::kIQ1_S:
      return "IQ1_S";
    case GgmlType::kIQ4_NL:
      return "IQ4_NL";
    case GgmlType::kIQ3_S:
      return "IQ3_S";
    case GgmlType::kIQ2_S:
      return "IQ2_S";
    case GgmlType::kIQ4_XS:
      return "IQ4_XS";
    case GgmlType::kI32:
      return "I32";
    case GgmlType::kIQ1_M:
      return "IQ1_M";
    case GgmlType::kBF16:
      return "BF16";
    case GgmlType::kMXFP4:
      return "MXFP4";
    case GgmlType::kNVFP4:
      return "NVFP4";
    case GgmlType::kQ2_0:
      return "Q2_0";
    case GgmlType::kE4M3:
      return "E4M3";
    case GgmlType::kQ4_0_ROCMFP4:
      return "Q4_0_ROCMFP4";
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return "Q4_0_ROCMFP4_FAST";
    case GgmlType::kQ8_0_ROCMFPX:
      return "Q8_0_ROCMFPX";
    case GgmlType::kQ4_0_ROCMFP4_STEPS2:
      return "Q4_0_ROCMFP4_STEPS2";
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
      return "Q4_0_ROCMFP4_FAST_STEPS2";
    case GgmlType::kQ4_0_ROCMFP4_STEPS3:
      return "Q4_0_ROCMFP4_STEPS3";
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
      return "Q4_0_ROCMFP4_FAST_STEPS3";
    case GgmlType::kQ4_0_ROCMFP4_STEPS4:
      return "Q4_0_ROCMFP4_STEPS4";
    case GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
      return "Q4_0_ROCMFP4_FAST_STEPS4";
    case GgmlType::kQ4_0_ROCMFP4_FINE:
      return "Q4_0_ROCMFP4_FINE";
    case GgmlType::kQ5_0_ROCMFP5:
      return "Q5_0_ROCMFP5";
  }
  return "UNKNOWN";
}

/// GGUF metadata value types as specified by the GGUF binary format.
enum class GgufValueType : std::uint8_t {
  kUint8 = 0,
  kInt8 = 1,
  kUint16 = 2,
  kInt16 = 3,
  kUint32 = 4,
  kInt32 = 5,
  kFloat32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kUint64 = 10,
  kInt64 = 11,
  kFloat64 = 12,
};

/// Metadata entry holding typed scalar, string, or array data.
struct GgufMetadataValue {
  GgufValueType type{GgufValueType::kUint32};
  std::variant<std::uint64_t, std::int64_t, double, bool, std::string_view,
               std::vector<std::string_view>, std::vector<std::uint64_t>,
               std::vector<std::int64_t>, std::vector<double>>
      value;
};

/// Metadata and memory pointer for a single tensor inside the GGUF container.
struct GgufTensorInfo {
  std::string_view name;
  std::vector<std::uint64_t> dimensions;
  GgmlType type{GgmlType::kF16};
  std::uint64_t offset{0};
  const void* data{nullptr};
  std::size_t size_bytes{0};
  bool packed16{false};

  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    if (dimensions.empty()) {
      return 0;
    }
    std::uint64_t count = 1;
    for (const auto dimension : dimensions) {
      if (dimension == 0 ||
          count > std::numeric_limits<std::uint64_t>::max() / dimension) {
        return 0;
      }
      count *= dimension;
    }
    return count;
  }
};

/// One contiguous mapped GGUF file region. Split models expose one region per
/// shard while single-file and in-memory readers expose exactly one.
struct GgufMappedRegion {
  const void* data{nullptr};
  std::size_t size{0};
  /// Borrowed descriptor, valid for the reader lifetime; -1 for memory images.
  int file_descriptor{-1};
  /// Reader-owned anonymous memory (file_descriptor -1).
  bool anonymous{false};
};

/// Zero-copy, lightweight GGUF binary reader and tensor indexer.
class GgufReader {
public:
  ~GgufReader();

  GgufReader(const GgufReader&) = delete;
  GgufReader& operator=(const GgufReader&) = delete;
  GgufReader(GgufReader&& other) noexcept;
  GgufReader& operator=(GgufReader&& other) noexcept;

  /// What a file is to its caller. The tensor overlay
  /// (SUPERROC_TENSOR_OVERLAY) replaces tensors of the model file only: a
  /// draft model, an MTP head or a vision projector is read as it is, also
  /// when it holds a tensor of the same name.
  enum class FileRole : std::uint8_t {
    kModel,
    kSidecar,
    /// The model file for a loader that converts ROCmFPX itself while it
    /// uploads: like kModel, but those tensors keep their stored type.
    kModelStored,
    /// Metadata/tensor-table only; no tensor overlay, no ROCmFPX repack;
    /// tensor data pointers may hold unconverted types.
    kMetadata,
  };

  /// The role of a draft or head file named beside `model`: when it is the
  /// model file itself it stays the model, and the overlay applies to it.
  [[nodiscard]] static FileRole SidecarRole(
      const std::filesystem::path& file, const std::filesystem::path& model) {
    std::error_code error;
    return std::filesystem::equivalent(file, model, error) && !error
               ? FileRole::kModel
               : FileRole::kSidecar;
  }

  /// Memory-maps a .gguf file from disk and parses metadata and tensor headers.
  /// loom-gguf:DIR[#PRESET] explicitly selects local text target weights only.
  [[nodiscard]] static std::unique_ptr<GgufReader> OpenFile(
      const std::filesystem::path& path, std::string* error_msg = nullptr,
      FileRole role = FileRole::kModel);

  /// Parses a GGUF file from an existing in-memory buffer without file mapping.
  [[nodiscard]] static std::unique_ptr<GgufReader> OpenMemory(
      const void* data, std::size_t size, std::string* error_msg = nullptr);

  /// Load-time repack of type-103 (Q8_0_ROCMFPX) tensors to Q8_0. Returns
  /// `base` unchanged when no tensor has type 103. Otherwise the returned
  /// reader owns one anonymous mapping with every tensor's bytes (103 blocks
  /// repacked to Q8_0) and keeps `base` alive in shards_.
  [[nodiscard]] static std::unique_ptr<GgufReader> RepackRocmFpx(
      std::unique_ptr<GgufReader> base, std::string* error_msg = nullptr);

  /// One qwen35moe expert tensor a model-file load re-encodes to Q8_0.
  /// Community "dynamic" quants keep some routed or shared experts in a type
  /// the expert kernels do not execute (BF16, F16, Q3_K, ...). `name` and
  /// `from` borrow the reader the plan was computed from.
  struct QwenMoeExpertReencode {
    std::string_view name;
    GgmlType from = GgmlType::kF32;
  };

  /// The expert tensors of a qwen35moe, Flint or Gemma 4 model file whose type
  /// the expert kernels do not take but the host dequantizers
  /// (quant/ggml_dequant.*) read, so a load re-encodes them to Q8_0. Empty for
  /// every other architecture, and for a file whose expert types are already
  /// supported: those files take exactly the old load path.
  [[nodiscard]] static std::vector<QwenMoeExpertReencode>
  QwenMoeExpertReencodePlan(const GgufReader& reader);

  /// Load-time re-encode of those tensors to Q8_0 in one reader-owned
  /// anonymous mapping, so the trunk's existing K-quant/Q8_0 expert path and
  /// the MTP draft's Q8_0 expert GEMV execute them. Returns `base` unchanged
  /// when the plan is empty.
  [[nodiscard]] static std::unique_ptr<GgufReader> RepackQwenMoeExperts(
      std::unique_ptr<GgufReader> base, std::string* error_msg = nullptr);

  /// Expert routers (`blk.N.ffn_gate_inp.weight`) stored in BF16 or F16 are
  /// widened to F32, which the router kernels read; exact, a few MB. Returns
  /// `base` unchanged when every router is F32 already.
  [[nodiscard]] static std::unique_ptr<GgufReader> WidenRouters(
      std::unique_ptr<GgufReader> base, std::string* error_msg = nullptr);

  /// One tensor a load converts to a type the engine takes. `name` borrows
  /// the reader the plan was computed from; `to` is Q8_0, BF16, F16 or F32.
  struct TensorConversion {
    std::string name;
    GgmlType to = GgmlType::kF32;
    bool packed16 = false;
  };

  /// The type `from` becomes when none of `accepted` is `from` itself: Q8_0
  /// when accepted, else BF16, F16, F32 in that order. Nullopt when `from`
  /// is already accepted, when no accepted type is a conversion target, or
  /// when the host cannot read `from` (fail closed: the binder refuses it).
  [[nodiscard]] static std::optional<GgmlType> ConversionTarget(
      GgmlType from, std::span<const GgmlType> accepted);

  /// Whether `total` converted bytes fit the host memory `available` with 2
  /// GiB of headroom for the loader beside them. True when `available` is
  /// unknown (nullopt): the fallocate reserve behind the check is the second
  /// line of defense then. A memfd has no size limit of its own, so without
  /// this check the first write past the free memory would kill the process
  /// instead of failing cleanly.
  [[nodiscard]] static bool ConversionFits(
      std::size_t total, std::optional<std::uint64_t> available);

  /// Reserves `total` bytes through `reserve(offset, length)` in pieces of 256
  /// MiB and returns 0, or the errno of the piece that failed for good. One
  /// call over many GiB of a memfd returns ENOMEM while the kernel gives page
  /// cache back, although the memory is there a moment later; a piece keeps
  /// what it got and is asked for again, `retries` times with `wait` between.
  /// `reserve` returns 0 or an errno. EINTR is asked again without counting.
  [[nodiscard]] static int ReserveInPieces(
      std::size_t total,
      const std::function<int(std::size_t, std::size_t)>& reserve,
      const std::function<void()>& wait, int retries = 20);

  /// Load-time conversion of the listed tensors to their target types: rows
  /// are read with the host dequantizer of the stored type and written with
  /// quant::QuantizeQ8_0 (Q8_0) or as floats, on all cores, the source pages
  /// dropped behind it like the repacks above. Refuses up front when the
  /// converted bytes plus headroom do not fit the available host memory
  /// ("not enough memory to convert ..."), so a memfd never outgrows the
  /// machine. Returns `base` unchanged when the list is empty, so files that
  /// need nothing take exactly the old path with no new line. The converted
  /// tensors point into one memfd-backed region (this family's stager reads
  /// every shard through a file descriptor); the rest stays with the base,
  /// which stays alive in shards_. Records one `[load] converted ...` line
  /// in the returned reader; LogConversionLine prints it after the bind
  /// succeeds, so a failed bind shows only its error.
  [[nodiscard]] static std::unique_ptr<GgufReader> ConvertTensors(
      std::unique_ptr<GgufReader> base, std::span<const TensorConversion> list,
      std::string* error_msg = nullptr);

  /// Gives the converted region's host pages back after the device upload:
  /// the bytes stay mapped (tensor pointers keep working) but their shmem
  /// pages are dropped, so a converted load settles at file pages plus
  /// device memory. Call only after the upload of every shard finished
  /// (WeightUpload::Finish): no host reader touches converted bytes past
  /// that point. No-op when this reader converted nothing.
  void ReleaseConvertedPages() const;

  /// True for the memfd-backed region ConvertTensors appended to
  /// GetMappedRegions. The file cache walker must skip it: its pages are
  /// gone after ReleaseConvertedPages, and caching them would fault zeros
  /// back into memory.
  [[nodiscard]] bool IsConvertedRegion(const GgufMappedRegion& region) const;

  /// Prints the `[load] converted ...` line ConvertTensors recorded, naming
  /// each tensor when five or fewer were converted. Prints nothing when this
  /// reader converted nothing, so files that bind as they are load exactly
  /// as before with no new line.
  void LogConversionLine() const;

  [[nodiscard]] std::uint32_t GetVersion() const noexcept { return version_; }
  [[nodiscard]] std::uint64_t GetTensorCount() const noexcept {
    return tensors_.size();
  }
  [[nodiscard]] std::uint64_t GetMetadataCount() const noexcept {
    return metadata_.size();
  }
  [[nodiscard]] std::uint64_t GetAlignment() const noexcept {
    return alignment_;
  }
  /// Returns the contiguous backing pointer for single-file readers only.
  [[nodiscard]] const void* GetData() const noexcept { return data_; }
  [[nodiscard]] std::size_t GetSize() const noexcept { return size_; }
  [[nodiscard]] std::span<const GgufMappedRegion> GetMappedRegions()
      const noexcept {
    return mapped_regions_;
  }
  [[nodiscard]] std::span<const GgufMappedRegion> GetIdentityRegions()
      const noexcept {
    if (!identity_regions_.empty()) {
      return identity_regions_;
    }
    return mapped_regions_;
  }
  [[nodiscard]] bool IsRocmFpxRepacked() const noexcept {
    return rocmfpx_repacked_;
  }

  /// Metadata lookup helpers
  [[nodiscard]] const GgufMetadataValue* FindMetadata(
      std::string_view key) const noexcept;
  [[nodiscard]] std::optional<std::string_view> GetMetadataString(
      std::string_view key) const noexcept;
  [[nodiscard]] std::optional<std::uint32_t> GetMetadataUint32(
      std::string_view key) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> GetMetadataUint64(
      std::string_view key) const noexcept;
  [[nodiscard]] std::optional<float> GetMetadataFloat32(
      std::string_view key) const noexcept;
  [[nodiscard]] std::optional<bool> GetMetadataBool(
      std::string_view key) const noexcept;
  [[nodiscard]] std::vector<std::string_view> GetMetadataStringArray(
      std::string_view key) const;
  /// Which of `layers` layers look at a sliding window: a list with one entry
  /// per layer, or one number N for "every Nth layer sees everything".
  [[nodiscard]] std::vector<std::uint64_t> SlidingWindowPattern(
      std::string_view key, std::uint32_t layers) const;
  /// GLIMMER: bool/uint arrays are stored as uint64. Int arrays are accepted
  /// when every value is non-negative. A negative element returns empty.
  [[nodiscard]] std::vector<std::uint64_t> GetMetadataUintArray(
      std::string_view key) const;
  /// Tensor lookup helpers
  [[nodiscard]] const GgufTensorInfo* FindTensor(
      std::string_view name) const noexcept;
  [[nodiscard]] bool HasTensor(std::string_view name) const noexcept;
  [[nodiscard]] std::span<const GgufTensorInfo> GetTensors() const noexcept {
    return tensors_;
  }

  /// Extracts and validates model configuration from embedded config or
  /// standard keys.
  [[nodiscard]] std::optional<ModelConfig> ExtractModelConfig(
      std::string* error_msg = nullptr) const;

  /// Names the weight format this file was produced in, for benchmark and
  /// diagnostic output: the tensor type that holds the most elements. The
  /// recorded `general.file_type` is not used, because some published files
  /// carry a stale one. Never empty.
  [[nodiscard]] std::string GetQuantizationLabel() const;

  /// Inspects presence of MTP speculative tensors
  [[nodiscard]] bool HasMtpTensors() const noexcept;

  /// Inspects presence of vision encoder tensors
  [[nodiscard]] bool HasVisionTensors() const noexcept;

private:
  GgufReader() = default;

  [[nodiscard]] static std::unique_ptr<GgufReader> OpenSingleFile(
      const std::filesystem::path& path, std::string* error_msg);
  [[nodiscard]] static std::unique_ptr<GgufReader> OpenSplitFileSet(
      const std::filesystem::path& path, std::unique_ptr<GgufReader> first,
      std::string* error_msg, std::span<const std::filesystem::path> declared);
  /// SUPERROC_TENSOR_OVERLAY names GGUF files whose tensors are read in
  /// place of the copies of the same name, so a few sharper tensors need no
  /// new model file. Several files join with ';' and apply in order, so a
  /// later file wins a tensor two files hold. A tensor the model does not
  /// have is ignored; other dimensions are an error.
  [[nodiscard]] static std::unique_ptr<GgufReader> ApplyTensorOverlay(
      std::unique_ptr<GgufReader> base, std::string* error_msg);
  /// Selects the step set of the file's 4-bit tensors for the process and
  /// gives those of set 2 the types the kernels know. Null when the file holds
  /// both sets, or when the process already runs with the other one.
  [[nodiscard]] static std::unique_ptr<GgufReader> ResolveFp4Steps(
      std::unique_ptr<GgufReader> base, std::string* error_msg);

  bool ParseHeaders(std::string* error_msg);

  const std::uint8_t* data_{nullptr};
  void* mmap_addr_{nullptr};
  std::size_t size_{0};
  int fd_{-1};
  bool owns_mmap_{false};
  /// Anonymous repack buffer owned by RepackRocmFpx readers (munmap on
  /// destruction; moved, never copied). ConvertTensors readers reuse the
  /// field for the converted memfd mapping (same lifetime);
  /// ReleaseConvertedPages tells the two apart through converted_fd_.
  void* anon_addr_{nullptr};
  std::size_t anon_size_{0};
  /// memfd backing the ConvertTensors region (closed on destruction; moved,
  /// never copied). -1 when this reader owns no converted region. The region
  /// is shared, not anonymous: the stager reads every shard through a file
  /// descriptor, which an anonymous mapping cannot give it.
  int converted_fd_{-1};
  /// Tensors ConvertTensors converted, for the deferred `[load] converted`
  /// line LogConversionLine prints after the bind succeeds.
  struct ConvertedTensorLine {
    std::string name;
    GgmlType from = GgmlType::kF32;
    GgmlType to = GgmlType::kF32;
    std::size_t packed_extra = 0;
  };
  std::vector<ConvertedTensorLine> converted_lines_;
  std::size_t converted_bytes_{0};

  std::uint32_t version_{0};
  std::uint64_t alignment_{32};
  std::unordered_map<std::string_view, GgufMetadataValue> metadata_;
  std::vector<GgufTensorInfo> tensors_;
  std::unordered_map<std::string_view, std::size_t> tensor_index_;
  std::vector<GgufMappedRegion> mapped_regions_;
  std::vector<GgufMappedRegion> identity_regions_;
  bool rocmfpx_repacked_{false};
  std::vector<std::unique_ptr<GgufReader>> shards_;
};

}  // namespace superroc::core

#endif  // SUPERROC_CORE_GGUF_READER_HPP_
