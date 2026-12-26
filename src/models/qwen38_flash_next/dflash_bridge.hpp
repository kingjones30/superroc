#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_DFLASH_BRIDGE_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_DFLASH_BRIDGE_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace superroc::core {
class GgufReader;
}
namespace superroc::hip {
class QwenDFlashGpuExecutor;
class QwenDFlashGpuModel;
}  // namespace superroc::hip

namespace superroc::models::qwen38_flash_next {

// A private draft cache per session. Only Append advances the committed
// position. Propose never commits the anchor or its predictions.
struct Q4Price75;
class DFlashBridge final {
public:
  [[nodiscard]] static std::unique_ptr<DFlashBridge> Open(
      const char* path, std::shared_ptr<const core::GgufReader> target,
      std::uint32_t max_context, std::string* error);
  // Keep the validated model alive after the probe bridge is released.
  // Only the packed, read-only weights and topology cross session boundaries.
  using Weights = std::shared_ptr<const hip::QwenDFlashGpuModel>;
  [[nodiscard]] Weights SharedWeights() const noexcept { return weights_; }
  [[nodiscard]] static std::unique_ptr<DFlashBridge> OpenShared(
      Weights weights, std::uint32_t max_context, std::string* error);
  ~DFlashBridge();

  [[nodiscard]] std::span<const std::uint32_t> Layers() const noexcept;
  /// A borrowed span of device memory, valid until the next target pass.
  [[nodiscard]] bool Append(std::span<const float> features,
                            std::uint32_t position, std::uint32_t rows,
                            std::string* error);
  struct BatchAppendRow {
    DFlashBridge* bridge;
    std::span<const float> features;
    std::uint32_t position;
    std::uint32_t rows;
  };
  // Borrow accepted prefixes from the completed target pass. On failure
  // the caller must desynchronize all participating bridges.
  [[nodiscard]] static bool AppendBatch(std::span<const BatchAppendRow> rows,
                                        std::string* error);
  [[nodiscard]] bool Propose(std::int32_t anchor, std::uint32_t position,
                             std::uint32_t limit,
                             std::vector<std::int32_t>* drafts, unsigned price,
                             std::string* error, bool path_share = false,
                             const Q4Price75* state = nullptr,
                             unsigned mode75 = 0,
                             std::span<const std::uint32_t> seen = {},
                             float bias = 0.F);
  // Greedy proposals only. Each row retains its own cache and price history.
  // The caller runs the scalar route for prefix pricing or a presence bias.
  struct BatchRow {
    DFlashBridge* bridge;
    std::int32_t anchor;
    std::uint32_t position;
    std::uint32_t limit;
    std::vector<std::int32_t>* drafts;
    const Q4Price75* state{nullptr};
    unsigned mode75{0};
    bool path_share{false};
  };
  [[nodiscard]] static bool ProposeBatch(std::span<const BatchRow> rows,
                                         std::string* error);
  void ConfigureDraftVocab(const std::vector<std::uint32_t>& special_ids);
  void Reset() noexcept;
  /// Continues at `position` without the earlier rows, for a target restored
  /// from a snapshot whose features are gone. The drafter then counts from
  /// here: its rotary attention only sees distances.
  void StartAt(std::uint32_t position) noexcept;

private:
  DFlashBridge(Weights weights,
               std::unique_ptr<hip::QwenDFlashGpuExecutor> executor);
  Weights weights_;
  std::unique_ptr<hip::QwenDFlashGpuExecutor> executor_;
  std::uint32_t origin_{0};  ///< target position of the drafter's row 0

  /// The committed length in target positions.
  [[nodiscard]] std::uint32_t Committed() const noexcept;
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_DFLASH_BRIDGE_HPP_
