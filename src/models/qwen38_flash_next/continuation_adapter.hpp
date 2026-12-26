#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_CONTINUATION_ADAPTER_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_CONTINUATION_ADAPTER_HPP_

#include "src/cache/adapter.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/models/qwen38_flash_next/continuation_layout.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace superroc::models::qwen38_flash_next {

// The caller supplies the complete artifact/tokenizer/template identity. The
// adapter adds its state ABI, context and execution policy. Slots own public
// model sessions, so the runner uses the same Sync/Decode API as legacy
// serving.
class ContinuationAdapter final : public cache::Adapter {
public:
  ContinuationAdapter(std::shared_ptr<Model>, core::SessionMode,
                      std::uint32_t context, cache::Identity);
  ~ContinuationAdapter() override;
  /// Bytes one checkpoint at `tokens` takes: its rows and its private state.
  [[nodiscard]] static std::size_t CheckpointBytes(const Model&,
                                                   core::SessionMode,
                                                   std::uint32_t context,
                                                   std::uint32_t tokens);
  [[nodiscard]] Session& GetSession(cache::Slot&);
  // Capture synchronously while the coherent boundary is exposed; settle
  // all transfers before the callback returns and the shared arena is reused.
  void PrefillThrough(cache::Slot&, std::span<const std::int32_t>,
                      std::uint32_t boundary, const std::function<void()>&);
  /// Dual in-pass capture: one pass freezing the earlier
  /// boundary_first (P) and boundary (S). The consumer runs once per frozen
  /// view, in ascending boundary order, receiving that view's boundary.
  void PrefillThroughPair(cache::Slot&, std::span<const std::int32_t>,
                          std::uint32_t boundary_first, std::uint32_t boundary,
                          const std::function<void(std::uint32_t)>&);
  /// Single in-pass capture: one pass freezing only `boundary` (P) while it
  /// runs on to the prompt end. The consumer runs once for that view.
  void PrefillThroughBoundary(cache::Slot&, std::span<const std::int32_t>,
                              std::uint32_t boundary,
                              const std::function<void(std::uint32_t)>&);
  /// Grid in-pass capture: one pass freezing every `grid` row it covers, and
  /// the pair's boundary_first (P) and boundary (S) when they are nonzero.
  /// The consumer runs once per frozen view, in ascending boundary order.
  /// `next` names the tokens of the following pass.
  void PrefillThroughGrid(cache::Slot&, std::span<const std::int32_t>,
                          std::span<const std::uint32_t> grid,
                          std::uint32_t boundary_first, std::uint32_t boundary,
                          std::span<const std::int32_t> next,
                          const std::function<void(std::uint32_t)>&);
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes) const {
    return layout_.BackingPlan(ram_bytes, model_->DecodeConcurrency());
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&, cache::Rows) const override;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows,
      cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  class State;
  struct Region;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId) const;
  [[nodiscard]] Region PrivateRegion(State&, const ContinuationComponent&,
                                     bool loading) const;
  [[nodiscard]] void* RowData(State&, const ContinuationComponent&) const;
  [[nodiscard]] cache::Completion Transfer(
      State&, bool load, cache::Stream&,
      const std::function<void(superroc::hip::TransferStream&)>&);
  std::shared_ptr<Model> model_;
  core::SessionMode mode_;
  std::uint32_t context_;
  ContinuationLayout layout_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};
}  // namespace superroc::models::qwen38_flash_next
#endif
