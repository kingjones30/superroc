// Which Ling files draft with their own MTP block without being asked.
#include <cstdio>
#include <utility>

#include "src/models/ling3/weights.hpp"

namespace {

using superroc::core::GgmlType;
using superroc::models::ling3::ModelWeights;
using superroc::models::ling3::MoeWeights;

constexpr float kStored = 0.0F;

void Fill(MoeWeights* moe, GgmlType gate, GgmlType up, GgmlType down) {
  for (auto [tensor, type] :
       {std::pair{&moe->gate_exps, gate}, std::pair{&moe->up_exps, up},
        std::pair{&moe->down_exps, down}}) {
    tensor->data = &kStored;
    tensor->type = type;
  }
}

/// A dense layer and two mixture layers, with a block of its own.
ModelWeights File(GgmlType experts, GgmlType block) {
  ModelWeights w;
  w.layers.resize(3);
  Fill(&w.layers[1].moe, experts, experts, experts);
  Fill(&w.layers[2].moe, experts, experts, GgmlType::kQ4_0_ROCMFP4_FAST);
  Fill(&w.mtp.moe, block, block, block);
  w.mtp_head.eh_proj.data = &kStored;
  return w;
}

int g_failed = 0;

void Expect(bool ok, const char* what) {
  if (ok)
    return;
  std::fprintf(stderr, "FAILED: %s\n", what);
  ++g_failed;
}

}  // namespace

int main() {
  using superroc::models::ling3::DraftsByDefault;
  constexpr auto kFp4 = GgmlType::kQ4_0_ROCMFP4_FAST;
  constexpr auto kQ8 = GgmlType::kQ8_0;
  Expect(DraftsByDefault(File(kFp4, kQ8)), "the measured layout drafts");
  Expect(DraftsByDefault(File(GgmlType::kQ4_0_ROCMFP4, kQ8)),
         "with either ROCmFP4 form");
  Expect(!DraftsByDefault(File(GgmlType::kQ4_0, kQ8)), "a stock file does not");
  Expect(!DraftsByDefault(File(kFp4, kFp4)), "nor a block in four bits");
  ModelWeights bare = File(kFp4, kQ8);
  bare.mtp_head.eh_proj.data = nullptr;
  Expect(!DraftsByDefault(bare), "nor a file without the block");
  Expect(!DraftsByDefault(ModelWeights{}), "nor an empty file");
  std::printf("LING3_DRAFT_DEFAULT %d failed\n", g_failed);
  return g_failed == 0 ? 0 : 1;
}
