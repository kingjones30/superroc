#include "src/models/qwen/hip/mtp/kat_mtp_pmin.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int fails = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL " << what << "\n";
    ++fails;
  }
}

bool Near(float got, float want, float tol) {
  return std::fabs(got - want) <= tol;
}

}  // namespace

int main() {
  using superroc::hip::MtpTop1Probability;
  Expect(MtpTop1Probability({}) == 0.0F, "empty");
  Expect(Near(MtpTop1Probability(std::vector<float>{3.0F}), 1.0F, 1e-6F),
         "one logit");

  const std::vector<float> equal(10, 1.0F);
  Expect(Near(MtpTop1Probability(equal), 0.1F, 1e-5F), "ten equal");

  std::vector<float> peaked(10, -20.0F);
  peaked[3] = 5.0F;
  Expect(Near(MtpTop1Probability(peaked), 1.0F, 1e-4F), "one peak");

  // Two equal peaks anywhere in the row share the mass.
  std::vector<float> two(4096, -40.0F);
  two[0] = 8.0F;
  two[4095] = 8.0F;
  Expect(Near(MtpTop1Probability(two), 0.5F, 1e-4F), "two peaks");

  // Every row counts: 99 rows one unit below the peak take most of the mass.
  std::vector<float> crowd(100, 1.0F);
  crowd[7] = 2.0F;
  const float expected_crowd = 1.0F / (1.0F + (99.0F * std::exp(-1.0F)));
  Expect(Near(MtpTop1Probability(crowd), expected_crowd, 1e-5F),
         "the whole row is summed");

  // Logits that are not finite add nothing, and never become the peak.
  std::vector<float> odd = peaked;
  odd.push_back(-std::numeric_limits<float>::infinity());
  odd.push_back(std::nanf(""));
  odd.push_back(std::numeric_limits<float>::infinity());
  Expect(Near(MtpTop1Probability(odd), MtpTop1Probability(peaked), 1e-6F),
         "non-finite logits are ignored");
  const std::vector<float> none{std::nanf(""),
                                std::numeric_limits<float>::infinity()};
  Expect(MtpTop1Probability(none) == 0.0F, "no finite logit");

  // An unparsable SUPERROC_MTP_PMIN must not silently disable the gate.
  unsetenv("SUPERROC_MTP_PMIN");
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 0.0F, 0.0F), "unset p-min is 0");
  setenv("SUPERROC_MTP_PMIN", "abc", 1);
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 0.0F, 0.0F),
         "unparsable p-min falls back to 0");
  setenv("SUPERROC_MTP_PMIN", "0.5", 1);
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 0.5F, 1e-6F), "0.5 parses");
  setenv("SUPERROC_MTP_PMIN", "5", 1);
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 1.0F, 1e-6F), "5 clamps to 1");
  setenv("SUPERROC_MTP_PMIN", "-2", 1);
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 0.0F, 1e-6F), "-2 clamps to 0");
  setenv("SUPERROC_MTP_PMIN", "nan", 1);
  Expect(Near(superroc::hip::MtpPMinFromEnv(), 0.0F, 0.0F),
         "nan falls back to 0");
  unsetenv("SUPERROC_MTP_PMIN");

  // A chain drafted in one go is cut at its first unsure token, whatever
  // follows it; without a gate it stays whole.
  using superroc::hip::MtpConfidentPrefix;
  const std::vector<float> chain{0.9F, 0.5F, 0.49F, 0.99F};
  Expect(MtpConfidentPrefix(chain, 0.5F) == 2, "stops at the first unsure one");
  Expect(MtpConfidentPrefix(chain, 0.95F) == 0, "an unsure start drafts none");
  Expect(MtpConfidentPrefix(chain, 0.3F) == 4, "a sure chain stays whole");
  Expect(MtpConfidentPrefix(chain, 0.0F) == 4, "no gate keeps everything");
  Expect(MtpConfidentPrefix({}, 0.5F) == 0, "an empty chain");

  // Unset: a dense and a MoE block each gate at their own default.
  using superroc::hip::MtpEffectivePMin;
  Expect(
      Near(MtpEffectivePMin(false), superroc::hip::kMtpDensePMinDefault, 0.0F),
      "dense default");
  Expect(Near(MtpEffectivePMin(true), superroc::hip::kMtpMoePMinDefault, 0.0F),
         "and the MoE default on a MoE block");
  setenv("SUPERROC_MTP_PMIN", "0", 1);
  Expect(MtpEffectivePMin(false) == 0.0F, "0 turns the dense gate off");
  setenv("SUPERROC_MTP_PMIN", "0.7", 1);
  Expect(Near(MtpEffectivePMin(false), 0.7F, 1e-6F) &&
             Near(MtpEffectivePMin(true), 0.7F, 1e-6F),
         "a set value applies to both kinds");
  unsetenv("SUPERROC_MTP_PMIN");

  // A mixture's own block drafts without being asked only with every matrix in
  // Q8_0. One in another type would fail the load of a file that nobody asked
  // to draft with.
  using superroc::core::GgmlType;
  using Block = superroc::models::QwenLayerWeights;
  using superroc::hip::MoeMtpDraftsByDefault;
  const float stored = 0.0F;
  const superroc::models::QwenTensorRef q8{&stored, GgmlType::kQ8_0, 1};
  Block whole;
  whole.nextn_eh_proj = q8;
  whole.attn_q = whole.attn_k = whole.attn_v = whole.attn_output = q8;
  whole.ffn_gate_exps = whole.ffn_up_exps = whole.ffn_down_exps = q8;
  Expect(MoeMtpDraftsByDefault(whole), "a block without shared experts");
  whole.ffn_gate_shexp = whole.ffn_up_shexp = whole.ffn_down_shexp = q8;
  Expect(MoeMtpDraftsByDefault(whole), "a block in Q8_0 drafts by default");
  Expect(!MoeMtpDraftsByDefault({}), "an empty block does not");
  constexpr std::array kMatrices{
      &Block::nextn_eh_proj, &Block::attn_q,        &Block::attn_k,
      &Block::attn_v,        &Block::attn_output,   &Block::ffn_gate_exps,
      &Block::ffn_up_exps,   &Block::ffn_down_exps, &Block::ffn_gate_shexp,
      &Block::ffn_up_shexp,  &Block::ffn_down_shexp};
  for (const auto matrix : kMatrices) {
    for (const auto type :
         {GgmlType::kQ4_0_ROCMFP4_FAST, GgmlType::kQ4_K, GgmlType::kQ6_K,
          GgmlType::kIQ4_XS, GgmlType::kBF16}) {
      Block block = whole;
      (block.*matrix).type = type;
      Expect(!MoeMtpDraftsByDefault(block), "one matrix in another type");
    }
    Block block = whole;
    block.*matrix = {};
    Expect(!MoeMtpDraftsByDefault(block), "one matrix missing");
  }

  if (fails != 0) {
    std::cerr << "KAT_MTP_PMIN FAIL " << fails << "\n";
    return 1;
  }
  std::cout << "KAT_MTP_PMIN PASS\n";
  return 0;
}
