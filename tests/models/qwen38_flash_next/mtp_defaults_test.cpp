#include "src/models/qwen38_flash_next/mtp_defaults.hpp"

#include <iostream>
#include <stdexcept>

namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckHnormDefaults() {
  // The 2560-wide profile keeps the per-stream norm; the 2048-wide profile
  // drafts better with the whole-row norm.
  Require(qfn::MtpHnormPerStream(nullptr, 2560),
          "unset hnorm on the 2560-wide profile left the per-stream norm");
  Require(!qfn::MtpHnormPerStream(nullptr, 2048),
          "unset hnorm on the 2048-wide profile kept the per-stream norm");
  Require(!qfn::MtpHnormPerStream("", 2048),
          "empty hnorm on the 2048-wide profile kept the per-stream norm");
  Require(qfn::MtpHnormPerStream("1", 2048),
          "hnorm=1 did not select the per-stream norm");
  Require(!qfn::MtpHnormPerStream("0", 2560),
          "hnorm=0 did not select the whole-row norm");
  Require(!qfn::MtpHnormPerStream("x", 2560),
          "hnorm text other than 1 did not select the whole-row norm");
}

void CheckProposalGateDefaults() {
  Require(qfn::MtpProposalGate(nullptr, 2560) < 0.F,
          "unset gate on the 2560-wide profile gated drafts");
  Require(qfn::MtpProposalGate(nullptr, 2048) == 0.5F,
          "unset gate on the 2048-wide profile is not 0.5");
  Require(qfn::MtpProposalGate("0.6", 2048) == 0.6F, "gate 0.6 did not parse");
  Require(qfn::MtpProposalGate("off", 2048) < 0.F,
          "gate text that is not a number did not turn the gate off");
  Require(qfn::MtpProposalGate("2", 2560) == 1.F, "gate 2 did not clamp to 1");
  Require(qfn::MtpProposalGate("-1", 2048) == 0.F,
          "gate -1 did not clamp to 0");
  Require(qfn::MtpProposalGate("", 2560) < 0.F,
          "empty gate text gated the 2560-wide profile");
}

int main() {
  try {
    CheckHnormDefaults();
    CheckProposalGateDefaults();
    std::cout << "MTP drafter defaults: per-profile hnorm norm and proposal "
                 "gate pass for both profiles\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
