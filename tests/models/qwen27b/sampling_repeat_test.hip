// LaunchGPUSampling and LaunchGPUSpeculativeSampling must give the same
// answer every time they run on the same inputs, alone on the GPU and while
// other work shares it. One process launches each case many times; two input
// sets with different answers alternate, so a result that is read too early
// or computed from the other set's uploads shows up as the other set's
// answer. The cases are chosen so that the answer depends on every input a
// launch uploads: the logits, the penalty records, the draft ids and the
// draft probabilities.
//
// Usage: test [launches] [style] [case name part]
//   style serve  one stream and one workspace for all launches; the result is
//                read with two asynchronous copies and one stream wait, as
//                the executor reads it
//         fresh  default stream; logits, result words and workspace are
//                allocated for each launch and read with synchronous copies
//         all    both (default)
// Each line gives, per style and case, the launches, the wrong results, and
// how many of those equal the other input set's answer. Fails at the end if
// any result was wrong. Run it beside a second copy to check the shared-GPU
// case.
#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace {

void CheckHip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

struct Answer {
  std::uint32_t token;
  std::uint32_t accepted;
};

// Everything one launch uploads or passes, and the answer it must give.
struct Inputs {
  std::vector<float> logits;
  std::vector<superroc::sampling::TokenPenalty> penalties;
  std::vector<std::uint32_t> draft_ids;
  std::vector<float> draft_probabilities;
  std::uint32_t draft_token{0};
  float draft_token_probability{0.0F};
  double acceptance_uniform{0.0};
  double residual_uniform{0.0};
  float temperature{1.0F};
  float repeat_penalty{1.0F};
  Answer want{};
};

enum class Kind { kPeak, kPenalty, kDraftTable, kMaxSlot, kMaxSlotFive };

struct Case {
  const char* name;
  Kind kind;
  std::size_t vocab;
  std::int32_t top_k;
  bool speculative;
};

// The two input sets of a case. Tokens outside the few named ones carry no
// mass, so the expected answers do not depend on rounding.
Inputs Make(const Case& test, int set) {
  Inputs in;
  in.logits.assign(test.vocab, -40.0F);
  switch (test.kind) {
    case Kind::kPeak:
      // Nearly all mass on token 1 (set 0) or 2 (set 1). The draft proposes
      // token 1 with probability 0.5: accepted in set 0, rejected in set 1,
      // where the residual is token 2.
      in.logits[1 + set] = 0.0F;
      in.draft_ids = {1, 3, 4};
      in.draft_probabilities = {0.5F, 0.25F, 0.25F};
      in.draft_token = 1;
      in.draft_token_probability = 0.5F;
      in.acceptance_uniform = 0.5;
      in.residual_uniform = 0.5;
      in.want = !test.speculative ? Answer{.token = 1U + set, .accepted = 0}
                : set == 0        ? Answer{.token = 1, .accepted = 1}
                                  : Answer{.token = 2, .accepted = 0};
      break;
    case Kind::kPenalty:
      // Tokens 1 and 2 tie; the one penalty record decides. Without the
      // record, or with the other set's, the answer is the other token.
      in.logits[1] = 5.0F;
      in.logits[2] = 5.0F;
      in.temperature = 0.05F;
      in.repeat_penalty = 2.0F;
      in.penalties = {
          {.token = static_cast<superroc::sampling::TokenId>(1 + set),
           .generated_count = 1,
           .repeated = 1}};
      in.draft_ids = {2, 3, 4};
      in.draft_probabilities = {0.5F, 0.25F, 0.25F};
      in.draft_token = 2;
      in.draft_token_probability = 0.5F;
      in.acceptance_uniform = 0.5;
      in.residual_uniform = 0.5;
      in.want = !test.speculative ? Answer{.token = 2U - set, .accepted = 0}
                : set == 0        ? Answer{.token = 2, .accepted = 1}
                                  : Answer{.token = 1, .accepted = 0};
      break;
    case Kind::kDraftTable:
      // Target: token 1 has 0.2, token 2 has 0.3, token 3 has 0.5. The draft
      // gives 0.9 to its own token (3 in set 0, 2 in set 1), which is
      // rejected; the residual then has no mass on that token. A draft table
      // that is empty, late or the other set's moves the answer.
      in.logits[1] = std::log(0.2F);
      in.logits[2] = std::log(0.3F);
      in.logits[3] = std::log(0.5F);
      in.draft_token = set == 0 ? 3 : 2;
      in.draft_ids = {in.draft_token, 4, 5};
      in.draft_probabilities = {0.9F, 0.05F, 0.05F};
      in.draft_token_probability = 0.9F;
      in.acceptance_uniform = 0.9;
      // The unordered route walks tokens by id, the sorted one by weight.
      in.residual_uniform = test.top_k > 0 ? 0.1 : 0.9;
      in.want = set == 0 ? Answer{.token = 2, .accepted = 0}
                         : Answer{.token = 3, .accepted = 0};
      break;
    case Kind::kMaxSlot: {
      // Two tokens share the mass, the block maximum is not zero, and the
      // two tokens belong to threads of different waves of the one-block
      // kernel (token 1, and token 2 of 8 or token 20 of 64). A thread that
      // reads the block maximum late must still read the maximum: with
      // another value the second token loses its weight and the draft, which
      // proposes it with 0.5, is rejected instead of accepted.
      const std::uint32_t second = test.vocab <= 8 ? 2 : 20;
      in.logits[1] = -5.0F;
      in.logits[second] = -5.0F;
      in.draft_token = second;
      in.draft_ids = {second, 3, 4};
      if (set == 0) {
        in.draft_probabilities = {0.5F, 0.25F, 0.25F};
        in.draft_token_probability = 0.5F;
        in.acceptance_uniform = 0.5;
        in.want = Answer{.token = second, .accepted = 1};
      } else {
        in.draft_probabilities = {0.9F, 0.05F, 0.05F};
        in.draft_token_probability = 0.9F;
        in.acceptance_uniform = 0.9;
        in.want = Answer{.token = 1, .accepted = 0};
      }
      in.residual_uniform = 0.5;
      break;
    }
    case Kind::kMaxSlotFive:
      // The five-token row on which the fault was first seen: one token per
      // wave of the one-block kernel, the maximum (2.0) on token 1. Target
      // probabilities 0.115, 0.569, 0.028, 0.231, 0.057. The draft proposes
      // token 4 with 0.25 and is rejected; the residual is 0.542 on token 0,
      // 0.324 on token 1 and 0.134 on token 2. With a wrong maximum in some
      // waves token 0 keeps less than 0.1 of it.
      in.logits = {0.4F, 2.0F, -1.0F, 1.1F, -0.3F};
      in.draft_ids = {1, 3, 4};
      in.draft_probabilities = {0.5F, 0.25F, 0.25F};
      in.draft_token = 4;
      in.draft_token_probability = 0.25F;
      in.acceptance_uniform = 0.6;
      in.residual_uniform = set == 0 ? 0.3 : 0.7;
      in.want = set == 0 ? Answer{.token = 0, .accepted = 0}
                         : Answer{.token = 1, .accepted = 0};
      break;
  }
  return in;
}

void Launch(const Case& test, const Inputs& in, const float* logits,
            std::uint32_t* token, std::uint32_t* accepted,
            superroc::hip::GpuSamplingWorkspace* workspace,
            hipStream_t stream) {
  const superroc::hip::GpuSamplingParameters parameters{
      .temperature = in.temperature,
      .top_k = test.top_k,
      .repeat_penalty = in.repeat_penalty,
      .uniform = 0.5,
  };
  const auto* penalties = in.penalties.empty() ? nullptr : in.penalties.data();
  if (test.speculative) {
    superroc::hip::LaunchGPUSpeculativeSampling(
        logits, token, accepted, test.vocab, parameters, in.draft_token,
        in.draft_token_probability, in.draft_ids.data(),
        in.draft_probabilities.data(), in.draft_ids.size(),
        in.acceptance_uniform, in.residual_uniform, penalties,
        in.penalties.size(), workspace, stream);
  } else {
    superroc::hip::LaunchGPUSampling(logits, token, test.vocab, parameters,
                                     penalties, in.penalties.size(), workspace,
                                     stream);
  }
}

// Returns the number of wrong results.
long Run(const Case& test, bool serve, int launches) {
  const std::array<Inputs, 2> inputs{Make(test, 0), Make(test, 1)};
  const std::size_t bytes = test.vocab * sizeof(float);
  hipStream_t stream = nullptr;
  std::array<float*, 2> shared_logits{};
  std::uint32_t* shared_token = nullptr;
  std::uint32_t* shared_accepted = nullptr;
  superroc::hip::GpuSamplingWorkspace shared_workspace;
  if (serve) {
    CheckHip(hipStreamCreate(&stream), "create stream");
    for (int set = 0; set < 2; ++set) {
      CheckHip(hipMalloc(&shared_logits[set], bytes), "allocate logits");
      CheckHip(hipMemcpy(shared_logits[set], inputs[set].logits.data(), bytes,
                         hipMemcpyHostToDevice),
               "upload logits");
    }
    CheckHip(hipMalloc(&shared_token, sizeof(std::uint32_t)), "allocate token");
    CheckHip(hipMalloc(&shared_accepted, sizeof(std::uint32_t)),
             "allocate acceptance");
    superroc::hip::AllocateGpuSamplingWorkspace(&shared_workspace, test.vocab,
                                                4);
  }
  long wrong = 0;
  long other_set = 0;
  for (int launch = 0; launch < launches; ++launch) {
    const int set = launch & 1;
    const Inputs& in = inputs[set];
    float* device_logits = serve ? shared_logits[set] : nullptr;
    std::uint32_t* device_token = shared_token;
    std::uint32_t* device_accepted = shared_accepted;
    superroc::hip::GpuSamplingWorkspace fresh_workspace;
    auto* workspace = &shared_workspace;
    if (!serve) {
      CheckHip(hipMalloc(&device_logits, bytes), "allocate logits");
      CheckHip(hipMalloc(&device_token, sizeof(std::uint32_t)),
               "allocate token");
      CheckHip(hipMalloc(&device_accepted, sizeof(std::uint32_t)),
               "allocate acceptance");
      CheckHip(hipMemcpy(device_logits, in.logits.data(), bytes,
                         hipMemcpyHostToDevice),
               "upload logits");
      superroc::hip::AllocateGpuSamplingWorkspace(&fresh_workspace, test.vocab,
                                                  4);
      workspace = &fresh_workspace;
    }
    Launch(test, in, device_logits, device_token, device_accepted, workspace,
           stream);
    Answer got{};
    if (serve) {
      CheckHip(hipMemcpyAsync(&got.token, device_token, sizeof(got.token),
                              hipMemcpyDeviceToHost, stream),
               "read token");
      if (test.speculative)
        CheckHip(
            hipMemcpyAsync(&got.accepted, device_accepted, sizeof(got.accepted),
                           hipMemcpyDeviceToHost, stream),
            "read acceptance");
      CheckHip(hipStreamSynchronize(stream), "wait for the stream");
    } else {
      CheckHip(hipMemcpy(&got.token, device_token, sizeof(got.token),
                         hipMemcpyDeviceToHost),
               "read token");
      if (test.speculative)
        CheckHip(hipMemcpy(&got.accepted, device_accepted, sizeof(got.accepted),
                           hipMemcpyDeviceToHost),
                 "read acceptance");
      superroc::hip::FreeGpuSamplingWorkspace(&fresh_workspace);
      CheckHip(hipFree(device_accepted), "free acceptance");
      CheckHip(hipFree(device_token), "free token");
      CheckHip(hipFree(device_logits), "free logits");
    }
    const Answer want = in.want;
    if (got.token == want.token && got.accepted == want.accepted)
      continue;
    const Answer other = inputs[1 - set].want;
    other_set += got.token == other.token && got.accepted == other.accepted;
    if (wrong++ < 5) {
      std::cout << "  launch " << launch << " set " << set << ": token "
                << got.token << " accepted " << got.accepted << ", expected "
                << want.token << " / " << want.accepted << "\n";
    }
  }
  if (serve) {
    superroc::hip::FreeGpuSamplingWorkspace(&shared_workspace);
    CheckHip(hipFree(shared_accepted), "free acceptance");
    CheckHip(hipFree(shared_token), "free token");
    for (auto* pointer : shared_logits)
      CheckHip(hipFree(pointer), "free logits");
    CheckHip(hipStreamDestroy(stream), "destroy stream");
  }
  std::cout << "style=" << (serve ? "serve" : "fresh") << " case=" << test.name
            << " launches=" << launches << " wrong=" << wrong
            << " other_set_answer=" << other_set << "\n";
  return wrong;
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cout << "sampling repeat test: no HIP device found; skipping\n";
    return 77;
  }
  const int launches = argc > 1 ? std::atoi(argv[1]) : 400;
  const std::string_view style = argc > 2 ? argv[2] : "all";
  const std::string_view only = argc > 3 ? argv[3] : "";
  if (launches <= 0 || (style != "all" && style != "serve" && style != "fresh"))
    throw std::invalid_argument(
        "usage: test [launches] [serve|fresh|all] [case name part]");
  // Small rows take the one-block kernels, a production-size row the
  // segmented ones; top-k takes the sorted route.
  const std::array<Case, 16> cases{{
      {"plain-peak", Kind::kPeak, 64, 0, false},
      {"plain-penalty", Kind::kPenalty, 64, 0, false},
      {"plain-penalty-sorted", Kind::kPenalty, 64, 4, false},
      {"draft-peak", Kind::kPeak, 64, 0, true},
      {"draft-penalty", Kind::kPenalty, 64, 0, true},
      {"draft-penalty-sorted", Kind::kPenalty, 64, 4, true},
      {"draft-table", Kind::kDraftTable, 64, 0, true},
      {"draft-table-sorted", Kind::kDraftTable, 64, 8, true},
      {"draft-table-tiny", Kind::kDraftTable, 8, 0, true},
      {"draft-table-tiny-sorted", Kind::kDraftTable, 8, 6, true},
      {"draft-max-slot", Kind::kMaxSlot, 64, 0, true},
      {"draft-max-slot-tiny", Kind::kMaxSlot, 8, 0, true},
      {"draft-max-slot-five", Kind::kMaxSlotFive, 5, 0, true},
      {"draft-peak-wide", Kind::kPeak, 32768, 0, true},
      {"draft-table-wide", Kind::kDraftTable, 32768, 0, true},
      {"draft-table-wide-sorted", Kind::kDraftTable, 32768, 8, true},
  }};
  long wrong = 0;
  for (const bool serve : {true, false}) {
    if (style != "all" && (style == "serve") != serve)
      continue;
    for (const auto& test : cases)
      if (std::string_view(test.name).find(only) != std::string_view::npos)
        wrong += Run(test, serve, launches);
  }
  if (wrong != 0) {
    std::cerr << "Assertion failed: " << wrong
              << " sampling results differ from the expected answer\n";
    return 1;
  }
  std::cout << "All sampling repeat checks passed.\n";
  return 0;
}
