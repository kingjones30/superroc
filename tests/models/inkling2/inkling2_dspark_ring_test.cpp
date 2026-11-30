// Checks that the rolling drafter cache (SUPERROC_DSPARK_RING=1) gives
// byte-identical draft ids and logits to today's path for a session shorter
// than kMaxPos. Usage: inkling2_dspark_ring_test <drafter.gguf> <target.gguf>
// <out.bin>. Exit 0 pass, 1 fail, 77 when a path is missing or there is no HIP
// device. The ticket runs this twice (ring unset vs =1) and memcmps the two out
// files.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dspark_ring_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kTaps = 4U * 2304U;
constexpr std::uint32_t kNew = 7;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_ring_test: " << msg << "\n";
  std::exit(1);
}

std::string ArgOrEnv(int argc, char** argv, int index, const char* env_key) {
  if (argc > index && argv[index] != nullptr && argv[index][0] != '\0') {
    return argv[index];
  }
  if (const char* env = std::getenv(env_key);
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

std::uint64_t Fnw1a(const void* data, std::size_t n, std::uint64_t h) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  const std::string out_path = ArgOrEnv(argc, argv, 3, "DSPARK_RING_OUT");
  if (draft_path.empty() || target_path.empty() || out_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_ring_test: need drafter, target, out\n";
    return 77;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dspark_ring_test: a path is missing\n";
    return 77;
  }
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_dspark_ring_test: no HIP device; skipping\n";
    return 77;
  }

  std::string error;
  const auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_reader == nullptr) {
    Fail("open drafter: " + error);
  }
  error.clear();
  const auto target_reader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (target_reader == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft =
      superroc::models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!draft.has_value()) {
    Fail("load drafter: " + error);
  }
  error.clear();
  auto head = superroc::models::InkDsparkTargetHead::Bind(
      *target_reader, draft->config, &error);
  if (!head.has_value()) {
    Fail("bind target head: " + error);
  }
  if (draft->config.hidden != 2304) {
    Fail("drafter hidden is not 2304");
  }

  std::mt19937 rng(20261127);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> taps(kTaps);
  for (float& v : taps) {
    v = dist(rng);
  }

  superroc::models::InkDsparkGpuSession gpu(*draft, *head);
  const std::uint32_t vocab = draft->config.vocab_unpadded;
  std::vector<std::uint32_t> ids(kNew, 0);
  std::vector<float> logits(static_cast<std::size_t>(kNew) * vocab, 0.0F);
  std::vector<std::uint32_t> all_ids;
  std::vector<float> all_logits;

  auto draft_at = [&](std::uint32_t pos0) {
    error.clear();
    if (!gpu.DraftBlock(pos0, /*id_last=*/7, kNew, ids.data(),
                        /*stats=*/nullptr, logits.data(),
                        /*gpu_seconds=*/nullptr, &error,
                        /*pmax_host_or_null=*/nullptr)) {
      Fail("draft at " + std::to_string(pos0) + ": " + error);
    }
    all_ids.insert(all_ids.end(), ids.begin(), ids.end());
    all_logits.insert(all_logits.end(), logits.begin(), logits.end());
  };
  auto inject_upto = [&](std::uint32_t upto) {
    for (std::uint32_t p = gpu.injected(); p < upto; ++p) {
      error.clear();
      if (!gpu.Inject(p, taps.data(), nullptr, &error)) {
        Fail("inject at " + std::to_string(p) + ": " + error);
      }
    }
  };

  // Leg 1: 200 sequential injects, draft at 200.
  inject_upto(200);
  draft_at(200);
  // Leg 2: 60 more injects, draft at 260.
  inject_upto(260);
  draft_at(260);
  // Leg 3: skip-then-fill (exercises SkipTo zeroing), draft at 260 again.
  gpu.Reset();
  error.clear();
  if (!gpu.SkipTo(150, &error)) {
    Fail("skipto 150: " + error);
  }
  inject_upto(260);
  draft_at(260);

  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    Fail("cannot open " + out_path);
  }
  const std::uint32_t n_drafts = 3;
  out.write(reinterpret_cast<const char*>(&n_drafts), sizeof(n_drafts));
  out.write(reinterpret_cast<const char*>(&kNew), sizeof(kNew));
  out.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));
  out.write(
      reinterpret_cast<const char*>(all_ids.data()),
      static_cast<std::streamsize>(all_ids.size() * sizeof(std::uint32_t)));
  out.write(reinterpret_cast<const char*>(all_logits.data()),
            static_cast<std::streamsize>(all_logits.size() * sizeof(float)));
  out.close();
  if (!out) {
    Fail("write failed " + out_path);
  }
  std::uint64_t h = 1469598103934665603ULL;
  h = Fnw1a(all_ids.data(), all_ids.size() * sizeof(std::uint32_t), h);
  h = Fnw1a(all_logits.data(), all_logits.size() * sizeof(float), h);
  std::cout << "DSPARK-RING-OK drafts=" << n_drafts << " rows=" << kNew
            << " vocab=" << vocab << " ids0=" << all_ids[0] << " fnv=0x"
            << std::hex << h << std::dec << "\n";
  return 0;
}
#endif
