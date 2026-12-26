// ling3-multiverify-test -- the end-to-end gate: the multi-row verify
// against the same rows fed one at a time, BYTE FOR BYTE, on the real weights.
//
// For each prompt and each m in 2, 3, 4:
//
//   state A: Step() the prompt's prefix, then m sequential rocm::Step() calls,
//            one per row, each producing its own [vocab] logits.
//   state B: the same prefix, then ONE rocm::StepMultiDispatch() of the m
//            rows, whose logits are [m][vocab] token-major.
//
// and the two m x vocab blocks are compared with memcmp. Row r of the m-row
// verify must equal the r-th sequential Step bit for bit; anything else means
// the verify could pick a different argmax than the model would, which would
// make speculative decoding silently inexact.
//
// StepMultiDispatch takes the multi-row path only when LING3_MTP_MULTI=1 (and
// the kernels were compiled in), and StepMultiMultiRow stays on it only when
// its per-tensor gate accepts the weights. This tool refuses to run unless the
// gate says yes (MultiRowWeightsSupported), because the fallback is StepMulti --
// m sequential Steps -- and comparing that against Steps would prove nothing.
//
// Run it on an otherwise idle GPU: it loads the full resident plan (~64 GiB).
//
// usage: ling3-multiverify-test <model.gguf> <prompts.txt> [max_ctx] [tokens]
//        prompts.txt: one prompt per line (first 3 non-empty, non-# lines used)
//        tokens: prompt tokens actually fed per prompt (default 48, >= m + 2)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/ling3/rocm_backend.hpp"
#include "src/models/ling3/tokenizer.hpp"

#include <hip/hip_runtime.h>
#include "src/models/ling3/weights.hpp"

namespace {

[[noreturn]] void Die(const std::string& why) {
  std::fprintf(stderr, "ling3_multiverify_test: %s\n", why.c_str());
  std::exit(1);
}

std::vector<std::string> ReadPrompts(const std::string& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open " + path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(in, line) && out.size() < 3) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    out.push_back(line);
  }
  if (out.empty()) Die("no prompt lines in " + path);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <model.gguf> <prompts.txt> [max_ctx] [tokens]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  const std::string prompts_path = argv[2];
  const std::uint32_t max_ctx =
      argv[3] != nullptr ? static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10))
                         : 512U;
  const int want_tokens =
      argv[4] != nullptr ? static_cast<int>(std::strtol(argv[4], nullptr, 10)) : 48;

  const char* multi = std::getenv("LING3_MTP_MULTI");
  const bool multi_env = multi != nullptr && multi[0] != '\0' && std::string(multi) != "0";
  const char* vmr = std::getenv("SUPERROC_LING3_VERIFY_MULTIROW");
  const bool vmr_env = vmr != nullptr && vmr[0] != '\0' && std::string(vmr) != "0";
  if (!multi_env || !vmr_env) {
    Die("needs LING3_MTP_MULTI=1 and SUPERROC_LING3_VERIFY_MULTIROW=1 in the "
        "environment (LING3_MTP_MULTI routes StepMultiDispatch, "
        "SUPERROC_LING3_VERIFY_MULTIROW opens the per-tensor gate)");
  }

  std::string err;
  auto reader = superroc::core::GgufReader::OpenFile(std::filesystem::path(model_path), &err);
  if (reader == nullptr) Die("cannot open the GGUF: " + err);
  auto weights = superroc::models::ling3::ModelWeights::Bind(*reader, &err);
  if (!weights.has_value()) Die("ModelWeights::Bind: " + err);
  auto tokenizer = superroc::models::ling3::LingTokenizer::FromGguf(*reader, &err);
  if (!tokenizer.has_value()) Die("tokenizer: " + err);

  superroc::models::ling3::rocm::ExpertPlacement placement{};
  placement.stream = false;
  std::size_t resident = 0;
  if (!superroc::models::ling3::rocm::Init(*weights, *reader, placement, &resident, &err)) {
    Die("rocm::Init: " + err);
  }
  std::printf("# resident=%.2f GiB max_ctx=%u prompt_tokens=%d\n",
              static_cast<double>(resident) / 1073741824.0,
              static_cast<unsigned>(max_ctx), want_tokens);

  if (!superroc::models::ling3::rocm::MultiRowWeightsSupported()) {
    std::printf("MULTIVERIFY gate=fallback (a weight type has no m-row kernel; "
                "the comparison would be StepMulti against Steps)\n");
    return 1;
  }
  std::printf("MULTIVERIFY gate=multirow\n");

  const std::size_t V = weights->config.vocab_size;
  const std::vector<std::string> prompts = ReadPrompts(prompts_path);
  int failures = 0;

  for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
    std::vector<std::int32_t> ids = tokenizer->Encode(prompts[pi]);
    if (static_cast<int>(ids.size()) > want_tokens) ids.resize(static_cast<std::size_t>(want_tokens));
    std::printf("== prompt %zu: %zu tokens\n", pi + 1, ids.size());

    for (int m = 2; m <= 4; ++m) {
      if (static_cast<int>(ids.size()) < m + 2) {
        std::printf("  m=%d SKIP (prompt too short)\n", m);
        continue;
      }
      superroc::models::ling3::rocm::State* a =
          superroc::models::ling3::rocm::NewState(max_ctx);
      superroc::models::ling3::rocm::State* b =
          superroc::models::ling3::rocm::NewState(max_ctx);
      if (a == nullptr || b == nullptr) Die("NewState failed");
      const std::size_t prefix = ids.size() - static_cast<std::size_t>(m);
      std::vector<float> one(V);
      bool ok = true;
      for (std::size_t t = 0; t < prefix && ok; ++t) {
        ok = superroc::models::ling3::rocm::Step(ids[t], a, one, &err);
        if (!ok) std::fprintf(stderr, "prefix Step(A): %s\n", err.c_str());
        if (ok) {
          ok = superroc::models::ling3::rocm::Step(ids[t], b, one, &err);
          if (!ok) std::fprintf(stderr, "prefix Step(B): %s\n", err.c_str());
        }
      }

      // MULTIVERIFY_KEEP=1: the verify also fills the per-row rollback images
      // (the serving path), and each image must equal the sequential state
      // after that row: whole conv / ssm arrays and the post-norm hidden.
      const bool with_keep = std::getenv("MULTIVERIFY_KEEP") != nullptr &&
                             std::getenv("MULTIVERIFY_KEEP")[0] == '1';
      const std::size_t cb = a->kda_conv_elems * sizeof(float);
      const std::size_t sb = a->kda_ssm_elems * sizeof(float);
      const std::size_t hb = static_cast<std::size_t>(weights->config.hidden_size) * sizeof(float);
      std::vector<std::vector<unsigned char>> ref_img;
      std::vector<float> logits_a(static_cast<std::size_t>(m) * V, 0.0f);
      for (int t = 0; t < m && ok; ++t) {
        std::span<float> row(logits_a.data() + static_cast<std::size_t>(t) * V, V);
        ok = superroc::models::ling3::rocm::Step(ids[prefix + static_cast<std::size_t>(t)],
                                                 a, row, &err);
        if (!ok) std::fprintf(stderr, "sequential Step row %d: %s\n", t, err.c_str());
        if (ok && with_keep && t + 1 < m) {
          std::vector<unsigned char> img(cb + sb + hb);
          ok = hipDeviceSynchronize() == hipSuccess &&
               hipMemcpy(img.data(), a->kda_conv_device, cb, hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(img.data() + cb, a->kda_ssm_device, sb, hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(img.data() + cb + sb, a->t, hb, hipMemcpyDeviceToHost) == hipSuccess;
          ref_img.push_back(std::move(img));
        }
      }
      superroc::models::ling3::rocm::MultiRowKeep keep;
      void* kbuf = nullptr;
      if (ok && with_keep) {
        const std::size_t rows = static_cast<std::size_t>(m - 1);
        ok = hipMalloc(&kbuf, rows * (cb + sb + hb)) == hipSuccess &&
             hipMemset(kbuf, 0, rows * (cb + sb + hb)) == hipSuccess;
        keep.kda_conv = kbuf;
        keep.kda_ssm = static_cast<char*>(kbuf) + rows * cb;
        keep.hidden = reinterpret_cast<float*>(static_cast<char*>(kbuf) + rows * (cb + sb));
        keep.conv_bytes = cb;
        keep.ssm_bytes = sb;
        keep.rows = m - 1;
      }
      std::vector<float> logits_b(static_cast<std::size_t>(m) * V, 0.0f);
      if (ok) {
        ok = superroc::models::ling3::rocm::StepMultiDispatch(
            ids.data() + prefix, m, b, std::span<float>(logits_b.data(), logits_b.size()),
            &err, with_keep ? &keep : nullptr);
        if (!ok) std::fprintf(stderr, "StepMultiDispatch m=%d: %s\n", m, err.c_str());
      }
      if (ok && with_keep) {
        int bad_img = 0;
        for (int t = 0; t + 1 < m; ++t) {
          std::vector<unsigned char> got(cb + sb + hb);
          const std::size_t r = static_cast<std::size_t>(t);
          ok = hipDeviceSynchronize() == hipSuccess &&
               hipMemcpy(got.data(), static_cast<char*>(keep.kda_conv) + r * cb, cb,
                         hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(got.data() + cb, static_cast<char*>(keep.kda_ssm) + r * sb, sb,
                         hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(got.data() + cb + sb, keep.hidden + r * (hb / sizeof(float)), hb,
                         hipMemcpyDeviceToHost) == hipSuccess;
          if (!ok) break;
          const std::vector<unsigned char>& want = ref_img[r];
          const bool c_ok = std::memcmp(got.data(), want.data(), cb) == 0;
          const bool s_ok = std::memcmp(got.data() + cb, want.data() + cb, sb) == 0;
          const bool h_ok = std::memcmp(got.data() + cb + sb, want.data() + cb + sb, hb) == 0;
          if (!(c_ok && s_ok && h_ok)) ++bad_img;
          std::printf("  m=%d keep image row %d: conv %s ssm %s hidden %s\n", m, t,
                      c_ok ? "EQUAL" : "DIFF", s_ok ? "EQUAL" : "DIFF", h_ok ? "EQUAL" : "DIFF");
        }
        if (bad_img != 0) ++failures;
      }
      if (kbuf != nullptr) (void)hipFree(kbuf);

      superroc::models::ling3::rocm::DestroyState(a);
      superroc::models::ling3::rocm::DestroyState(b);
      if (!ok) {
        std::printf("  m=%d FAIL (a call failed)\n", m);
        ++failures;
        continue;
      }
      std::size_t diff = 0;
      int bad_rows = 0;
      double max_abs = 0.0;
      for (int t = 0; t < m; ++t) {
        const float* pa = logits_a.data() + static_cast<std::size_t>(t) * V;
        const float* pb = logits_b.data() + static_cast<std::size_t>(t) * V;
        int row_diff = 0;
        for (std::size_t r = 0; r < V; ++r) {
          if (std::memcmp(&pa[r], &pb[r], sizeof(float)) != 0) {
            ++row_diff;
            const double d = static_cast<double>(pa[r]) - static_cast<double>(pb[r]);
            const double ad = d < 0.0 ? -d : d;
            if (ad > max_abs) max_abs = ad;
          }
        }
        diff += static_cast<std::size_t>(row_diff);
        bad_rows += (row_diff != 0);
      }
      std::printf("  m=%d logits memcmp: differing=%zu/%zu bytes  rows=%d/%d  max|diff|=%.3g  %s\n",
                  m, diff * sizeof(float), static_cast<std::size_t>(m) * V * sizeof(float),
                  bad_rows, m, max_abs, diff == 0 ? "EXACT" : "DIFF");
      if (diff != 0) ++failures;
    }
  }

  if (failures != 0) {
    std::printf("FAIL: %d comparison(s) differ\n", failures);
    return 1;
  }
  std::printf("PASS: every row of every m-row verify is byte-identical to the "
              "sequential Step on that row\n");
  return 0;
}
