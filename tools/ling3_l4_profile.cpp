// ling3_l4_profile.cpp -- a kernel-profile driver for the Ling-3 prompt and
// decode passes.
//
// `superroc bench` cannot load Ling 3 (it routes bailingmoe3 to the Qwen
// loader, which refuses it; see tools/ling3_l2_decode.cpp), so this driver
// reproduces the two bench invocations on the server's
// own load path and kernels (models/ling3::Model, ROCm backend, routed experts
// resident, batched prefill), in ONE process so rocprofv3 traces one load:
//
//   phase "prefill"  (-p 2048 -n 0): from a fresh session, batch-prefills the
//                    first <ptok> tokens of the text file in ForwardBatch
//                    chunks of PrefillBatchChunk() tokens -- the server's rule
//                    (ling3_text_runner.cpp: cap = PrefillBatchChunk(), one
//                    EvaluateBatch per chunk). No decode.
//   phase "decode"   (-p 0 -n 64): from a fresh session, one untimed seed Step
//                    (BOS, or 0 when the file has no BOS), then exactly <ntok>
//                    greedy Step tokens -- the server's decode path.
//
// A 2 s sleep before and after the seed step leaves unambiguous gaps in the
// kernel trace, and every phase prints its CLOCK_MONOTONIC bounds in ns (the
// clock rocprofv3's Start_Timestamp uses), so the analysis script can select
// exactly the dispatches of each phase and exclude the load's kernels.
//
//   superroc_ling3_l4_profile <model.gguf> <text-file> [ptok=2048] [ntok=64]
//   [max-ctx=4096]
//                             [--sweep PTOK:PASS[,PTOK:PASS...]]
//
// --sweep replaces both phases: every PTOK:PASS entry is one prompt of PTOK
// tokens read in passes of PASS tokens, all on the one loaded model, in the
// given order (the first entry also warms the kernels up). Each line gives
// the time, the next token and the largest logit difference to the first
// entry of the same prompt length. PASS may not exceed the pass limit
// (LING3_PREFILL_CHUNK with SUPERROC_LING3_CHUNK_MAX): the scratch buffers
// are sized for that limit.
//
// Exit: 0 ok, 2 load failed (the bind / backend error is printed verbatim),
// 3 prompt pass failed, 4 decode failed. Every failure line is prefixed so a
// log grep finds it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/ling3/engine.hpp"

namespace l3 = ::superroc::models::ling3;

namespace {

std::uint64_t MonoNs() {
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

std::string ReadFile(const char* path, bool* ok) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *ok = false;
    return {};
  }
  std::string data((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  *ok = in.good() || in.eof();
  return data;
}

// GTT bytes in use, system-wide (amdgpu mem_info_gtt_used): the prompt
// pass's chunk scratch (SUPERROC_LING3_CHUNK_MAX) shows as the difference
// between the reading after the load and the one after the pass.
std::uint64_t GttUsed(bool* ok) {
  std::ifstream in("/sys/class/drm/card0/device/mem_info_gtt_used");
  std::uint64_t v = 0;
  *ok = static_cast<bool>(in >> v);
  return v;
}

/// The --sweep list; false when an entry does not parse.
bool ParseSweep(const char* list, std::vector<std::pair<int, int>>* out) {
  for (const char* p = list; *p != '\0';) {
    char* end = nullptr;
    const long ptok = std::strtol(p, &end, 10);
    if (end == p || *end != ':' || ptok < 1)
      return false;
    p = end + 1;
    const long pass = std::strtol(p, &end, 10);
    if (end == p || pass < 1)
      return false;
    out->emplace_back(static_cast<int>(ptok), static_cast<int>(pass));
    p = end;
    if (*p == ',')
      ++p;
    else if (*p != '\0')
      return false;
  }
  return !out->empty();
}

/// One line per entry of the sweep; the process exit code.
int RunSweep(l3::Model& model, const std::vector<std::int32_t>& ids,
             std::uint32_t max_ctx,
             const std::vector<std::pair<int, int>>& sweep) {
  std::string err;
  auto session = model.CreateSession(
      superroc::core::SessionMode::kAutoregressive, max_ctx, &err);
  if (!session) {
    std::printf("STATE_FAIL: %s\n", err.c_str());
    return 2;
  }
  std::vector<std::pair<int, std::vector<float>>> first;
  for (std::size_t a = 0; a < sweep.size(); ++a) {
    const auto [ptok, pass] = sweep[a];
    if (static_cast<std::size_t>(ptok) > ids.size() ||
        static_cast<std::uint32_t>(ptok) >= max_ctx ||
        static_cast<std::uint32_t>(pass) > l3::PrefillBatchChunk()) {
      std::printf(
          "SWEEP %zu: %d:%d refused (text %zu tokens, context %u, pass limit "
          "%u)\n",
          a, ptok, pass, ids.size(), max_ctx, l3::PrefillBatchChunk());
      return 3;
    }
    session->Reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const std::uint64_t b = MonoNs();
    for (int off = 0; off < ptok;) {
      const int take = std::min(pass, ptok - off);
      if (!session->EvaluateBatch(
              std::span<const std::int32_t>(ids.data() + off,
                                            static_cast<std::size_t>(take)),
              &err, off + take >= ptok)) {
        std::printf("PREFILL_FAIL at %d: %s\n", off, err.c_str());
        return 3;
      }
      off += take;
    }
    const std::uint64_t e = MonoNs();
    const std::span<const float> logits = session->Logits();
    const std::vector<float>* base = nullptr;
    for (const auto& f : first) {
      if (f.first == ptok)
        base = &f.second;
    }
    double max_diff = 0.0;
    if (base != nullptr) {
      for (std::size_t i = 0; i < logits.size(); ++i) {
        max_diff = std::max(
            max_diff, std::fabs(static_cast<double>(logits[i]) - (*base)[i]));
      }
    } else {
      first.emplace_back(ptok,
                         std::vector<float>(logits.begin(), logits.end()));
    }
    const double s = static_cast<double>(e - b) * 1e-9;
    std::printf(
        "SWEEP %zu: ptok=%d pass=%d s=%.4f tok/s=%.1f next=%d maxdiff=%.4g "
        "begin_ns=%llu end_ns=%llu\n",
        a, ptok, pass, s, ptok / s, session->Argmax(), max_diff,
        static_cast<unsigned long long>(b), static_cast<unsigned long long>(e));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setbuf(stdout, nullptr);
  std::vector<std::pair<int, int>> sweep;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string_view(argv[i]) != "--sweep")
      continue;
    if (!ParseSweep(argv[i + 1], &sweep)) {
      std::printf("--sweep: %s is not PTOK:PASS[,PTOK:PASS...]\n", argv[i + 1]);
      return 64;
    }
    argc = i;  // the positional arguments end here
  }
  if (argc < 3) {
    std::printf(
        "usage: %s <model.gguf> <text-file> [ptok=2048] [ntok=64] "
        "[max-ctx=4096] "
        "[--sweep PTOK:PASS,...]\n",
        argv[0]);
    return 64;
  }
  const char* model_path = argv[1];
  const char* text_path = argv[2];
  const int ptok = argc > 3 ? std::atoi(argv[3]) : 2048;
  const int ntok = argc > 4 ? std::atoi(argv[4]) : 64;
  const std::uint32_t max_ctx =
      argc > 5 ? (std::uint32_t)std::atoi(argv[5]) : 4096u;

  bool file_ok = false;
  const std::string text = ReadFile(text_path, &file_ok);
  if (!file_ok) {
    std::printf("TEXT_FAIL: cannot read %s\n", text_path);
    return 3;
  }

  l3::ModelOptions opt;
  opt.max_context = max_ctx;
  opt.backend = l3::BackendKind::kRocm;
  opt.prefill_batch = 1;
  opt.stream_experts = false;

  const auto t_load0 = std::chrono::steady_clock::now();
  std::string err;
  std::printf("loading %s ...\n", model_path);
  auto model = l3::Model::Load(model_path, opt, &err);
  if (!model) {
    std::printf("LOAD_FAIL: %s\n", err.c_str());
    return 2;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0)
          .count();
  const l3::Config& c = model->config();
  std::printf(
      "LOAD_OK: %.1f s, resident %.2f GiB, layers %u (+%u MTP), hidden %u, "
      "experts %u top-%u, "
      "kv_lora %u, context_length %u (max_ctx %u), vocab %u, tokenizer "
      "nfc=%d\n",
      load_s, (double)model->ResidentBytes() / (1u << 30), c.num_layers,
      c.nextn_layers, c.hidden_size, c.num_experts, c.num_experts_used,
      c.mla_kv_lora_rank, c.context_length, max_ctx, c.vocab_size,
      model->tokenizer().nfc() ? 1 : 0);
  bool gtt_ok0 = false;
  const std::uint64_t gtt_load = GttUsed(&gtt_ok0);

  // Tokenize once; the prompt pass takes the first ptok ids.
  std::vector<std::int32_t> ids = model->tokenizer().Encode(text);
  if (!sweep.empty())
    return RunSweep(*model, ids, max_ctx, sweep);
  if (ids.size() > static_cast<std::size_t>(ptok))
    ids.resize(static_cast<std::size_t>(ptok));
  std::printf("PROMPT: %zu tokens from %s (%zu bytes); first ids:", ids.size(),
              text_path, text.size());
  for (std::size_t i = 0; i < ids.size() && i < 16; ++i)
    std::printf(" %d", ids[i]);
  std::printf("\n");

  // ---- phase 1: prompt pass (-p 2048 -n 0) ---------------------------------
  {
    std::string serr;
    auto session = model->CreateSession(
        superroc::core::SessionMode::kAutoregressive, max_ctx, &serr);
    if (!session) {
      std::printf("STATE_FAIL: %s\n", serr.c_str());
      return 2;
    }
    session->Reset();
    const std::uint32_t chunk = l3::PrefillBatchChunk();
    std::printf(
        "PREFILL_CHUNK: %u (PrefillBatchEnabled=%d, PrefillChunkMax=%u)\n",
        chunk, l3::PrefillBatchEnabled() ? 1 : 0, l3::PrefillChunkMax());
    const std::uint64_t b0 = MonoNs();
    const auto w0 = std::chrono::steady_clock::now();
    for (std::size_t off = 0; off < ids.size();) {
      const std::size_t take = std::min<std::size_t>(chunk, ids.size() - off);
      const auto c0 = std::chrono::steady_clock::now();
      // The server's rule (ling3_text_runner.cpp): only the chunk that ends
      // the prompt is marked as the last one.
      if (!session->EvaluateBatch(
              std::span<const std::int32_t>(ids.data() + off, take), &serr,
              off + take >= ids.size())) {
        std::printf("PREFILL_FAIL at %zu: %s\n", off, serr.c_str());
        return 3;
      }
      const double cs =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - c0)
              .count();
      std::printf("CHUNK_OK: off=%zu take=%zu %.3f s (%.1f tok/s)\n", off, take,
                  cs, cs > 0 ? (double)take / cs : 0.0);
      off += take;
    }
    const std::uint64_t e0 = MonoNs();
    const double pf_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - w0)
            .count();
    std::printf(
        "PHASE prefill begin_ns=%llu end_ns=%llu tokens=%zu wall_s=%.3f "
        "tok/s=%.2f\n",
        (unsigned long long)b0, (unsigned long long)e0, ids.size(), pf_s,
        pf_s > 0 ? (double)ids.size() / pf_s : 0.0);
    // GTT after the pass: the batch scratch (sized from the chunk cap) is
    // allocated by the first chunk, so the difference to the post-load
    // reading is this pass's device scratch.
    bool gtt_ok1 = false;
    const std::uint64_t gtt_pass = GttUsed(&gtt_ok1);
    if (gtt_ok0 && gtt_ok1) {
      std::printf(
          "GTT_USED: after_load=%llu after_prefill=%llu scratch=%llu (%.1f "
          "MiB)\n",
          (unsigned long long)gtt_load, (unsigned long long)gtt_pass,
          (unsigned long long)(gtt_pass - gtt_load),
          (double)(gtt_pass - gtt_load) / 1048576.0);
    } else {
      std::printf("GTT_USED: unavailable (mem_info_gtt_used not readable)\n");
    }
  }

  std::this_thread::sleep_for(std::chrono::seconds(2));

  // ---- phase 2: decode only (-p 0 -n 64) -----------------------------------
  {
    std::string serr;
    auto session = model->CreateSession(
        superroc::core::SessionMode::kAutoregressive, max_ctx, &serr);
    if (!session) {
      std::printf("STATE_FAIL: %s\n", serr.c_str());
      return 2;
    }
    session->Reset();
    const std::int32_t seed =
        model->tokenizer().Bos() >= 0 ? model->tokenizer().Bos() : 0;
    const std::uint64_t sb = MonoNs();
    if (!session->Evaluate(seed, &serr)) {
      std::printf("SEED_FAIL: %s\n", serr.c_str());
      return 4;
    }
    const std::uint64_t se = MonoNs();
    std::printf("PHASE seed begin_ns=%llu end_ns=%llu token=%d (untimed)\n",
                (unsigned long long)sb, (unsigned long long)se, seed);

    std::this_thread::sleep_for(std::chrono::seconds(2));

    std::string out_text;
    std::vector<std::int32_t> out;
    int steps = 0;
    std::int32_t next =
        session->Argmax();  // token read off the seed Step's logits
    const std::uint64_t b1 = MonoNs();
    const auto w1 = std::chrono::steady_clock::now();
    for (int i = 0; i < ntok; ++i) {
      out.push_back(next);
      out_text += model->TokenText(next);
      if (model->IsStopToken(next)) {
        std::printf("STOP: eos token %d after %d tokens\n", next, i + 1);
        break;
      }
      if (!session->Evaluate(next, &serr)) {
        std::printf("STEP_FAIL at %d: %s\n", i, serr.c_str());
        return 4;
      }
      ++steps;
      next = session->Argmax();
    }
    const std::uint64_t e1 = MonoNs();
    const double dd_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - w1)
            .count();
    // The timed window holds exactly `steps` Step calls (the decode driver's TG
    // accounting: the seed Step is outside it).
    std::printf("DECODE_IDS (%zu):", out.size());
    for (std::int32_t t : out)
      std::printf(" %d", t);
    std::printf("\n");
    std::printf(
        "PHASE decode begin_ns=%llu end_ns=%llu steps=%d wall_s=%.3f "
        "ms/step=%.2f tok/s=%.2f\n",
        (unsigned long long)b1, (unsigned long long)e1, steps, dd_s,
        steps > 0 ? 1000.0 * dd_s / steps : 0.0, dd_s > 0 ? steps / dd_s : 0.0);
    std::printf("----- TEXT BEGIN -----\n%s\n----- TEXT END -----\n",
                out_text.c_str());
  }
  return 0;
}
