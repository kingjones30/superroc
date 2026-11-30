// ling3_l2_decode.cpp -- a load-and-decode driver for Ling-3 files.
//
// Loads a Ling artifact on the ROCm backend exactly as the server does
// (routed experts resident, batched prefill), then
//   1. times a decode-only run of `tg` Step tokens from a fresh state (the
//      "bench -p 0 -n N" number: no prompt, the first token seeds the state and
//      is not timed), and
//   2. from a fresh state, batch-prefills the prompt (StepBatch: the prompt
//      pass, ling3_gemm_fast) and decodes `ntok` greedy tokens, printing the
//      text and the ids.
//
// The ling3 engine is reachable only through `superroc serve`; the `bench` and
// `prompt` subcommands route bailingmoe3 to the Qwen loader, which refuses it.
// This driver goes straight to models/ling3::Model, so what it measures is the
// same load and the same kernels the server runs.
//
//   superroc_ling3_l2_decode <model.gguf> <prompt-text> [ntok=64] [tg=32] [max-ctx=4096]
//
// Exit: 0 ok, 2 load failed (the bind / backend error is printed verbatim),
// 3 prompt pass failed, 4 decode failed. Every failure line is prefixed so a
// log grep finds it.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/models/ling3/engine.hpp"

namespace l3 = ::superroc::models::ling3;

namespace {

double SecondsSince(const std::chrono::steady_clock::time_point& t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::setbuf(stdout, nullptr);
  if (argc < 3) {
    std::printf("usage: %s <model.gguf> <prompt-text> [ntok=64] [tg=32] [max-ctx=4096]\n", argv[0]);
    return 64;
  }
  const char* model_path = argv[1];
  const std::string prompt_text = argv[2];
  const int ntok = argc > 3 ? std::atoi(argv[3]) : 64;
  const int tg = argc > 4 ? std::atoi(argv[4]) : 32;
  const std::uint32_t max_ctx = argc > 5 ? (std::uint32_t) std::atoi(argv[5]) : 4096u;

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
  const double load_s = SecondsSince(t_load0);
  const l3::Config& c = model->config();
  std::printf("LOAD_OK: %.1f s, resident %.2f GiB, layers %u (+%u MTP), hidden %u, experts %u top-%u, "
              "kv_lora %u, context_length %u (max_ctx %u), vocab %u, tokenizer nfc=%d\n",
              load_s, (double) model->ResidentBytes() / (1u << 30), c.num_layers, c.nextn_layers,
              c.hidden_size, c.num_experts, c.num_experts_used, c.mla_kv_lora_rank,
              c.context_length, max_ctx, c.vocab_size, model->tokenizer().nfc() ? 1 : 0);

  // ---- 1. decode only: tg tokens from a fresh state ------------------------
  {
    std::string serr;
    auto session = model->CreateSession(superroc::core::SessionMode::kAutoregressive, max_ctx, &serr);
    if (!session) {
      std::printf("STATE_FAIL: %s\n", serr.c_str());
      return 2;
    }
    const std::int32_t seed = model->tokenizer().Bos() >= 0 ? model->tokenizer().Bos() : 0;
    if (!session->Evaluate(seed, &serr)) {
      std::printf("SEED_FAIL: %s\n", serr.c_str());
      return 4;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < tg; ++i) {
      if (!session->Evaluate(session->Argmax(), &serr)) {
        std::printf("STEP_FAIL at %d: %s\n", i, serr.c_str());
        return 4;
      }
    }
    const double s = SecondsSince(t0);
    std::printf("TG%d: %.3f s = %.2f ms/token = %.2f tok/s (decode only, fresh state)\n", tg, s,
                1000.0 * s / (tg > 0 ? tg : 1), (tg > 0 ? tg : 0) / (s > 0 ? s : 1e-9));
  }

  // ---- 2. prompt pass + greedy decode -------------------------------------
  {
    std::string serr;
    auto session = model->CreateSession(superroc::core::SessionMode::kAutoregressive, max_ctx, &serr);
    if (!session) {
      std::printf("STATE_FAIL: %s\n", serr.c_str());
      return 2;
    }
    session->Reset();
    const std::vector<std::int32_t> ids = model->tokenizer().Encode(prompt_text);
    std::printf("PROMPT: %zu tokens:", ids.size());
    for (std::size_t i = 0; i < ids.size() && i < 64; ++i) std::printf(" %d", ids[i]);
    std::printf("%s\n", ids.size() > 64 ? " ..." : "");
    const auto tp0 = std::chrono::steady_clock::now();
    if (!session->EvaluateBatch(ids, &serr)) {
      std::printf("PREFILL_FAIL: %s\n", serr.c_str());
      return 3;
    }
    const double pf_s = SecondsSince(tp0);
    std::printf("PREFILL_OK: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), pf_s,
                pf_s > 0 ? (double) ids.size() / pf_s : 0.0);

    std::string text;
    std::vector<std::int32_t> out;
    const auto td0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ntok; ++i) {
      const std::int32_t next = session->Argmax();
      out.push_back(next);
      text += model->TokenText(next);
      if (model->IsStopToken(next)) {
        std::printf("STOP: eos token %d after %d tokens\n", next, i + 1);
        break;
      }
      if (i + 1 < ntok && !session->Evaluate(next, &serr)) {
        std::printf("STEP_FAIL at %d: %s\n", i, serr.c_str());
        return 4;
      }
    }
    const double dd_s = SecondsSince(td0);
    std::printf("DECODE_IDS (%zu):", out.size());
    for (std::int32_t t : out) std::printf(" %d", t);
    std::printf("\n");
    std::printf("DECODE_STATS: %zu tokens in %.3f s = %.2f tok/s (greedy, after the prompt pass)\n",
                out.size(), dd_s, dd_s > 0 ? (double) out.size() / dd_s : 0.0);
    std::printf("----- TEXT BEGIN -----\n%s\n----- TEXT END -----\n", text.c_str());
  }
  return 0;
}
