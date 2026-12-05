// ling3_snapshot_test: a session snapshot taken at the end of a prompt and
// restored after more tokens were evaluated gives the same next-token logits,
// byte for byte, as the session that never went past the prompt.
//
//   ling3_snapshot_test <model.gguf> <text-file> [prompt=1500] [extra=40]
//
// Session A prefills `prompt` tokens of the text, saves a snapshot, evaluates
// `extra` more tokens, restores the snapshot and evaluates token t (the next
// token of the text). Session B prefills the same `prompt` tokens and
// evaluates t. PASS when A's and B's logits are identical and A's restored
// position and token history equal B's. Exit 0 pass, 1 fail, 2 setup error.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "src/models/ling3/engine.hpp"

namespace l3 = superroc::models::ling3;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: %s <model.gguf> <text-file> [prompt] [extra]\n",
                argv[0]);
    return 2;
  }
  const int prompt_n = argc > 3 ? std::atoi(argv[3]) : 1500;
  const int extra_n = argc > 4 ? std::atoi(argv[4]) : 40;
  std::ifstream in(argv[2], std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  l3::ModelOptions opt;
  opt.max_context = static_cast<std::uint32_t>(prompt_n + extra_n + 64);
  opt.backend = l3::BackendKind::kRocm;
  opt.prefill_batch = 1;
  opt.stream_experts = false;
  std::string err;
  auto model = l3::Model::Load(argv[1], opt, &err);
  if (!model) {
    std::printf("LOAD_FAIL: %s\n", err.c_str());
    return 2;
  }
  const std::vector<std::int32_t> tokens =
      model->tokenizer().Encode(text, false, false);
  if (static_cast<int>(tokens.size()) < prompt_n + extra_n + 1) {
    std::printf("TEXT_SHORT: %zu tokens\n", tokens.size());
    return 2;
  }
  const std::vector<std::int32_t> prompt(tokens.begin(),
                                         tokens.begin() + prompt_n);
  const std::int32_t next = tokens[static_cast<std::size_t>(prompt_n)];

  auto a = model->CreateSession(superroc::core::SessionMode::kAutoregressive,
                                opt.max_context, &err);
  auto b = model->CreateSession(superroc::core::SessionMode::kAutoregressive,
                                opt.max_context, &err);
  if (!a || !b) {
    std::printf("SESSION_FAIL: %s\n", err.c_str());
    return 2;
  }
  // Prefill in the backend's chunk size, as the server does.
  const std::size_t chunk = l3::PrefillBatchChunk();
  for (std::size_t i = 0; i < prompt.size(); i += chunk) {
    const std::size_t n = std::min(chunk, prompt.size() - i);
    const std::span<const std::int32_t> piece(prompt.data() + i, n);
    const bool last = i + n == prompt.size();
    if (!a->EvaluateBatch(piece, &err, last) ||
        !b->EvaluateBatch(piece, &err, last)) {
      std::printf("PREFILL_FAIL: %s\n", err.c_str());
      return 2;
    }
  }
  std::vector<std::uint8_t> image;
  if (!a->SaveSnapshot(image, &err)) {
    std::printf("SAVE_FAIL: %s\n", err.c_str());
    return 1;
  }
  std::printf("SNAPSHOT bytes=%zu position=%u\n", image.size(), a->Position());
  for (int i = 0; i < extra_n; ++i) {
    if (!a->Evaluate(tokens[static_cast<std::size_t>(prompt_n + i)], &err)) {
      std::printf("EXTRA_FAIL: %s\n", err.c_str());
      return 2;
    }
  }
  if (!a->RestoreSnapshot(image, &err)) {
    std::printf("RESTORE_FAIL: %s\n", err.c_str());
    return 1;
  }
  const bool hist =
      a->Position() == b->Position() && a->Tokens() == b->Tokens();
  const bool prev = a->Logits().size() == b->Logits().size() &&
                    std::memcmp(a->Logits().data(), b->Logits().data(),
                                b->Logits().size() * sizeof(float)) == 0;
  if (!a->Evaluate(next, &err) || !b->Evaluate(next, &err)) {
    std::printf("NEXT_FAIL: %s\n", err.c_str());
    return 2;
  }
  const bool same = a->Logits().size() == b->Logits().size() &&
                    std::memcmp(a->Logits().data(), b->Logits().data(),
                                b->Logits().size() * sizeof(float)) == 0;
  std::printf("RESULT history=%s restored_logits=%s next_logits=%s\n",
              hist ? "equal" : "DIFFER", prev ? "equal" : "DIFFER",
              same ? "equal" : "DIFFER");
  std::printf("%s\n", hist && prev && same ? "PASS" : "FAIL");
  return hist && prev && same ? 0 : 1;
}
