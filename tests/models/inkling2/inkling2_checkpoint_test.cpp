// Inkling 2: the armed mid-prompt checkpoint fires and restores exactly.
// Reference path: arm at A, walk all N prompt tokens through the prompt walk
// (single ForwardPromptBatch; the walk itself is the single-token loop in
// ForwardInkling2PromptChunk), SavePromptCheckpoint, record the last-token
// logits and 16 greedy decode ids. Restore path: a fresh executor restores the
// checkpoint, feeds tokens [A, N) from position A, then the same 16 greedy
// steps. Gates: last-token logits memcmp-identical, 16 greedy ids identical.
// Cases: N=300 A=173 (interior, not a
// chunk or window boundary); N=1300 A=1100 (crosses the 1024 local window, so
// the ring wrap is exercised).
// Usage: inkling2_checkpoint_test <gguf> <prompt-text> <N> <A>
// Exit 0 pass, 1 fail, 77 skipped.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/arguments.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_checkpoint_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  Expect(!input.fail(), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

std::vector<TokenId> Tokenize(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    const std::string& prompt) {
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(prompt, options);
}

std::vector<TokenId> TopIds(const std::vector<float>& logits, int n) {
  std::vector<TokenId> order(logits.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = static_cast<TokenId>(i);
  }
  const int take = std::min<int>(n, static_cast<int>(order.size()));
  std::partial_sort(
      order.begin(), order.begin() + take, order.end(),
      [&logits](TokenId a, TokenId b) { return logits[a] > logits[b]; });
  order.resize(static_cast<std::size_t>(take));
  return order;
}

double LogitSum(const std::vector<float>& logits) {
  double sum = 0.0;
  for (const float value : logits) {
    sum += value;
  }
  return sum;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv))
    return kSkipped;
  if (argc < 5) {
    std::cerr << "usage: inkling2_checkpoint_test <gguf> <prompt-text> <N> "
                 "<arm>\n";
    std::cout << "SKIP: inkling2_checkpoint_test needs <gguf> <prompt-text> "
                 "<N> <arm>\n";
    return kSkipped;
  }
  const fs::path model_path(argv[1]);
  const fs::path prompt_path(argv[2]);
  const std::size_t prompt_len = static_cast<std::size_t>(std::stoul(argv[3]));
  const std::uint32_t arm = static_cast<std::uint32_t>(std::stoul(argv[4]));
  if (!fs::exists(model_path) || !fs::exists(prompt_path)) {
    std::cout << "SKIP: inkling2_checkpoint_test: missing input file\n";
    return kSkipped;
  }
  Expect(arm > 0 && arm < prompt_len, "arm must satisfy 0 < arm < N");
  try {
    std::string error;
    auto owner =
        superroc::core::GgufReader::OpenFile(model_path.string(), &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    // 2048 holds the 1300-token prompt plus the 16 greedy steps; both
    // executors use the same context (RestoreSnapshot requires it).
    constexpr std::uint32_t kContext = 2048;
    auto reference = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                            kContext, policy);
    Expect(reference != nullptr, error);
    auto restored = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                           kContext, policy);
    Expect(restored != nullptr, error);
    const auto& config = reference->GetConfig();
    Expect(config.inkling2, "model is not inkling2_loop");
    std::cout << "model layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount()
              << " vocab=" << config.vocab_size
              << " unpadded=" << config.vocab_size_unpadded
              << " max_prompt_batch=" << reference->GetMaxPromptBatch()
              << " max_context=" << reference->GetMaxContext() << "\n";
    Expect(prompt_len <= reference->GetMaxPromptBatch(),
           "prompt does not fit in one prompt chunk");

    const auto all_tokens =
        Tokenize(reference->GetTokenizer(), ReadFile(prompt_path));
    Expect(all_tokens.size() >= prompt_len,
           "prompt text yields only " + std::to_string(all_tokens.size()) +
               " tokens, need " + std::to_string(prompt_len));
    const std::vector<TokenId> prompt(all_tokens.begin(),
                                      all_tokens.begin() + prompt_len);
    std::cout << "prompt tokens=" << prompt.size() << " arm=" << arm
              << " first=" << prompt.front() << " last=" << prompt.back()
              << "\n";

    // --- reference: arm, walk the whole prompt, capture at the arm ---
    reference->Reset();
    reference->ArmPromptCheckpoint(arm);
    const TokenId ref_next = reference->ForwardPromptBatch(prompt, 0, true);
    const auto t_capture0 = std::chrono::steady_clock::now();
    auto snapshot = reference->SavePromptCheckpoint();
    const auto t_capture1 = std::chrono::steady_clock::now();
    const std::vector<float> ref_logits = reference->CopyInkling2Logits();
    Expect(!ref_logits.empty(), "reference logits empty");
    std::vector<TokenId> ref_ids;
    {
      TokenId next = ref_next;
      for (int step = 0; step < 16; ++step) {
        ref_ids.push_back(next);
        next = reference->ForwardToken(
            next, static_cast<std::uint32_t>(prompt_len + step), true);
      }
    }
    const std::size_t sized_bytes = reference->SnapshotPayloadBytes(arm);
    std::cout << "snapshot valid_context=" << snapshot->ValidContext()
              << " payload_bytes=" << snapshot->PayloadBytes()
              << " sized_bytes=" << sized_bytes << " capture_ms="
              << std::chrono::duration<double, std::milli>(t_capture1 -
                                                           t_capture0)
                     .count()
              << "\n";
    std::cout << "ref next=" << ref_next
              << " logit_sum=" << LogitSum(ref_logits) << " top5:";
    for (const TokenId id : TopIds(ref_logits, 5)) {
      std::cout << " " << id << ":" << ref_logits[id];
    }
    std::cout << "\nref greedy:";
    for (const TokenId id : ref_ids) {
      std::cout << " " << id;
    }
    std::cout << "\n";

    // --- restore: fresh executor from the checkpoint, feed [arm, N) ---
    restored->Reset();
    const auto t_restore0 = std::chrono::steady_clock::now();
    restored->RestoreSnapshot(*snapshot);
    const auto t_restore1 = std::chrono::steady_clock::now();
    const std::vector<TokenId> tail(prompt.begin() + arm, prompt.end());
    const TokenId cmp_next = restored->ForwardPromptBatch(tail, arm, true);
    const std::vector<float> cmp_logits = restored->CopyInkling2Logits();
    std::vector<TokenId> cmp_ids;
    {
      TokenId next = cmp_next;
      for (int step = 0; step < 16; ++step) {
        cmp_ids.push_back(next);
        next = restored->ForwardToken(
            next, static_cast<std::uint32_t>(prompt_len + step), true);
      }
    }
    std::cout << "restore_ms="
              << std::chrono::duration<double, std::milli>(t_restore1 -
                                                           t_restore0)
                     .count()
              << "\ncmp next=" << cmp_next
              << " logit_sum=" << LogitSum(cmp_logits) << " top5:";
    for (const TokenId id : TopIds(cmp_logits, 5)) {
      std::cout << " " << id << ":" << cmp_logits[id];
    }
    std::cout << "\ncmp greedy:";
    for (const TokenId id : cmp_ids) {
      std::cout << " " << id;
    }
    std::cout << "\n";

    // --- compact roundtrip: the disk tier's payload path ---
    // Serialize the same checkpoint the way the disk store does
    // (CompactPayloadBytes + SerializeCompact) and restore it into another
    // fresh executor with RestoreCompactSnapshot, then the same tail walk
    // and 16 greedy steps. The gate is the same bit-exact comparison: the
    // persistent payload must carry every row the RAM snapshot kept.
    auto compact = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                          kContext, policy);
    Expect(compact != nullptr, error);
    const std::size_t gpu_payload_bytes = snapshot->CompactPayloadBytes();
    std::vector<std::uint8_t> disk_payload(gpu_payload_bytes);
    Expect(snapshot->SerializeCompact(disk_payload) == gpu_payload_bytes,
           "compact serializer byte count");
    std::vector<std::uint8_t> disk_payload_again(gpu_payload_bytes);
    Expect(snapshot->SerializeCompact(disk_payload_again) == gpu_payload_bytes,
           "compact serializer byte count (second)");
    Expect(std::memcmp(disk_payload.data(), disk_payload_again.data(),
                       gpu_payload_bytes) == 0,
           "compact serialization is deterministic");
    compact->RestoreCompactSnapshot(
        disk_payload, static_cast<std::uint32_t>(snapshot->ValidContext()));
    const TokenId disk_next = compact->ForwardPromptBatch(tail, arm, true);
    const std::vector<float> disk_logits = compact->CopyInkling2Logits();
    std::vector<TokenId> disk_ids;
    {
      TokenId next = disk_next;
      for (int step = 0; step < 16; ++step) {
        disk_ids.push_back(next);
        next = compact->ForwardToken(
            next, static_cast<std::uint32_t>(prompt_len + step), true);
      }
    }
    const bool disk_logits_equal =
        ref_logits.size() == disk_logits.size() &&
        std::memcmp(ref_logits.data(), disk_logits.data(),
                    ref_logits.size() * sizeof(float)) == 0;
    std::size_t disk_first_diff = ref_logits.size();
    if (!disk_logits_equal && ref_logits.size() == disk_logits.size()) {
      for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        if (ref_logits[i] != disk_logits[i]) {
          disk_first_diff = i;
          break;
        }
      }
    }
    const bool disk_ids_equal = ref_ids == disk_ids;
    const bool disk_next_equal = ref_next == disk_next;
    std::cout << (disk_logits_equal ? "PASS " : "FAIL ")
              << "compact logits memcmp bytes="
              << ref_logits.size() * sizeof(float);
    if (!disk_logits_equal) {
      std::cout << " first_diff=" << disk_first_diff;
      if (disk_first_diff < ref_logits.size()) {
        std::cout << " ref=" << ref_logits[disk_first_diff]
                  << " disk=" << disk_logits[disk_first_diff];
      }
    }
    std::cout << "\n"
              << (disk_ids_equal ? "PASS " : "FAIL ") << "compact greedy16"
              << "\n"
              << (disk_next_equal ? "PASS " : "FAIL ") << "compact first_token"
              << "\n";

    // --- gates ---
    bool logits_equal = ref_logits.size() == cmp_logits.size() &&
                        std::memcmp(ref_logits.data(), cmp_logits.data(),
                                    ref_logits.size() * sizeof(float)) == 0;
    std::size_t first_diff = ref_logits.size();
    if (!logits_equal && ref_logits.size() == cmp_logits.size()) {
      for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        if (ref_logits[i] != cmp_logits[i]) {
          first_diff = i;
          break;
        }
      }
    }
    const bool ids_equal = ref_ids == cmp_ids;
    const bool next_equal = ref_next == cmp_next;
    const bool bytes_match = snapshot->PayloadBytes() == sized_bytes;
    std::cout << (logits_equal ? "PASS " : "FAIL ")
              << "logits memcmp bytes=" << ref_logits.size() * sizeof(float);
    if (!logits_equal) {
      std::cout << " first_diff=" << first_diff;
      if (first_diff < ref_logits.size()) {
        std::cout << " ref=" << ref_logits[first_diff]
                  << " cmp=" << cmp_logits[first_diff];
      }
    }
    std::cout << "\n"
              << (ids_equal ? "PASS " : "FAIL ") << "greedy16"
              << "\n"
              << (next_equal ? "PASS " : "FAIL ") << "first_token"
              << "\n"
              << (bytes_match ? "PASS " : "FAIL ") << "snapshot_bytes"
              << "\n";
    const bool ok = logits_equal && ids_equal && next_equal && bytes_match &&
                    disk_logits_equal && disk_ids_equal && disk_next_equal;
    std::cout << "INKLING2_CHECKPOINT " << (ok ? "PASS" : "FAIL")
              << " N=" << prompt_len << " arm=" << arm << "\n";
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_checkpoint_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
