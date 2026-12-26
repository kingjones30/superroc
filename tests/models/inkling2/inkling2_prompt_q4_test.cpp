// Inkling 2: find the layer-9 op.
//   argv[1] / SUPERROC_INK_GGUF      the Q8_0 model file (required)
//   argv[2] / SUPERROC_INK_GGUF_FP4   the FP4-FAST model file (optional;
//                                     SKIP line when absent)
//   SUPERROC_INK_PPL_TEXT  the scoring corpus (>= 513 tokens)
// Prints: config + walk table + layer table; per-op dump prompt-vs-decode at
// slots 9 (first visit of physical layer 9) and 8 (control), rel L2 per
// stage; op-group profile of one n=512 pass on FAST. Report-only: exit 0
// unless an exception fires.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_prompt_q4_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr std::uint32_t kMaxContext = 4096;
constexpr std::size_t kDumpN = 513;

const char* kStageNames[superroc::hip::kInkling2OpDumpStages] = {
    "mix_in0",
    "mix_in1",
    "mix_in2",
    "norm_in0",
    "norm_in1",
    "norm_in2",
    "q",
    "k",
    "v",
    "rel",
    "conv_k",
    "conv_v",
    "clip_q",
    "clip_k",
    "norm_v",
    "clip_rel",
    "attn_pre_gate",
    "gate",
    "attn_gated",
    "proj_pre_conv",
    "proj_post_conv",
    "ffn_mix",
    "ffn_norm",
    "ids",
    "weights",
    "expert_out",
    "expert_post_conv",
    "residual",
    "ctrl_attn",
    "ctrl_ffn",
};

// Stage group: 0 hidden, 1 attn, 2 kv, 3 rel, 4 n_used.
int StageGroup(int stage) {
  switch (stage) {
    case 6:
    case 12:
    case 16:
    case 17:
    case 18:
      return 1;
    case 7:
    case 8:
    case 10:
    case 11:
    case 13:
    case 14:
      return 2;
    case 9:
    case 15:
      return 3;
    case 23:
    case 24:
      return 4;
    default:
      return 0;
  }
}

const char* kProfileNames[superroc::hip::kInkling2ProfileGroups] = {
    "proj", "attn", "conv", "norms_mix", "router", "experts", "control", "head",
};

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (input.fail()) {
    throw std::runtime_error("cannot open " + path.string());
  }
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

double RelL2(const float* a, const float* b, std::size_t n, double* norm_b) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (norm_b != nullptr) {
    *norm_b = std::sqrt(den);
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-9);
}

void DumpSlot(superroc::hip::QwenGpuExecutor* executor,
              const std::vector<TokenId>& prompt, std::uint32_t slot,
              const std::string& tag, std::uint32_t hidden, std::uint32_t attn,
              std::uint32_t kv, std::uint32_t rel, std::uint32_t n_used) {
  const std::uint32_t counts[5] = {hidden, attn, kv, rel, n_used};
  std::uint32_t dim_p = 0;
  std::uint32_t dim_d = 0;
  executor->Reset();
  const auto dump_p =
      executor->CaptureInkling2OpDumpPrompt(prompt, 0, slot, &dim_p);
  executor->Reset();
  const auto dump_d =
      executor->CaptureInkling2OpDumpDecode(prompt, slot, &dim_d);
  if (dim_p != dim_d || dim_p == 0) {
    throw std::runtime_error("op-dump stage_dim mismatch");
  }
  if (dump_p.size() !=
          static_cast<std::size_t>(superroc::hip::kInkling2OpDumpStages) *
              dim_p ||
      dump_d.size() != dump_p.size()) {
    throw std::runtime_error("op-dump size mismatch");
  }
  const std::uint32_t dim = dim_p;
  double max_rel = 0.0;
  int max_stage = -1;
  std::cout << "opdump " << tag << " slot=" << slot << " n=" << prompt.size()
            << " stage_dim=" << dim << "\n";
  for (int s = 0; s < superroc::hip::kInkling2OpDumpStages; ++s) {
    const std::uint32_t count = counts[StageGroup(s)];
    if (count > dim) {
      throw std::runtime_error("op-dump count exceeds stage_dim");
    }
    const float* a = dump_p.data() + static_cast<std::size_t>(s) * dim;
    const float* b = dump_d.data() + static_cast<std::size_t>(s) * dim;
    double norm_b = 0.0;
    const double rel_l2 = RelL2(a, b, count, &norm_b);
    if (OrInf(rel_l2) > max_rel) {
      max_rel = OrInf(rel_l2);
      max_stage = s;
    }
    std::cout << "  stage " << s << " " << kStageNames[s] << " count=" << count
              << " relL2=" << rel_l2 << " norm_decode=" << norm_b;
    if (s == 23) {
      std::size_t mism = 0;
      for (std::uint32_t i = 0; i < count; ++i) {
        if (a[i] != b[i]) {
          ++mism;
        }
      }
      std::cout << " id_mismatch=" << mism << "/" << count;
    }
    std::cout << "\n";
  }
  std::cout << "opdump " << tag << " max_rel=" << max_rel << " at stage "
            << max_stage << " (" << kStageNames[max_stage] << ")\n";
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* q8_env = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  const char* fp4_env =
      argc > 2 ? argv[2] : std::getenv("SUPERROC_INK_GGUF_FP4");
  try {
    const fs::path ppl_path =
        std::getenv("SUPERROC_INK_PPL_TEXT") != nullptr
            ? fs::path(std::getenv("SUPERROC_INK_PPL_TEXT"))
            : fs::path("ppl.txt");
    if (!fs::exists(ppl_path)) {
      std::cout << "SKIP inkling2_prompt_q4_test: missing corpus "
                << ppl_path.string() << "\n";
      return 77;
    }
    if (q8_env == nullptr || q8_env[0] == '\0' || !fs::exists(q8_env)) {
      std::cout << "SKIP inkling2_prompt_q4_test: SUPERROC_INK_GGUF "
                   "is unset\n";
      return 77;
    }
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(q8_env, &error);
    if (owner == nullptr) {
      throw std::runtime_error(error);
    }
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    if (shared == nullptr) {
      throw std::runtime_error(error);
    }
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                           kMaxContext, policy);
    if (executor == nullptr) {
      throw std::runtime_error(error);
    }
    const auto& config = executor->GetConfig();
    if (!config.inkling2) {
      throw std::runtime_error("model is not inkling2_loop");
    }
    const auto& corpus = Tokenize(executor->GetTokenizer(), ReadFile(ppl_path));
    std::cout << "model layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount()
              << " hidden=" << config.hidden_size
              << " heads=" << config.num_attention_heads
              << " kv_heads=" << config.num_key_value_heads
              << " head_dim=" << config.head_dim
              << " rel_dims=" << config.relative_dims
              << " n_used=" << config.expert_used_count
              << " expert_ff=" << config.expert_feed_forward_length
              << " corpus tokens=" << corpus.size() << "\n";
    std::cout << "loop start=" << config.loop_start
              << " end=" << config.loop_end << " count=" << config.loop_count
              << " gate_rank=" << config.loop_gate_rank
              << " mix_block=" << config.mix_block_size
              << " conv_width=" << config.conv_width
              << " extent=" << config.relative_extent
              << " window=" << config.swa_window
              << " qk_clip=" << config.qk_clip
              << " rel_clip=" << config.relative_clip << "\n";
    std::cout << "layers swa:";
    for (std::uint32_t l = 0; l < config.num_layers; ++l) {
      std::cout << (config.LayerIsInklingSwa(l) ? " 1" : " 0");
    }
    std::cout << "\n";
    const auto walk = superroc::models::inkling2::WalkOrder(config);
    std::cout << "walk entries=" << walk.count << "\n";
    for (std::uint32_t i = 0; i < walk.count; ++i) {
      const auto& e = walk.entries[i];
      std::cout << "  entry " << i << " slot=" << e.slot << " ip=" << e.ip
                << " pass=" << e.pass << " phys=" << e.physical
                << " swa=" << config.LayerIsInklingSwa(e.physical)
                << " block=" << (e.ip % config.mix_block_size == 0 ? 1 : 0)
                << " loop_entry="
                << (e.pass >= 1 && e.ip == config.loop_start ? 1 : 0) << "\n";
    }

    if (corpus.size() < kDumpN) {
      throw std::runtime_error("corpus too short for the op dump");
    }
    const std::vector<TokenId> prompt(corpus.begin(), corpus.begin() + kDumpN);
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t attn = config.num_attention_heads * config.head_dim;
    const std::uint32_t kv = config.num_key_value_heads * config.head_dim;
    const std::uint32_t rel = config.relative_dims * config.num_attention_heads;
    const std::uint32_t n_used = config.expert_used_count;
    DumpSlot(executor.get(), prompt, 9, "layer9", hidden, attn, kv, rel,
             n_used);
    DumpSlot(executor.get(), prompt, 8, "layer8", hidden, attn, kv, rel,
             n_used);

    if (fp4_env != nullptr && fp4_env[0] != '\0' && fs::exists(fp4_env)) {
      auto owner_f = superroc::core::GgufReader::OpenFile(fp4_env, &error);
      if (owner_f == nullptr) {
        throw std::runtime_error(error);
      }
      auto shared_f = superroc::hip::QwenGpuModel::CreateFromGguf(
          std::shared_ptr<const superroc::core::GgufReader>(std::move(owner_f)),
          &error);
      if (shared_f == nullptr) {
        throw std::runtime_error(error);
      }
      auto executor_f = superroc::hip::QwenGpuExecutor::Create(
          shared_f, &error, kMaxContext, policy);
      if (executor_f == nullptr) {
        throw std::runtime_error(error);
      }
      std::vector<TokenId> prof_prompt(corpus.begin(), corpus.begin() + 512);
      executor_f->Reset();
      const auto prof = executor_f->ProfileInkling2PromptPass(prof_prompt, 0);
      double grouped = 0.0;
      std::cout << "profile fast n=512 spans=" << prof.spans << "\n";
      for (int g = 0; g < superroc::hip::kInkling2ProfileGroups; ++g) {
        grouped += prof.groups[g];
        std::cout << "  group " << kProfileNames[g] << " ms=" << prof.groups[g]
                  << "\n";
      }
      std::cout << "profile total_ms=" << prof.total_ms
                << " grouped_ms=" << grouped
                << " unspanned_ms=" << (prof.total_ms - grouped) << "\n";
    } else {
      std::cout << "SKIP profile fast: SUPERROC_INK_GGUF_FP4 is unset\n";
    }

    std::cout << "INKLING2_Q4_OPDUMP DONE\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_prompt_q4_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
