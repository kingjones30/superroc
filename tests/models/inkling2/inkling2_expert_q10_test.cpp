// Inkling 2: one prompt pass per size. Prints the op-group profile and,
// when this process turns SUPERROC_INK_EXPERT_PROFILE on for the hooks pass,
// the summed expert GEMM times and the group-size histogram.
//   argv[1] / SUPERROC_INK_GGUF   model file (required)
//   SUPERROC_INK_PPL_TEXT         corpus (prefix, not a tile)
//   SUPERROC_INK_Q10_SIZES        comma list, default 512,2048 (each <= 2048)
//   SUPERROC_FP4_MOE_SPLIT        read by the library (unset=16, or 0/16/32/48)
//   SUPERROC_FP4_GRP64            read once by the library (0 = 16-token path)
//   SUPERROC_INK_Q10_CMP=0        skip the bitwise compare after a split run
// Exit 0 when every pass prints. A compare mismatch throws from the pass.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_expert_q10_test built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr std::uint32_t kMaxContext = 4096;

const char* kGroupNames[] = {"proj",   "attn",    "conv",    "norms_mix",
                             "router", "experts", "control", "head"};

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

std::vector<int> Sizes() {
  const char* env = std::getenv("SUPERROC_INK_Q10_SIZES");
  const std::string text =
      (env != nullptr && env[0] != '\0') ? env : "512,2048";
  std::vector<int> out;
  std::size_t i = 0;
  while (i < text.size()) {
    const std::size_t comma = text.find(',', i);
    const std::string piece = text.substr(
        i, comma == std::string::npos ? std::string::npos : comma - i);
    if (!piece.empty()) {
      char* end = nullptr;
      const long n = std::strtol(piece.c_str(), &end, 10);
      if (end == piece.c_str() || *end != '\0' || n <= 0 || n > 2048) {
        throw std::runtime_error("bad SUPERROC_INK_Q10_SIZES value " + piece);
      }
      out.push_back(static_cast<int>(n));
    }
    if (comma == std::string::npos) {
      break;
    }
    i = comma + 1;
  }
  if (out.empty()) {
    throw std::runtime_error("SUPERROC_INK_Q10_SIZES is empty");
  }
  return out;
}

int SplitEnv() {
  const char* env = std::getenv("SUPERROC_FP4_MOE_SPLIT");
  if (env == nullptr || env[0] == '\0') {
    return 16;
  }
  return std::atoi(env);
}

void ProfileOne(superroc::hip::QwenGpuExecutor* executor,
                const std::vector<TokenId>& corpus, int n, const char* pass) {
  if (static_cast<int>(corpus.size()) < n) {
    throw std::runtime_error("corpus shorter than the profile");
  }
  const std::vector<TokenId> prompt(corpus.begin(), corpus.begin() + n);
  executor->Reset();
  const auto prof = executor->ProfileInkling2PromptPass(prompt, 0);
  std::printf("Q10_PROFILE pass=%s n=%d experts_ms=%.4f total_ms=%.4f spans=%d",
              pass, n, prof.groups[superroc::hip::kInkling2ProfileExperts],
              prof.total_ms, prof.spans);
  for (int g = 0; g < superroc::hip::kInkling2ProfileGroups; ++g) {
    std::printf(" %s_ms=%.4f", kGroupNames[g], prof.groups[g]);
  }
  std::printf("\n");
  std::fflush(stdout);
}

void PrintGemm(int n) {
  const SuperrocFp4ExpertProf p = superroc_fp4_expert_prof_get();
  std::printf(
      "Q10_GEMM n=%d calls=%d gateup_ms=%.4f down_ms=%.4f "
      "g1_16=%d g17_32=%d g33_48=%d g49_64=%d g65_128=%d g129_256=%d "
      "t1_16=%lld t17_32=%lld t33_48=%lld t49_64=%lld t65_128=%lld "
      "t129_256=%lld "
      "waste64=%lld waste16=%lld\n",
      n, p.calls, p.gateup_ms, p.down_ms, p.grp_1_16, p.grp_17_32, p.grp_33_48,
      p.grp_49_64, p.grp_65_128, p.grp_129_256, p.tok_1_16, p.tok_17_32,
      p.tok_33_48, p.tok_49_64, p.tok_65_128, p.tok_129_256, p.waste64,
      p.waste16);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model = argc > 1 ? argv[1] : std::getenv("SUPERROC_INK_GGUF");
  if (model == nullptr || model[0] == '\0' || !fs::exists(model)) {
    std::cout << "SKIP inkling2_expert_q10_test: model unset\n";
    return 77;
  }
  const char* ppl_env = std::getenv("SUPERROC_INK_PPL_TEXT");
  const fs::path ppl_path =
      ppl_env != nullptr ? fs::path(ppl_env) : fs::path("ppl.txt");
  if (!fs::exists(ppl_path)) {
    std::cout << "SKIP inkling2_expert_q10_test: missing corpus " << ppl_path
              << "\n";
    return 77;
  }
  try {
    const std::vector<int> sizes = Sizes();
    const char* grp = std::getenv("SUPERROC_FP4_GRP64");
    const char* cmp_skip = std::getenv("SUPERROC_INK_Q10_CMP");
    const int split = SplitEnv();
    std::printf("Q10_CFG model=%s split=%d grp64=%s sizes=%zu\n", model, split,
                grp != nullptr ? grp : "unset", sizes.size());
    std::fflush(stdout);
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model, &error);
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
    const auto corpus = Tokenize(executor->GetTokenizer(), ReadFile(ppl_path));
    std::printf("Q10_CORPUS tokens=%zu\n", corpus.size());
    std::fflush(stdout);

    unsetenv("SUPERROC_INK_EXPERT_PROFILE");
    unsetenv("SUPERROC_INK_EXPERT_CMP");
    ProfileOne(executor.get(), corpus, sizes.front(), "warmup");
    for (int n : sizes) {
      ProfileOne(executor.get(), corpus, n, "clean");
    }
    setenv("SUPERROC_INK_EXPERT_PROFILE", "1", 1);
    for (int n : sizes) {
      superroc_fp4_expert_prof_reset();
      ProfileOne(executor.get(), corpus, n, "hooks");
      PrintGemm(n);
    }
    unsetenv("SUPERROC_INK_EXPERT_PROFILE");
    const bool want_cmp =
        (split == 16 || split == 32 || split == 48) &&
        !(cmp_skip != nullptr && std::strcmp(cmp_skip, "0") == 0);
    if (want_cmp) {
      setenv("SUPERROC_INK_EXPERT_CMP", "1", 1);
      for (int n : sizes) {
        ProfileOne(executor.get(), corpus, n, "cmp");
      }
      std::printf("Q10_CMP_DONE split=%d\n", split);
      std::fflush(stdout);
    }
    std::printf("Q10_DONE\n");
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Q10_FAIL " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
