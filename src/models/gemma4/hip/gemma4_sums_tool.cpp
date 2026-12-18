// gemma4_sums_tool.cpp — per-tensor sums of the prompt pass, one line per
// traced tensor, for the engine-vs-record comparison a correctness gate
// runs. The line layout and column formulas follow the record files the
// outside dumps write: `name rows last_row_sum last_row_sumsq total_sum
// total_sumsq`, width = ne[0] (rows of the traced 2-D tensor), rows =
// elements / width. A name traced in row order ends with the tensor's last
// row, so the per-name "last" columns stay the last row's even when a wide
// tensor is traced in row slabs.
//
// usage: gemma4_sums MODEL PROMPT_TXT OUT.sums.txt [--ctx N] [--gen-ids FILE]
//   The prompt text is tokenized with MODEL's own tokenizer (bos per the
//   file's add_bos flag, no eos). The engine runs one Prefill over the ids
//   with the trace on; every traced operator's sums go to OUT. Exit 0 on
//   success, 1 on any failure (the reason is on stdout as SUMS FAIL).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/hip/gemma4_engine.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace g4 = superroc::models::gemma4::gpu;

constexpr char kUsage[] =
    "usage: gemma4_sums MODEL PROMPT_TXT OUT.sums.txt [--ctx N]";

struct Acc {
  double last_sum{0.0};
  double last_sumsq{0.0};
  double sum{0.0};
  double sumsq{0.0};
  long long rows{0};
};

std::string Key(std::int32_t block, const char* name) {
  if (block < 0) {
    return std::string(name);
  }
  return std::string(name) + "-" + std::to_string(block);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("%s\n", kUsage);
    return 64;
  }
  const char* model = argv[1];
  const char* prompt_path = argv[2];
  const char* out_path = argv[3];
  std::uint32_t ctx_extra = 0;
  for (int i = 4; i < argc; ++i) {
    const bool has = i + 1 < argc;
    if (std::strcmp(argv[i], "--ctx") == 0 && has) {
      ctx_extra = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else {
      std::printf("SUMS FAIL unknown argument %s\n%s\n", argv[i], kUsage);
      return 64;
    }
  }

  std::string error;
  // The prompt text, tokenized by the model's own tokenizer.
  FILE* pf = std::fopen(prompt_path, "rb");
  if (pf == nullptr) {
    std::printf("SUMS FAIL open prompt %s\n", prompt_path);
    return 1;
  }
  std::string text;
  char buf[65536];
  std::size_t got;
  while ((got = std::fread(buf, 1, sizeof(buf), pf)) > 0) {
    text.append(buf, got);
  }
  std::fclose(pf);

  const auto tok_reader = superroc::core::GgufReader::OpenFile(
      model, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (tok_reader == nullptr) {
    std::printf("SUMS FAIL open %s: %s\n", model, error.c_str());
    return 1;
  }
  const auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*tok_reader,
                                                            &error);
  if (tokenizer == nullptr) {
    std::printf("SUMS FAIL tokenizer: %s\n", error.c_str());
    return 1;
  }
  superroc::tokenization::TokenizerOptions enc;
  enc.add_bos = tokenizer->AddBosToken();
  enc.add_eos = false;
  enc.parse_special_tokens = true;
  const auto encoded = tokenizer->Encode(text, enc);
  if (encoded.empty()) {
    std::printf("SUMS FAIL empty prompt\n");
    return 1;
  }
  std::vector<std::int32_t> ids(encoded.size());
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    ids[i] = static_cast<std::int32_t>(encoded[i]);
  }
  std::printf("SUMS n_prompt %zu\n", ids.size());

  g4::EngineOptions opt;
  opt.max_context = static_cast<std::uint32_t>(ids.size()) + ctx_extra;
  opt.warm_up = false;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("SUMS FAIL load: %s\n", error.c_str());
    return 1;
  }

  std::map<std::string, Acc> acc;
  std::vector<std::string> order;
  engine->SetTrace([&](std::int32_t blk, const char* name, const float* d,
                       std::size_t width, std::size_t rows) {
    if (d == nullptr || width == 0 || rows == 0) {
      return;
    }
    const std::string key = Key(blk, name);
    auto& a = acc[key];
    if (a.rows == 0) {
      order.push_back(key);
    }
    const float* last = d + (rows - 1) * width;
    double s = 0.0, q = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      const double v = static_cast<double>(last[i]);
      s += v;
      q += v * v;
    }
    a.last_sum = s;
    a.last_sumsq = q;
    const std::size_t n = rows * width;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = static_cast<double>(d[i]);
      a.sum += v;
      a.sumsq += v * v;
    }
    a.rows += static_cast<long long>(rows);
  });
  if (!engine->Prefill(ids.data(), ids.size(), nullptr, &error)) {
    std::printf("SUMS FAIL prefill: %s\n", error.c_str());
    return 1;
  }
  engine->SetTrace(nullptr);

  FILE* out = std::fopen(out_path, "wb");
  if (out == nullptr) {
    std::printf("SUMS FAIL open out %s\n", out_path);
    return 1;
  }
  for (const auto& key : order) {
    const Acc& a = acc[key];
    std::fprintf(out, "%s %lld %.9e %.9e %.9e %.9e\n", key.c_str(), a.rows,
                 a.last_sum, a.last_sumsq, a.sum, a.sumsq);
  }
  std::fclose(out);
  std::printf("SUMS_LINES %zu\n", order.size());
  std::printf("RESULT sums: ok\n");
  return 0;
}
