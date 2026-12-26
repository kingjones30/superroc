// gemma4_bind_test -- loads each GGUF given on the command line, builds the
// config, binds every tensor and prints the file's type histogram.
//
// Usage:
//   gemma4_bind_test <model.gguf> [<model.gguf> ...]
//
// Each file is opened in the reader's metadata role: the tensor table and
// the payloads stay exactly as the file stores them (no load-time repack),
// so the histogram is the file's own. No weight is read. CPU only: no HIP,
// no GPU.
//
// Prints, per file, `config keys <n>`, `tensors bound <n>/<total>`, the
// histogram and `BIND_OK`, or `BIND_FAIL` with the reason. Exit 0 when every
// file binds, 1 otherwise, 77 without a file argument (the ctest skip code).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/weights.hpp"
#include "tests/testing/arguments.hpp"

namespace gemma4 = superroc::models::gemma4;
using superroc::core::GgmlType;

namespace {

/// The type's name as the lane's histogram spells it.
std::string HistogramName(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return "f32";
    case GgmlType::kF16:
      return "f16";
    case GgmlType::kQ8_0:
      return "q8_0";
    case GgmlType::kQ8_0_ROCMFPX:
      return "q8_0_rocmfpx";
    case GgmlType::kQ6_K:
      return "q6_K";
    case GgmlType::kQ4_0_ROCMFP4:
      return "q4_0_rocmfp4";
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return "q4_0_rocmfp4_fast";
    default:
      break;
  }
  std::string name(superroc::core::ToString(type));
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return name;
}

/// `type=count` per storage type, the most frequent first, then the name.
std::string Histogram(const std::map<GgmlType, std::uint64_t>& count) {
  std::vector<std::pair<std::string, std::uint64_t>> entries;
  for (const auto& [type, n] : count) {
    entries.emplace_back(HistogramName(type), n);
  }
  std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  std::string out;
  for (const auto& [name, n] : entries) {
    if (!out.empty()) {
      out += ' ';
    }
    out += name + '=' + std::to_string(n);
  }
  return out;
}

std::string Join(const std::vector<std::uint32_t>& values) {
  std::string out;
  for (const auto v : values) {
    if (!out.empty()) {
      out += ',';
    }
    out += std::to_string(v);
  }
  return out;
}

/// Bytes the bound views cover: every row priced with its storage format's
/// own stride, every expert matrix counted once.
std::uint64_t BoundBytes(const gemma4::Weights& w) {
  std::uint64_t bytes = 0;
  const auto add = [&](const gemma4::TensorRef& t) {
    if (!t.empty()) {
      bytes += t.SizeBytes();
    }
  };
  const auto addv = [&](const gemma4::VectorRef& v) { add(v.tensor); };
  add(w.token_embd);
  addv(w.output_norm);
  addv(w.rope_freqs);
  for (const auto& l : w.layers) {
    addv(l.attn_norm);
    add(l.attn_q);
    add(l.attn_k);
    add(l.attn_v);
    addv(l.attn_q_norm);
    addv(l.attn_k_norm);
    add(l.attn_output);
    addv(l.post_attention_norm);
    addv(l.ffn_norm);
    add(l.ffn_gate);
    add(l.ffn_up);
    add(l.ffn_down);
    addv(l.post_ffw_norm);
    addv(l.pre_ffw_norm_2);
    addv(l.post_ffw_norm_1);
    addv(l.post_ffw_norm_2);
    add(l.ffn_gate_inp);
    addv(l.ffn_gate_inp_scale);
    add(l.ffn_gate_up_exps);
    add(l.ffn_down_exps);
    addv(l.ffn_down_exps_scale);
    addv(l.layer_output_scale);
  }
  return bytes;
}

/// Binds one file; true when every tensor is bound with the file's layout.
bool BindFile(const std::string& path) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(
      path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (!reader) {
    std::printf("FILE %s\nBIND_FAIL %s: cannot open: %s\n", path.c_str(),
                path.c_str(), error.c_str());
    return false;
  }
  const auto total = static_cast<unsigned long long>(reader->GetTensorCount());

  // The file's histogram and byte total, from its tensor table.
  std::map<GgmlType, std::uint64_t> count;
  std::uint64_t file_bytes = 0;
  for (const auto& info : reader->GetTensors()) {
    ++count[info.type];
    file_bytes += info.size_bytes;
  }
  const std::string histogram = Histogram(count);

  auto config = gemma4::Config::FromGguf(*reader, &error);
  if (!config.has_value()) {
    std::printf(
        "FILE %s\nconfig keys 0\ntensors bound 0/%llu\nhistogram %s "
        "(%llu)\n",
        path.c_str(), total, histogram.c_str(), total);
    std::printf("BIND_FAIL %s: config: %s\n", path.c_str(), error.c_str());
    return false;
  }
  const gemma4::Config& c = *config;

  std::vector<std::uint32_t> full_layers;
  for (std::uint32_t i = 0; i < c.block_count; ++i) {
    if (c.IsFull(i)) {
      full_layers.push_back(i);
    }
  }
  const std::uint32_t full_kv =
      full_layers.empty() ? 0 : c.HeadCountKv(full_layers.front());
  std::fprintf(
      stderr,
      "gemma4_bind_test: %s: arch gemma4, %u blocks (%u full: %s), hidden %u, "
      "vocab %u, heads %u, head dim %u sliding / %u full, kv heads %u / %u, "
      "window %u, ffn %u, experts %u of %u x %u, rope %g / %g, softcap %g, "
      "bos %u eos %u unk %u pad %u mask %u add_bos %d\n",
      path.c_str(), c.block_count,
      static_cast<std::uint32_t>(full_layers.size()), Join(full_layers).c_str(),
      c.hidden_size, c.vocab_size, c.num_heads, c.key_length_swa, c.key_length,
      c.HeadCountKv(0), full_kv, c.sliding_window, c.feed_forward_length,
      c.expert_used_count, c.expert_count, c.expert_feed_forward_length,
      static_cast<double>(c.rope_freq_base_swa),
      static_cast<double>(c.rope_freq_base),
      static_cast<double>(c.final_logit_softcapping), c.bos_token_id,
      c.eos_token_id, c.unk_token_id, c.pad_token_id, c.mask_token_id,
      c.add_bos_token ? 1 : 0);
  std::printf("FILE %s\nconfig keys %u\n", path.c_str(), c.key_count);

  auto weights = gemma4::Weights::Bind(*reader, c, &error);
  if (!weights.has_value()) {
    std::printf("tensors bound 0/%llu\nhistogram %s (%llu)\n", total,
                histogram.c_str(), total);
    std::printf("BIND_FAIL %s: %s\n", path.c_str(), error.c_str());
    return false;
  }

  const auto bound_bytes = BoundBytes(*weights);
  std::printf("tensors bound %llu/%llu\n",
              static_cast<unsigned long long>(weights->bound_tensors), total);
  std::printf("histogram %s (%llu)\n", histogram.c_str(), total);
  std::printf("tensor bytes %llu, bound views %llu\n",
              static_cast<unsigned long long>(file_bytes),
              static_cast<unsigned long long>(bound_bytes));
  if (weights->bound_tensors != reader->GetTensorCount() ||
      bound_bytes != file_bytes) {
    std::printf("BIND_FAIL %s: bound %llu tensors, %llu of %llu bytes\n",
                path.c_str(),
                static_cast<unsigned long long>(weights->bound_tensors),
                static_cast<unsigned long long>(bound_bytes),
                static_cast<unsigned long long>(file_bytes));
    return false;
  }
  std::printf("BIND_OK %s\n", path.c_str());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv)) {
    return 77;
  }
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf> [<model.gguf> ...]\n",
                 argv[0]);
    return 77;
  }
  int ok = 0;
  for (int i = 1; i < argc; ++i) {
    if (BindFile(argv[i])) {
      ++ok;
    }
  }
  std::printf("RESULT bind %d/%d\n", ok, argc - 1);
  return ok == argc - 1 ? 0 : 1;
}
