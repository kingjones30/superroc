// Quality lab CPU tool: tape and score for weight quantization effects.
// Loads a GGUF, decodes every 2-D tensor to F32 once (own buffers, refs
// repointed; 1-D tensors too when not F32), then runs teacher-forced windows.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/model_config.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/hip/detail/visit_weights.hpp"
#include "src/models/qwen/state.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tools/superroc-quant/sha256.hpp"

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'Q', 'L', 'A', 'B', 'T', 'A', 'P', 'E'};
constexpr std::uint32_t kVersion = 1;

struct DocWindow {
  std::string path;
  std::vector<std::uint32_t> tokens;
};

struct ScoredPos {
  std::uint32_t label = 0;
  float label_logprob = 0.0F;
  float lse = 0.0F;
  std::vector<std::uint32_t> top_ids;
  std::vector<float> top_logits;
};

struct DocTape {
  std::string path;
  std::vector<std::uint32_t> tokens;
  std::vector<ScoredPos> scored;
};

void WriteU32(std::ofstream& o, std::uint32_t v) {
  o.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void WriteU64(std::ofstream& o, std::uint64_t v) {
  o.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void WriteF32(std::ofstream& o, float v) {
  o.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
bool ReadU32(std::ifstream& in, std::uint32_t& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
bool ReadU64(std::ifstream& in, std::uint64_t& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
bool ReadF32(std::ifstream& in, float& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

std::string Trim(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' ||
                          s[a] == '\n'))
    ++a;
  std::size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' ||
                   s[b - 1] == '\n'))
    --b;
  return s.substr(a, b - a);
}

float ComputeLse(const float* logits, std::size_t n) {
  float m = logits[0];
  for (std::size_t i = 1; i < n; ++i) m = std::max(m, logits[i]);
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    s += std::exp(static_cast<double>(logits[i] - m));
  return static_cast<float>(static_cast<double>(m) + std::log(s));
}

void TopK(const float* logits, std::size_t n, std::size_t k,
          std::vector<std::uint32_t>& idx, std::vector<std::uint32_t>& out_ids,
          std::vector<float>& out_logits) {
  idx.resize(n);
  std::iota(idx.begin(), idx.end(), 0u);
  if (k >= n) {
    std::sort(idx.begin(), idx.end(),
              [&](std::uint32_t a, std::uint32_t b) {
                return logits[a] > logits[b];
              });
  } else {
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                     [&](std::uint32_t a, std::uint32_t b) {
                       return logits[a] > logits[b];
                     });
    std::sort(idx.begin(), idx.begin() + k,
              [&](std::uint32_t a, std::uint32_t b) {
                return logits[a] > logits[b];
              });
  }
  out_ids.resize(k);
  out_logits.resize(k);
  for (std::size_t i = 0; i < k; ++i) {
    out_ids[i] = idx[i];
    out_logits[i] = logits[idx[i]];
  }
}

std::string FileSha256(const std::string& path, std::uint64_t* bytes_out) {
  return superroc::quant_tool::Sha256File(path, bytes_out);
}

std::string VocabHash(superroc::tokenization::QwenTokenizer& tok) {
  superroc::quant_tool::Sha256 h;
  std::size_t n = tok.GetVocabSize();
  for (std::size_t i = 0; i < n; ++i) {
    std::string s = tok.DecodeTokenCopy(static_cast<std::uint32_t>(i));
    std::uint32_t L = static_cast<std::uint32_t>(s.size());
    h.Update(&L, sizeof(L));
    if (!s.empty()) h.Update(s.data(), s.size());
  }
  return h.Hex();
}

std::string IdsHash(const std::vector<DocWindow>& docs) {
  superroc::quant_tool::Sha256 h;
  for (const auto& d : docs) {
    for (std::uint32_t t : d.tokens) h.Update(&t, sizeof(t));
  }
  return h.Hex();
}

bool DecodeWeightsToF32(
    superroc::models::QwenModelWeights& w,
    const superroc::core::GgufReader& reader,
    std::vector<std::vector<float>>& owned, std::string* err) {
  std::unordered_map<const void*, const superroc::core::GgufTensorInfo*> by_ptr;
  for (const auto& t : reader.GetTensors()) {
    if (t.data != nullptr) by_ptr[t.data] = &t;
  }
  owned.reserve(400);
  bool ok = true;
  std::string msg;
  auto one = [&](superroc::models::QwenTensorRef& ref,
                 std::size_t /*group*/) -> bool {
    if (!ok) return false;
    if (ref.empty()) return true;
    const superroc::core::GgufTensorInfo* info = nullptr;
    auto it = by_ptr.find(ref.data);
    if (it != by_ptr.end()) info = it->second;
    std::uint64_t ne0 = 0;
    std::size_t ndims = 0;
    if (info != nullptr) {
      if (!info->dimensions.empty()) ne0 = info->dimensions[0];
      int last = -1;
      for (std::size_t i = 0; i < info->dimensions.size(); ++i)
        if (info->dimensions[i] > 1) last = static_cast<int>(i);
      ndims = last >= 0 ? static_cast<std::size_t>(last + 1) : 0;
      if (info->dimensions.size() == 1) ndims = 1;
    } else {
      // No header entry (can happen for a tied head sharing storage):
      // treat element count as one row.
      ne0 = ref.num_elements;
      ndims = 1;
    }
    const bool is2d = (ndims >= 2);
    if (ref.type == superroc::core::GgmlType::kF32) {
      if (!is2d) return true;
      std::vector<float> buf(ref.num_elements);
      std::memcpy(buf.data(), ref.data, ref.num_elements * sizeof(float));
      owned.push_back(std::move(buf));
      ref.data = owned.back().data();
      ref.available_bytes = ref.num_elements * sizeof(float);
      return true;
    }
    if (ne0 == 0 || ref.num_elements % ne0 != 0) {
      msg = "decode: bad row length";
      ok = false;
      return false;
    }
    const std::size_t nrows = ref.num_elements / static_cast<std::size_t>(ne0);
    std::vector<float> buf(ref.num_elements);
    if (ref.type == superroc::core::GgmlType::kF16 ||
        ref.type == superroc::core::GgmlType::kBF16) {
      superroc::quant::Dequantize(ref.type, ref.data, buf.data(),
                                  ref.num_elements);
    } else {
      const std::size_t row_bytes =
          superroc::quant::QuantizedRowBytes(ref.type, ne0);
      if (row_bytes == 0) {
        msg = "decode: unsupported quantized type";
        ok = false;
        return false;
      }
      const auto* base = static_cast<const std::uint8_t*>(ref.data);
      for (std::size_t r = 0; r < nrows; ++r) {
        const void* src = base + r * row_bytes;
        float* dst = buf.data() + r * ne0;
        superroc::quant::Dequantize(ref.type, src, dst, ne0);
      }
    }
    owned.push_back(std::move(buf));
    ref.data = owned.back().data();
    ref.type = superroc::core::GgmlType::kF32;
    ref.available_bytes = ref.num_elements * sizeof(float);
    return true;
  };
  const bool visited = superroc::hip::VisitWeights(w, one);
  if (!visited || !ok) {
    if (err != nullptr) *err = msg.empty() ? "visit failed" : msg;
    return false;
  }
  return true;
}

struct LoadedModel {
  std::unique_ptr<superroc::core::GgufReader> reader;
  superroc::models::QwenModelWeights weights;
  std::unique_ptr<superroc::tokenization::QwenTokenizer> tok;
  std::vector<std::vector<float>> owned;
  superroc::core::ModelConfig config;
  std::string vocab_hash;
};

bool LoadModel(const std::string& path, LoadedModel& out, std::string* err) {
  auto reader = superroc::core::GgufReader::OpenFile(path);
  if (reader == nullptr) {
    if (err) *err = "cannot open gguf " + path;
    return false;
  }
  std::string e;
  auto weights_opt =
      superroc::models::QwenModelWeights::LoadFromGguf(*reader, &e);
  if (!weights_opt.has_value()) {
    if (err) *err = "load weights failed: " + e;
    return false;
  }
  auto tok =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &e);
  if (tok == nullptr) {
    if (err) *err = "load tokenizer failed: " + e;
    return false;
  }
  out.reader = std::move(reader);
  out.weights = std::move(*weights_opt);
  out.tok = std::move(tok);
  out.config = out.weights.config;
  if (!DecodeWeightsToF32(out.weights, *out.reader, out.owned, err))
    return false;
  out.vocab_hash = VocabHash(*out.tok);
  return true;
}

int CmdTape(const std::string& model_path, const std::string& list_path,
            const std::string& out_path, std::uint32_t window,
            std::uint32_t score_from, std::uint32_t topk) {
  if (score_from >= window || window < 2) {
    std::cerr << "bad window/score-from\n";
    return 2;
  }
  LoadedModel m;
  std::string err;
  if (!LoadModel(model_path, m, &err)) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  std::ifstream lf(list_path);
  if (!lf) {
    std::cerr << "cannot open list " << list_path << "\n";
    return 2;
  }
  std::vector<std::string> files;
  std::string line;
  while (std::getline(lf, line)) {
    std::string t = Trim(line);
    if (!t.empty()) files.push_back(t);
  }
  std::vector<DocWindow> docs;
  docs.reserve(files.size());
  std::vector<std::string> skipped;
  for (const auto& f : files) {
    std::ifstream in(f, std::ios::binary);
    if (!in) {
      skipped.push_back(f);
      continue;
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (text.empty()) {
      skipped.push_back(f);
      continue;
    }
    std::vector<std::uint32_t> ids = m.tok->Encode(text);
    if (ids.size() < window) {
      skipped.push_back(f);
      continue;
    }
    ids.resize(window);
    docs.push_back({f, std::move(ids)});
  }
  for (const auto& s : skipped) std::cout << "skip " << s << "\n";
  if (docs.empty()) {
    std::cerr << "no documents kept\n";
    return 2;
  }
  std::uint64_t bytes = 0;
  const std::string model_sha = FileSha256(model_path, &bytes);
  const std::string ids_hash = IdsHash(docs);
  const std::uint32_t vocab_size =
      static_cast<std::uint32_t>(m.tok->GetVocabSize());
  const std::size_t per_doc_scored =
      static_cast<std::size_t>(window - 1 - score_from);
  std::vector<DocTape> tapes(docs.size());
  const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic)
  for (std::size_t di = 0; di < docs.size(); ++di) {
    const DocWindow& dw = docs[di];
    superroc::models::QwenKvCache kv(
        m.config.FullAttentionLayerCount(), m.config.num_key_value_heads, 512,
        m.config.head_dim);
    superroc::models::QwenSsmCache ssm(
        m.config.num_layers, m.config.SsmQkvSize(), m.config.ssm_conv_kernel,
        m.config.ssm_time_step_rank, m.config.ssm_state_size,
        m.config.SsmValueSize());
    superroc::models::QwenScratchArena arena(m.config);
    kv.Reset();
    ssm.Reset();
    DocTape dt;
    dt.path = dw.path;
    dt.tokens = dw.tokens;
    dt.scored.reserve(per_doc_scored);
    std::vector<std::uint32_t> idx;
    std::vector<std::uint32_t> tids;
    std::vector<float> tlog;
    for (std::uint32_t pos = 0; pos < window; ++pos) {
      superroc::models::ForwardModel(dw.tokens[pos], pos, m.weights, kv, ssm,
                                     arena, arena.logits);
      if (pos < score_from || pos + 1 >= window) continue;
      const float* lg = arena.logits.data();
      const std::size_t V = arena.logits.size();
      const float lse = ComputeLse(lg, V);
      const std::uint32_t label = dw.tokens[pos + 1];
      const float ll = lg[label] - lse;
      TopK(lg, V, topk, idx, tids, tlog);
      ScoredPos sp;
      sp.label = label;
      sp.label_logprob = ll;
      sp.lse = lse;
      sp.top_ids = tids;
      sp.top_logits = tlog;
      dt.scored.push_back(std::move(sp));
    }
    tapes[di] = std::move(dt);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs =
      std::chrono::duration<double>(t1 - t0).count();
  std::ofstream o(out_path, std::ios::binary | std::ios::trunc);
  if (!o) {
    std::cerr << "cannot open out " << out_path << "\n";
    return 2;
  }
  o.write(kMagic, 8);
  WriteU32(o, kVersion);
  WriteU32(o, window);
  WriteU32(o, score_from);
  WriteU32(o, topk);
  WriteU32(o, vocab_size);
  WriteU32(o, static_cast<std::uint32_t>(tapes.size()));
  WriteU64(o, static_cast<std::uint64_t>(tapes.size() * per_doc_scored));
  char ms[64] = {0};
  char ih[64] = {0};
  char vh[64] = {0};
  std::memcpy(ms, model_sha.c_str(), std::min<std::size_t>(64, model_sha.size()));
  std::memcpy(ih, ids_hash.c_str(), std::min<std::size_t>(64, ids_hash.size()));
  std::memcpy(vh, m.vocab_hash.c_str(),
              std::min<std::size_t>(64, m.vocab_hash.size()));
  o.write(ms, 64);
  o.write(ih, 64);
  o.write(vh, 64);
  for (const auto& dt : tapes) {
    WriteU32(o, static_cast<std::uint32_t>(dt.path.size()));
    o.write(dt.path.data(), static_cast<std::streamsize>(dt.path.size()));
    WriteU32(o, static_cast<std::uint32_t>(dt.tokens.size()));
    WriteU32(o, static_cast<std::uint32_t>(dt.scored.size()));
    for (std::uint32_t t : dt.tokens) WriteU32(o, t);
    for (const auto& sp : dt.scored) {
      WriteU32(o, sp.label);
      WriteF32(o, sp.label_logprob);
      WriteF32(o, sp.lse);
      for (std::uint32_t id : sp.top_ids) WriteU32(o, id);
      for (float v : sp.top_logits) WriteF32(o, v);
    }
  }
  o.close();
  std::cout << "tape docs=" << tapes.size()
            << " positions=" << (tapes.size() * per_doc_scored)
            << " seconds=" << secs << "\n";
  return 0;
}

int CmdScore(const std::string& model_path, const std::string& tape_path,
             const std::string& out_path) {
  std::ifstream in(tape_path, std::ios::binary);
  if (!in) {
    std::cerr << "cannot open tape " << tape_path << "\n";
    return 2;
  }
  char magic[8];
  if (!in.read(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) {
    std::cerr << "bad tape magic\n";
    return 2;
  }
  std::uint32_t version = 0, window = 0, score_from = 0, topk = 0;
  std::uint32_t vocab_size = 0, num_docs = 0;
  std::uint64_t total_pos = 0;
  if (!ReadU32(in, version) || !ReadU32(in, window) ||
      !ReadU32(in, score_from) || !ReadU32(in, topk) ||
      !ReadU32(in, vocab_size) || !ReadU32(in, num_docs) ||
      !ReadU64(in, total_pos)) {
    std::cerr << "bad tape header\n";
    return 2;
  }
  char ms[64], ih[64], vh[64];
  if (!in.read(ms, 64) || !in.read(ih, 64) || !in.read(vh, 64)) {
    std::cerr << "bad tape hashes\n";
    return 2;
  }
  std::string ref_model_sha(ms, 64), ref_ids_hash(ih, 64),
      ref_vocab_hash(vh, 64);
  // Trim trailing zeros.
  auto trim0 = [](std::string s) {
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
  };
  ref_model_sha = trim0(ref_model_sha);
  ref_ids_hash = trim0(ref_ids_hash);
  ref_vocab_hash = trim0(ref_vocab_hash);
  std::vector<DocTape> docs;
  docs.reserve(num_docs);
  for (std::uint32_t d = 0; d < num_docs; ++d) {
    std::uint32_t plen = 0, ntok = 0, nsc = 0;
    if (!ReadU32(in, plen)) {
      std::cerr << "bad tape doc\n";
      return 2;
    }
    std::string path(plen, '\0');
    if (!in.read(path.data(), plen)) {
      std::cerr << "bad tape path\n";
      return 2;
    }
    if (!ReadU32(in, ntok) || !ReadU32(in, nsc)) {
      std::cerr << "bad tape counts\n";
      return 2;
    }
    DocTape dt;
    dt.path = std::move(path);
    dt.tokens.resize(ntok);
    for (std::uint32_t i = 0; i < ntok; ++i)
      if (!ReadU32(in, dt.tokens[i])) {
        std::cerr << "bad tape tokens\n";
        return 2;
      }
    dt.scored.resize(nsc);
    for (std::uint32_t i = 0; i < nsc; ++i) {
      ScoredPos sp;
      sp.top_ids.resize(topk);
      sp.top_logits.resize(topk);
      if (!ReadU32(in, sp.label) || !ReadF32(in, sp.label_logprob) ||
          !ReadF32(in, sp.lse)) {
        std::cerr << "bad tape pos\n";
        return 2;
      }
      for (std::uint32_t j = 0; j < topk; ++j)
        if (!ReadU32(in, sp.top_ids[j])) {
          std::cerr << "bad tape topids\n";
          return 2;
        }
      for (std::uint32_t j = 0; j < topk; ++j)
        if (!ReadF32(in, sp.top_logits[j])) {
          std::cerr << "bad tape toplogits\n";
          return 2;
        }
      dt.scored[i] = std::move(sp);
    }
    docs.push_back(std::move(dt));
  }
  // Verify ids hash from stored tokens.
  {
    std::vector<DocWindow> dw;
    dw.reserve(docs.size());
    for (const auto& d : docs) dw.push_back({d.path, d.tokens});
    const std::string got = IdsHash(dw);
    if (got != ref_ids_hash) {
      std::cerr << "tape ids hash mismatch\n";
      return 2;
    }
  }
  LoadedModel m;
  std::string err;
  if (!LoadModel(model_path, m, &err)) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  const std::uint32_t my_vocab =
      static_cast<std::uint32_t>(m.tok->GetVocabSize());
  if (my_vocab != vocab_size || m.vocab_hash != ref_vocab_hash) {
    std::cerr << "tokenizer/vocabulary mismatch: tape vocab=" << vocab_size
              << " model vocab=" << my_vocab << "\n";
    return 2;
  }
  std::uint64_t mbytes = 0;
  const std::string model_sha = FileSha256(model_path, &mbytes);
  const std::size_t nd = docs.size();
  std::vector<double> doc_nll_ref(nd, 0.0), doc_nll_mod(nd, 0.0);
  std::vector<double> doc_kl(nd, 0.0), doc_agree(nd, 0.0);
  std::vector<double> doc_rms_sum(nd, 0.0);
  std::vector<std::size_t> doc_pos(nd, 0);
  std::vector<double> all_kl;
  all_kl.reserve(total_pos);
  double sum_nll_ref = 0.0, sum_nll_mod = 0.0, sum_kl = 0.0;
  double sum_sq_dp = 0.0;
  std::size_t sum_agree = 0;
  std::size_t sum_pos = 0;
  const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel
  {
    std::vector<double> local_kl;
    local_kl.reserve(256);
    double l_nll_ref = 0.0, l_nll_mod = 0.0, l_kl = 0.0, l_sq = 0.0;
    std::size_t l_agree = 0, l_pos = 0;
#pragma omp for schedule(dynamic)
    for (std::size_t di = 0; di < nd; ++di) {
      const DocTape& dt = docs[di];
      superroc::models::QwenKvCache kv(
          m.config.FullAttentionLayerCount(), m.config.num_key_value_heads,
          512, m.config.head_dim);
      superroc::models::QwenSsmCache ssm(
          m.config.num_layers, m.config.SsmQkvSize(), m.config.ssm_conv_kernel,
          m.config.ssm_time_step_rank, m.config.ssm_state_size,
          m.config.SsmValueSize());
      superroc::models::QwenScratchArena arena(m.config);
      kv.Reset();
      ssm.Reset();
      double d_nll_ref = 0.0, d_nll_mod = 0.0, d_kl = 0.0, d_sq = 0.0;
      std::size_t d_agree = 0;
      const std::size_t W = dt.tokens.size();
      std::size_t si = 0;
      for (std::uint32_t pos = 0; pos < W; ++pos) {
        superroc::models::ForwardModel(dt.tokens[pos], pos, m.weights, kv,
                                       ssm, arena, arena.logits);
        if (pos < score_from || pos + 1 >= W) continue;
        const ScoredPos& ref = dt.scored[si++];
        const float* lg = arena.logits.data();
        const std::size_t V = arena.logits.size();
        const float lse_m = ComputeLse(lg, V);
        const float ll_m = lg[ref.label] - lse_m;
        const double p_ref_label = std::exp(static_cast<double>(ref.label_logprob));
        const double p_mod_label = std::exp(static_cast<double>(ll_m));
        const double dp = p_ref_label - p_mod_label;
        d_sq += dp * dp;
        d_nll_ref += -static_cast<double>(ref.label_logprob);
        d_nll_mod += -static_cast<double>(ll_m);
        // Model top-1.
        std::uint32_t top1_m = 0;
        float best = lg[0];
        for (std::size_t i = 1; i < V; ++i)
          if (lg[i] > best) {
            best = lg[i];
            top1_m = static_cast<std::uint32_t>(i);
          }
        if (top1_m == ref.top_ids[0]) ++d_agree;
        // KL over ref top-k plus tail bucket.
        double sum_p_ref = 0.0, sum_p_mod = 0.0;
        std::vector<double> pr(topk), pm(topk);
        for (std::uint32_t j = 0; j < topk; ++j) {
          const double lgr = static_cast<double>(ref.top_logits[j]);
          const double lse_r = static_cast<double>(ref.lse);
          const double prj = std::exp(lgr - lse_r);
          const double lgm = static_cast<double>(lg[ref.top_ids[j]]);
          const double pmj = std::exp(lgm - static_cast<double>(lse_m));
          pr[j] = prj;
          pm[j] = pmj;
          sum_p_ref += prj;
          sum_p_mod += pmj;
        }
        double kl = 0.0;
        for (std::uint32_t j = 0; j < topk; ++j) {
          if (pr[j] <= 0.0) continue;
          if (pm[j] <= 0.0) pm[j] = 1e-45;
          kl += pr[j] * (std::log(pr[j]) - std::log(pm[j]));
        }
        const double tail_r = 1.0 - sum_p_ref;
        const double tail_m = 1.0 - sum_p_mod;
        if (tail_r > 0.0) {
          const double tm = tail_m > 0.0 ? tail_m : 1e-45;
          kl += tail_r * (std::log(tail_r) - std::log(tm));
        }
        d_kl += kl;
        local_kl.push_back(kl);
      }
      doc_nll_ref[di] = d_nll_ref;
      doc_nll_mod[di] = d_nll_mod;
      doc_kl[di] = d_kl;
      doc_agree[di] = static_cast<double>(d_agree);
      doc_rms_sum[di] = d_sq;
      doc_pos[di] = dt.scored.size();
      l_nll_ref += d_nll_ref;
      l_nll_mod += d_nll_mod;
      l_kl += d_kl;
      l_sq += d_sq;
      l_agree += d_agree;
      l_pos += dt.scored.size();
#pragma omp critical
      {
        sum_nll_ref += 0.0;  // aggregated below from per-doc arrays
      }
    }
#pragma omp critical
    {
      sum_kl += l_kl;
      sum_nll_ref += l_nll_ref;
      sum_nll_mod += l_nll_mod;
      sum_sq_dp += l_sq;
      sum_agree += l_agree;
      sum_pos += l_pos;
      all_kl.insert(all_kl.end(), local_kl.begin(), local_kl.end());
    }
  }
  // Recompute sums from per-doc arrays for exactness under threads.
  sum_nll_ref = 0.0;
  sum_nll_mod = 0.0;
  sum_kl = 0.0;
  sum_sq_dp = 0.0;
  sum_agree = 0;
  sum_pos = 0;
  for (std::size_t i = 0; i < nd; ++i) {
    sum_nll_ref += doc_nll_ref[i];
    sum_nll_mod += doc_nll_mod[i];
    sum_kl += doc_kl[i];
    sum_sq_dp += doc_rms_sum[i];
    sum_agree += static_cast<std::size_t>(doc_agree[i]);
    sum_pos += doc_pos[i];
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs = std::chrono::duration<double>(t1 - t0).count();
  const double mean_nll_ref = sum_pos ? sum_nll_ref / sum_pos : 0.0;
  const double mean_nll_mod = sum_pos ? sum_nll_mod / sum_pos : 0.0;
  const double ppl_ref = std::exp(mean_nll_ref);
  const double ppl_mod = std::exp(mean_nll_mod);
  const double kl_mean = sum_pos ? sum_kl / sum_pos : 0.0;
  std::sort(all_kl.begin(), all_kl.end());
  double kl_p999 = 0.0;
  if (!all_kl.empty()) {
    const double rank = 0.999 * static_cast<double>(all_kl.size());
    std::size_t idx = static_cast<std::size_t>(std::ceil(rank)) - 1;
    if (idx >= all_kl.size()) idx = all_kl.size() - 1;
    kl_p999 = all_kl[idx];
  }
  const double top1 = sum_pos ? static_cast<double>(sum_agree) / sum_pos : 0.0;
  // Bootstrap over documents: 2000 resamples, fixed seed.
  double low95 = top1;
  {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<std::size_t> dist(0, nd > 0 ? nd - 1 : 0);
    std::vector<double> boots;
    boots.reserve(2000);
    for (int b = 0; b < 2000; ++b) {
      double a = 0.0;
      std::size_t p = 0;
      for (std::size_t k = 0; k < nd; ++k) {
        const std::size_t j = dist(rng);
        a += doc_agree[j];
        p += doc_pos[j];
      }
      boots.push_back(p ? a / p : 0.0);
    }
    std::sort(boots.begin(), boots.end());
    low95 = boots[static_cast<std::size_t>(0.05 * 2000)];
  }
  const double rms_dp = sum_pos ? std::sqrt(sum_sq_dp / sum_pos) : 0.0;
  const double ppl_ratio = ppl_ref != 0.0 ? ppl_mod / ppl_ref : 0.0;
  std::ofstream o(out_path);
  if (!o) {
    std::cerr << "cannot open out " << out_path << "\n";
    return 2;
  }
  o << "{\n";
  o << "  \"model\": \"" << model_path << "\",\n";
  o << "  \"sha256\": \"" << model_sha << "\",\n";
  o << "  \"positions\": " << sum_pos << ",\n";
  o << "  \"documents\": " << nd << ",\n";
  o << "  \"ppl_ref\": " << ppl_ref << ",\n";
  o << "  \"ppl_model\": " << ppl_mod << ",\n";
  o << "  \"ppl_ratio\": " << ppl_ratio << ",\n";
  o << "  \"kl\": \"top" << topk << "+tail\",\n";
  o << "  \"kl_mean\": " << kl_mean << ",\n";
  o << "  \"kl_p999\": " << kl_p999 << ",\n";
  o << "  \"top1_agree\": " << top1 << ",\n";
  o << "  \"top1_agree_low95\": " << low95 << ",\n";
  o << "  \"rms_dp_label\": " << rms_dp << ",\n";
  o << "  \"seconds\": " << secs << ",\n";
  o << "  \"per_document\": [\n";
  for (std::size_t i = 0; i < nd; ++i) {
    const double p = doc_pos[i] ? 1.0 : 0.0;
    const double mnr = doc_pos[i] ? doc_nll_ref[i] / doc_pos[i] : 0.0;
    const double mnm = doc_pos[i] ? doc_nll_mod[i] / doc_pos[i] : 0.0;
    o << "    {\"doc\": \"" << docs[i].path << "\", \"positions\": "
      << doc_pos[i] << ", \"ppl_ref\": " << std::exp(mnr)
      << ", \"ppl_model\": " << std::exp(mnm) << ", \"kl_mean\": "
      << (doc_pos[i] ? doc_kl[i] / doc_pos[i] : 0.0) << ", \"top1_agree\": "
      << (doc_pos[i] ? doc_agree[i] / doc_pos[i] : 0.0) << "}";
    if (i + 1 < nd) o << ",";
    o << "\n";
    (void)p;
  }
  o << "  ]\n}\n";
  o.close();
  std::cout << "score positions=" << sum_pos << " kl_mean=" << kl_mean
            << " top1=" << top1 << " seconds=" << secs << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: qlab_cpu tape MODEL LIST OUT.tape [--window N] "
                 "[--score-from N] [--topk N]\n"
                 "       qlab_cpu score MODEL REF.tape OUT.json\n";
    return 2;
  }
  const std::string cmd = argv[1];
  if (cmd == "tape") {
    if (argc < 5) {
      std::cerr << "usage: qlab_cpu tape MODEL LIST OUT.tape\n";
      return 2;
    }
    std::uint32_t window = 256, score_from = 64, topk = 256;
    for (int i = 5; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--window" && i + 1 < argc)
        window = static_cast<std::uint32_t>(std::atoi(argv[++i]));
      else if (a == "--score-from" && i + 1 < argc)
        score_from = static_cast<std::uint32_t>(std::atoi(argv[++i]));
      else if (a == "--topk" && i + 1 < argc)
        topk = static_cast<std::uint32_t>(std::atoi(argv[++i]));
      else {
        std::cerr << "unknown option " << a << "\n";
        return 2;
      }
    }
    return CmdTape(argv[2], argv[3], argv[4], window, score_from, topk);
  }
  if (cmd == "score") {
    if (argc != 5) {
      std::cerr << "usage: qlab_cpu score MODEL REF.tape OUT.json\n";
      return 2;
    }
    return CmdScore(argv[2], argv[3], argv[4]);
  }
  std::cerr << "unknown command " << cmd << "\n";
  return 2;
}

