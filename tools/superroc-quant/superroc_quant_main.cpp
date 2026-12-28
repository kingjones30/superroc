// superroc-quant v0.9 — superroc's own GGUF quantizer (product track, stages 0+1,
// Exact/anchored tensor rules, --protect, fork head flags, census,
// --manifest; persistent pool + chunk tasks across tensors,
// streaming header-first writer, side-stream hashing (SHA-NI where the CPU
// has it), instant --dry-run; failure-proof output (partial file
// + fsync + rename, exit 2 on every handled failure, no hangs), exact F32
// widenings, lossy float overrides rejected, census MXFP4-family sizes).
//
// v0.9: one publish sequence for the
// model AND its manifest (model partial -> fsync; manifest partial -> fsync;
// rename model; rename manifest; fsync the directories), one writer per
// output (a flock-held <out>.gq-lock claim; unique <out>.partial.<pid>), a
// worker-failure test path that is compiled ONLY into the test target
// (SUPERROC_QUANT_TEST_HOOKS), an RAII joiner for the hash threads, and the
// corrected pool.hpp comment.
//
// v0.9.1: the per-output <out>.gq-lock claim file is REMOVED when
// the run ends -- after success and after every handled failure -- so a build
// of seven variants leaves no stray lock beside the output, and a failed run
// leaves nothing at all. OutputClaim::Acquire proves the fd it locked is still
// the file the path names (fstat vs stat, dev+ino) and retries on a fresh file
// if a previous owner unlinked it; the destructor unlinks the path while it
// still holds the lock, then closes. See the OutputClaim comment. The tool
// version string is now "superroc-quant 0.9.1".
//
// Makes the same GGUF files the fork's llama-quantize makes for the seven ROC
// recipes (ftypes 100..106), byte for byte (except the added `superroc.quant.*` KV
// keys). See the quantizer design docs.
//
// Usage:
//   superroc-quant [options] in.gguf out.gguf <RECIPE> [nthreads]
//     RECIPE in {ROCmFP4, LEAN, COHERENT, FAST, FAST_COHERENT, STRIX,
//                STRIX_LEAN}  (+ *_EVEN alias -> --pure)
//   superroc-quant census <file.gguf> [--json]
//   --allow-requantize  requantize already-quantized tensors
//   --pure              no k-quant mixtures, all tensors to default type
//   --tensor-type RULE=qtype   override (repeatable; RULE is =exact, ^prefix,
//                       suffix$, glob with *, or plain substring)
//   --tensor-type-trace print the rule (or recipe) each tensor's type came from
//   --protect FILE      RULE TYPE lines applied before --tensor-type (repeatable)
//   --protect-allow-unmatched  warn instead of failing on protect rules that
//                       match zero tensors
//   --output-tensor-type TYPE  fork-compatible: type for output.weight
//   --token-embedding-type TYPE  fork-compatible: type for token_embd.weight
//   --manifest out.json write the receipt JSON (inputs/output sha256, rules,
//                       per-family table, wall time)
//   --provenance KEY=VALUE  user provenance: stored as string metadata
//                       superroc.quant.<KEY> (repeatable, command-line order;
//                       exit 2 on a bad/duplicate/colliding key or value) and
//                       listed in the manifest under "provenance"
//   --sampling KEY=NUMBER  what the maker recommends for replies: temp, top_k,
//                       top_p, min_p, penalty_repeat, penalty_last_n. Stored
//                       as general.sampling.<KEY>, which the server follows
//                       when a request sets nothing. A key that the source
//                       has stays as it is (repeatable; exit 2 on a bad or
//                       duplicate key or a number out of range)
//   --dry-run           print sizes without writing (sizes only: no encode,
//                       no reads past the headers; the table is identical to
//                       a real run's)
//   --input-part PART   in.gguf is still being downloaded to PART: read each
//                       tensor when it is there. Standard input carries one
//                       line per step with the bytes that are in PART without
//                       a gap, and "ok" when the file is whole and checked
//                       (arriving.hpp). Needs --input-sha256 or --no-manifest
//   --time              print per-stage seconds to stderr (header read, input
//                       hash, encode wall/cpu/max-tensor, output write)
//   verify-manifest OUT.gguf [MANIFEST]  recompute the output sha256/size
//                       and compare with the manifest; check every
//                       superroc.quant.* key the manifest lists is in the
//                       header with the same value (exit 0/4, one line per
//                       mismatch; default MANIFEST is OUT.manifest.json)
//   --lora FILE         merge a low-rank adapter GGUF into the float rows
//                       before encoding (the delta is added in f32)
//   --lora-scale S      adapter merge scale (default 1.0; the per-tensor
//                       factor is S * adapter.lora_alpha / rank when the
//                       adapter carries an alpha value, else S)

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sys/file.h>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <sstream>
#include <algorithm>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "arriving.hpp"
#include "census.hpp"
#include "g4_encode.hpp"
#include "gguf.hpp"
#include "pool.hpp"
#include "recipe.hpp"
#include "rocmfp4_encode.hpp"
#include "rules.hpp"
#include "sha256.hpp"
#include "steps2_encode.hpp"
#include "toml.hpp"
#include "vendored_quantize.hpp"
#include "src/core/env.hpp"

namespace gqt = superroc::quant_tool;
using gqt::Type;
using gqt::Recipe;

// v0.5: the accepted --tensor-type values live in rules.hpp's TypeNameTable
// (same table; shared with the CTest suite).
static const std::map<std::string, Type>& TypeNames() {
  return gqt::TypeNameTable();
}
static const std::map<std::string, Recipe>& RecipeNames() {
  static const std::map<std::string, Recipe> m = {
      {"ROCmFP4", Recipe::kRocmFp4}, {"LEAN", Recipe::kLean},
      {"COHERENT", Recipe::kCoherent}, {"FAST", Recipe::kFast},
      {"FAST_COHERENT", Recipe::kFastCoherent}, {"STRIX", Recipe::kStrix},
      {"STRIX_LEAN", Recipe::kStrixLean},
      // EVEN recipes = base recipe + --pure (fork quantize.cpp sets params.pure
      // for Q4_0_ROCMFP4_EVEN / Q4_0_ROCMFP4_FAST_EVEN).
      {"ROCmFP4_EVEN", Recipe::kRocmFp4}, {"FAST_EVEN", Recipe::kFast},
      // superroc-native G4 (split-scale-plane) recipes.
      {"G4_STRIX", Recipe::kG4Strix}, {"G4_STRIX_LEAN", Recipe::kG4StrixLean},
  };
  return m;
}
static const std::map<std::string, Recipe>& PureRecipes() {
  static const std::map<std::string, Recipe> m = {
      {"ROCmFP4_EVEN", Recipe::kRocmFp4}, {"FAST_EVEN", Recipe::kFast},
  };
  return m;
}

inline float Bf16ToF32(std::uint16_t h) {
  std::uint32_t u = (std::uint32_t)h << 16;
  float f; std::memcpy(&f, &u, 4); return f;
}
// f32 -> BF16 with round-to-nearest-even on the dropped low bits. Only used
// to re-encode a merged tensor whose destination type is BF16 itself.
inline std::uint16_t F32ToBf16(float f) {
  std::uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

// v0.5: SHA-256 lives in sha256.hpp (one-shot gqt::Sha256Hex, same bytes in ->
// same hex out, plus the streaming form --manifest uses for 100 GB inputs).
inline std::string Sha256Hex(const std::vector<std::uint8_t>& data) {
  return gqt::Sha256Hex(data);
}

// imatrix store: tensor name (base, no .in_sum2/.counts) -> per-column weights.
using ImatrixMap = std::unordered_map<std::string, std::vector<float>>;

// Load a fork imatrix GGUF, replicating the fork's load_imatrix (quantize.cpp)
// exactly: tensors `<name>.in_sum2` (sums of squared activations) and
// `<name>.counts`; value[j*ne0+i] = sums / count (or 1.0 when count <= 0). The
// per-tensor length must be ne[0]*ne[2] to be used on a quantized tensor.
static ImatrixMap LoadImatrix(const std::string& path, std::string* sha_out) {
  // Reuse the full GGUF loader (throws if not a GGUF).
  gqt::GgufFile f = gqt::LoadGguf(path);
  // v0.6: hash the bytes the loader already read (f.whole is the exact file
  // image) instead of a second full-file pass; same bytes in, same hex out.
  if (sha_out) *sha_out = gqt::Sha256Hex(f.whole);
  // Collect in_sum2/counts pairs.
  std::map<std::string, std::pair<const gqt::GgufTensor*, const gqt::GgufTensor*>> pairs;
  for (auto& t : f.tensors) {
    std::string nm = t.name;
    const std::string suff_sum{".in_sum2"}, suff_cnt{".counts"};
    if (nm.size() > suff_sum.size() &&
        nm.compare(nm.size() - suff_sum.size(), suff_sum.size(), suff_sum) == 0) {
      nm.resize(nm.size() - suff_sum.size());
      pairs[nm].first = &t;
    } else if (nm.size() > suff_cnt.size() &&
               nm.compare(nm.size() - suff_cnt.size(), suff_cnt.size(), suff_cnt) == 0) {
      nm.resize(nm.size() - suff_cnt.size());
      pairs[nm].second = &t;
    }
  }
  ImatrixMap out;
  for (auto& [name, sc] : pairs) {
    const gqt::GgufTensor* sums = sc.first;
    const gqt::GgufTensor* counts = sc.second;
    if (!sums || !counts)
      throw std::runtime_error("imatrix: mismatched sums/counts for " + name);
    const std::uint64_t ne0 = sums->dims[0];
    const std::uint64_t ne1 = sums->dims.size() > 1 ? sums->dims[1] : 1;
    const std::uint64_t n = ne0 * ne1;
    if (sums->type != (Type)0 || counts->type != (Type)0)  // F32
      throw std::runtime_error("imatrix: " + name + " not F32");
    std::vector<float> e(n);
    const float* sd = (const float*)sums->raw.data();
    const float* cd = (const float*)counts->raw.data();
    for (std::uint64_t j = 0; j < ne1; ++j) {
      const float count = cd[j];
      if (count > 0.0f) {
        for (std::uint64_t i = 0; i < ne0; ++i) e[j * ne0 + i] = sd[j * ne0 + i] / count;
      } else {
        for (std::uint64_t i = 0; i < ne0; ++i) e[j * ne0 + i] = 1.0f;
      }
    }
    // Hardening (fork llama-quant.cpp:1326-1333): the fork throws on any
    // non-finite per-column value after load. Mirror it so a bad imatrix file is
    // rejected identically instead of silently weighting differently.
    for (float v : e) {
      if (!std::isfinite(v))
        throw std::runtime_error("imatrix contains non-finite value for " + name);
    }
    out[name] = std::move(e);
  }
  if (out.empty()) throw std::runtime_error("imatrix: no entries loaded from " + path);
  std::cerr << "imatrix: loaded " << out.size() << " entries from " << path << "\n";
  return out;
}

// ---- low-rank adapter merge (--lora) ----
// An adapter GGUF carries, for each target weight X, a pair of factor tensors
// X.lora_a and X.lora_b. The merged weight is W + delta, computed in f32 on
// the dequantized rows just before encoding:
//   linear (W is (in, out) in GGUF ne order, a is (in, r), b is (r, out)):
//     delta[o][i] = sum_k b[o][k] * a[k][i]
//   expert (W is (in, out, n_expert), a is (in, r, n_expert), b is
//     (r, out, n_expert)): the linear form applied per expert slice e,
//     delta[e][o][i] = sum_k b[e][o][k] * a[e][k][i]
//   embedding (W is (n_embd, n_vocab), a is (r, n_vocab), b is (r, n_embd)):
//     delta[t][d] = sum_k a[t][k] * b[d][k]
// All forms reduce to one row update with a per-row coefficient matrix
// (nrows x r) and a basis matrix (r x ne0): row += factor * sum_k C[row][k] *
// V[k][:]. Linear uses C=b, V=a; embedding uses C=a, V=b transposed. The
// expert form keeps one basis block per slice (vec holds n_expert blocks of
// r x ne0, slice_rows = out rows per slice); the other forms share a single
// block (slice_rows = 0). The per-tensor factor folds in the command-line
// scale and, when the adapter carries adapter.lora_alpha, alpha / rank.
struct LoraDelta {
  std::vector<float> coeff;  // nrows x rank, row-major
  std::vector<float> vec;    // (slice_rows ? n_slices : 1) blocks of rank x ne0
  std::uint64_t rank = 0;
  std::uint64_t slice_rows = 0;  // rows per expert slice; 0 = one shared vec
  float factor = 0.0f;
};

static const gqt::KvValue* FindKvValue(const gqt::GgufFile& f,
                                        const std::string& key) {
  for (auto& [k, v] : f.kv)
    if (k == key) return &v;
  return nullptr;
}
static bool KvStringValue(const gqt::GgufFile& f, const std::string& key,
                          std::string* out) {
  const gqt::KvValue* v = FindKvValue(f, key);
  if (!v || v->type != gqt::ValType::kString) return false;
  *out = v->str;
  return true;
}
static bool KvNumberValue(const gqt::GgufFile& f, const std::string& key,
                          double* out) {
  const gqt::KvValue* v = FindKvValue(f, key);
  if (!v) return false;
  const std::uint8_t* b = v->scalar_bytes.data();
  switch (v->type) {
    case gqt::ValType::kFloat32: {
      if (v->scalar_bytes.size() < 4) return false;
      float x; std::memcpy(&x, b, 4); *out = (double)x; return true;
    }
    case gqt::ValType::kFloat64: {
      if (v->scalar_bytes.size() < 8) return false;
      double x; std::memcpy(&x, b, 8); *out = x; return true;
    }
    case gqt::ValType::kUint32: {
      if (v->scalar_bytes.size() < 4) return false;
      std::uint32_t x; std::memcpy(&x, b, 4); *out = (double)x; return true;
    }
    case gqt::ValType::kInt32: {
      if (v->scalar_bytes.size() < 4) return false;
      std::int32_t x; std::memcpy(&x, b, 4); *out = (double)x; return true;
    }
    case gqt::ValType::kUint64: {
      if (v->scalar_bytes.size() < 8) return false;
      std::uint64_t x; std::memcpy(&x, b, 8); *out = (double)x; return true;
    }
    case gqt::ValType::kInt64: {
      if (v->scalar_bytes.size() < 8) return false;
      std::int64_t x; std::memcpy(&x, b, 8); *out = (double)x; return true;
    }
    default: return false;
  }
}

struct LoraFactors {
  std::vector<float> a, b;
  std::vector<std::uint64_t> a_dims, b_dims;
  bool has_a = false, has_b = false;
};
struct LoraAdapter {
  std::map<std::string, LoraFactors> pairs;  // base tensor name -> factors
  std::string architecture;
  std::string general_type;
  double alpha = 0.0;
  bool has_alpha = false;
};

// Convert one adapter factor tensor to f32. Only F32 and F16 storage is
// accepted; anything else is refused so a mislabeled file cannot be merged
// with silently wrong values.
static std::vector<float> LoraTensorToF32(const gqt::GgufTensor& t) {
  std::vector<float> out;
  if (t.type == (Type)0) {
    out.resize(t.raw.size() / 4);
    if (!out.empty()) std::memcpy(out.data(), t.raw.data(), out.size() * 4);
  } else if (t.type == (Type)1) {
    out.resize(t.raw.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
      std::uint16_t h; std::memcpy(&h, &t.raw[i * 2], 2);
      out[i] = ::GGML_FP16_TO_FP32(h);
    }
  } else {
    throw std::runtime_error("lora: tensor " + t.name + " has type " +
                             gqt::TypeName(t.type) + ", need F32 or F16");
  }
  std::uint64_t nelem = 1;
  for (auto d : t.dims) nelem *= d;
  if (t.dims.empty() || nelem != (std::uint64_t)out.size())
    throw std::runtime_error("lora: shape mismatch for tensor " + t.name);
  for (float v : out)
    if (!std::isfinite(v))
      throw std::runtime_error("lora: non-finite value in tensor " + t.name);
  return out;
}

static LoraAdapter LoadLoraAdapter(const std::string& path,
                                   std::string* sha_out) {
  gqt::GgufFile f = gqt::LoadGguf(path);
  if (sha_out) *sha_out = gqt::Sha256Hex(f.whole);
  LoraAdapter ad;
  KvStringValue(f, "general.architecture", &ad.architecture);
  KvStringValue(f, "general.type", &ad.general_type);
  ad.has_alpha = KvNumberValue(f, "adapter.lora_alpha", &ad.alpha);
  const std::string suff_a{".lora_a"}, suff_b{".lora_b"};
  for (auto& t : f.tensors) {
    bool is_a = t.name.size() > suff_a.size() &&
                t.name.compare(t.name.size() - suff_a.size(), suff_a.size(),
                               suff_a) == 0;
    bool is_b = t.name.size() > suff_b.size() &&
                t.name.compare(t.name.size() - suff_b.size(), suff_b.size(),
                               suff_b) == 0;
    if (!is_a && !is_b) continue;
    const std::string base =
        t.name.substr(0, t.name.size() - suff_a.size());
    LoraFactors& fac = ad.pairs[base];
    bool& seen = is_a ? fac.has_a : fac.has_b;
    if (seen)
      throw std::runtime_error("lora: duplicate factor tensor " + t.name);
    seen = true;
    if (is_a) { fac.a = LoraTensorToF32(t); fac.a_dims = t.dims; }
    else { fac.b = LoraTensorToF32(t); fac.b_dims = t.dims; }
  }
  if (ad.pairs.empty())
    throw std::runtime_error("lora: no factor tensors in " + path);
  for (auto& [base, fac] : ad.pairs)
    if (!fac.has_a || !fac.has_b)
      throw std::runtime_error("lora: unpaired factor tensor for " + base);
  return ad;
}

// The two effective dimensions of a 2-D tensor: trailing size-1 dims are
// dropped (storage may carry them) and a 1-D shape reads as (ne0, 1).
static std::pair<std::uint64_t, std::uint64_t> Dims2(
    const std::vector<std::uint64_t>& dims, const std::string& name) {
  std::size_t n = dims.size();
  while (n > 1 && dims[n - 1] == 1) --n;
  if (n == 0 || n > 2 || dims[0] == 0 || (n == 2 && dims[1] == 0))
    throw std::runtime_error("lora: shape mismatch for '" + name + "'");
  return {dims[0], n == 2 ? dims[1] : 1};
}
static std::string ShapeStr(std::pair<std::uint64_t, std::uint64_t> d) {
  return "(" + std::to_string(d.first) + "," + std::to_string(d.second) + ")";
}
// Effective dimensions with trailing size-1 dims dropped (as in Dims2), but
// keeping up to three: a 3-D expert weight reads as (in, out, n_expert).
static std::vector<std::uint64_t> EffDims(
    const std::vector<std::uint64_t>& dims, const std::string& name) {
  std::size_t n = dims.size();
  while (n > 1 && dims[n - 1] == 1) --n;
  if (n == 0)
    throw std::runtime_error("lora: shape mismatch for '" + name + "'");
  std::vector<std::uint64_t> out(dims.begin(), dims.begin() + (std::ptrdiff_t)n);
  for (auto d : out)
    if (d == 0)
      throw std::runtime_error("lora: shape mismatch for '" + name + "'");
  return out;
}
static std::string ShapeStr(const std::vector<std::uint64_t>& dims) {
  std::string s = "(";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(dims[i]);
  }
  return s + ")";
}

// Validate the adapter against the model and build one delta per target
// tensor. Refuses when the adapter is for another architecture, is not an
// adapter file, names a tensor the model does not have, or a factor shape
// does not fit its target weight.
static std::map<std::string, LoraDelta> BuildLoraDeltas(
    const LoraAdapter& ad, const gqt::GgufFile& model, double scale) {
  std::string model_arch;
  KvStringValue(model, "general.architecture", &model_arch);
  if (ad.architecture != model_arch)
    throw std::runtime_error("lora: adapter architecture '" + ad.architecture +
                             "' does not match model architecture '" +
                             model_arch + "'");
  if (ad.general_type != "adapter")
    throw std::runtime_error("lora: general.type is '" + ad.general_type +
                             "', expected 'adapter'");
  std::unordered_map<std::string, const gqt::GgufTensor*> by_name;
  for (auto& t : model.tensors) by_name[t.name] = &t;
  std::map<std::string, LoraDelta> out;
  for (auto& [base, fac] : ad.pairs) {
    auto it = by_name.find(base);
    if (it == by_name.end())
      throw std::runtime_error("lora: tensor '" + base +
                               "' not found in model");
    const bool embedding = base == "token_embd.weight" ||
                           base == "per_layer_token_embd.weight";
    const auto w_eff = EffDims(it->second->dims, base);
    LoraDelta d;
    if (!embedding && w_eff.size() == 3) {
      // Expert weight: W (in, out, n_expert), a (in, r, n_expert),
      // b (r, out, n_expert) — one rank-r edit per expert slice. In GGUF
      // storage order the flat b rows already run over the flattened weight
      // rows (slice-major), and flat a is one (r x in) basis block per slice.
      const auto a_eff = EffDims(fac.a_dims, base);
      const auto b_eff = EffDims(fac.b_dims, base);
      if (a_eff.size() != 3 || b_eff.size() != 3 ||
          a_eff[0] != w_eff[0] || a_eff[1] != b_eff[0] ||
          b_eff[1] != w_eff[1] || a_eff[2] != w_eff[2] ||
          b_eff[2] != w_eff[2])
        throw std::runtime_error("lora: shape mismatch for '" + base +
                                 "': weight " + ShapeStr(w_eff) + ", a " +
                                 ShapeStr(a_eff) + ", b " + ShapeStr(b_eff));
      d.rank = a_eff[1];
      d.coeff = fac.b;
      d.vec = fac.a;
      d.slice_rows = w_eff[1];
      if (d.coeff.size() != (std::size_t)(w_eff[2] * w_eff[1] * d.rank) ||
          d.vec.size() != (std::size_t)(w_eff[2] * d.rank * w_eff[0]))
        throw std::runtime_error("lora: shape mismatch for '" + base +
                                 "': weight " + ShapeStr(w_eff) + ", a " +
                                 ShapeStr(a_eff) + ", b " + ShapeStr(b_eff));
    } else if (!embedding) {
      const auto w = Dims2(it->second->dims, base);
      const auto a = Dims2(fac.a_dims, base);
      const auto b = Dims2(fac.b_dims, base);
      // W (in, out), a (in, r), b (r, out).
      if (a.first != w.first || a.second != b.first || b.second != w.second)
        throw std::runtime_error("lora: shape mismatch for '" + base +
                                 "': weight " + ShapeStr(w) + ", a " +
                                 ShapeStr(a) + ", b " + ShapeStr(b));
      d.rank = a.second;
      d.coeff = fac.b;
      d.vec = fac.a;
    } else {
      const auto w = Dims2(it->second->dims, base);
      const auto a = Dims2(fac.a_dims, base);
      const auto b = Dims2(fac.b_dims, base);
      // W (n_embd, n_vocab), a (r, n_vocab), b (r, n_embd).
      if (a.first != b.first || a.second != w.second || b.second != w.first)
        throw std::runtime_error("lora: shape mismatch for '" + base +
                                 "': weight " + ShapeStr(w) + ", a " +
                                 ShapeStr(a) + ", b " + ShapeStr(b));
      d.rank = a.first;
      d.coeff = fac.a;
      d.vec.resize((size_t)(d.rank * w.first));
      for (std::uint64_t row = 0; row < w.first; ++row)
        for (std::uint64_t k = 0; k < d.rank; ++k)
          d.vec[(size_t)(k * w.first + row)] =
              fac.b[(size_t)(row * d.rank + k)];
    }
    const double factor =
        ad.has_alpha ? scale * ad.alpha / (double)d.rank : scale;
    if (!std::isfinite(factor))
      throw std::runtime_error("lora: non-finite scale factor for '" + base +
                               "'");
    d.factor = (float)factor;
    out[base] = std::move(d);
  }
  return out;
}

// Add one tensor's delta to its dequantized rows [r0, r1) in place. For an
// expert (3-D) delta, each slice of slice_rows rows uses its own basis block.
static void ApplyLoraDelta(const LoraDelta& d, float* rows, std::uint64_t ne0,
                           std::uint64_t r0, std::uint64_t r1) {
  for (std::uint64_t r = r0; r < r1; ++r) {
    float* row = rows + (r - r0) * ne0;
    const float* coeff = d.coeff.data() + r * d.rank;
    const std::uint64_t slice = d.slice_rows ? r / d.slice_rows : 0;
    for (std::uint64_t k = 0; k < d.rank; ++k) {
      const float c = d.factor * coeff[k];
      if (c == 0.0f) continue;
      const float* v = d.vec.data() + (slice * d.rank + k) * ne0;
      for (std::uint64_t i = 0; i < ne0; ++i) row[i] += c * v[i];
    }
  }
}

static void EncodeRow(Type t, const float* x, std::uint8_t* out, std::int64_t k,
                      const float* qw = nullptr, bool post_pass = false) {
  switch (t) {
    case (Type)100: gqt::QuantizeRowRocmFp4Ex(x, (gqt::block_rocmfp4*)out, k, qw, post_pass); break;
    case (Type)101: gqt::QuantizeRowRocmFp4FastEx(x, (gqt::block_rocmfp4_fast*)out, k, qw, post_pass); break;
    // Steps-2 types share the 100/101 layouts with the other steps. The
    // post-pass does not know the new steps, so it is skipped here.
    case (Type)130: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/true); break;
    case (Type)131: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/false); break;
    case (Type)132: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/true, /*set=*/3); break;
    case (Type)133: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/false, /*set=*/3); break;
    case (Type)134: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/true, /*set=*/4); break;
    case (Type)135: gqt::QuantizeRowSteps2(x, out, k, qw, /*two_scales=*/false, /*set=*/4); break;
    case (Type)120: gqt::EncodeRowG4Dual(x, out, k); break;
    case (Type)121: gqt::EncodeRowG4Fast(x, out, k); break;
    case (Type)2: ::quantize_row_q4_0_ref(x, (::block_q4_0*)out, k); break;
    case (Type)7: ::quantize_row_q5_1_ref(x, (::block_q5_1*)out, k); break;
    case (Type)8: ::quantize_row_q8_0_ref(x, (::block_q8_0*)out, k); break;
    // When a per-row qw is present, the fork's
    // quantize_qX_K dispatches to the STRUCTURALLY DIFFERENT _impl rowwise
    // algorithm (make_qkx3_quants + make_qp_quants with prepared
    // qw·sqrt(σ²+x²) weights). With qw==nullptr the unweighted _ref is used,
    // which is exactly the fork's no-imatrix (and token_embd) path. This keeps
    // the default path byte-identical to v0.2 / fork-unweighted.
    case (Type)13:
      if (qw) { ::quantize_row_q5_K_impl(x, (::block_q5_K*)out, k, qw); break; }
      ::quantize_row_q5_K_ref(x, (::block_q5_K*)out, k); break;
    case (Type)14:
      if (qw) { ::quantize_row_q6_K_impl(x, (::block_q6_K*)out, k, qw); break; }
      ::quantize_row_q6_K_ref(x, (::block_q6_K*)out, k); break;
    // F16 pass-through: used for the fork's catch-all shape fallback (a tensor
    // whose ne0 is not divisible by any quant block size, e.g. blk.N.ple_conv1d
    // with ne0=4 -> F16). Same layout/rounding as a quantitative F16 tensor.
    case (Type)1: {
      std::uint16_t* o16 = (std::uint16_t*)out;
      for (std::int64_t i = 0; i < k; ++i) o16[i] = ::GGML_FP32_TO_FP16(x[i]);
      break;
    }
    // v0.8 (F4): F32 destination. The row arrives dequantized to f32, so this
    // is the EXACT widening for F16/BF16 sources (a memcpy); F32 sources are
    // same-type keeps and never reach the encoder. Every other float-to-float
    // request the tool cannot do exactly is rejected in the plan pre-pass.
    case (Type)0: {
      std::memcpy(out, x, (std::size_t)k * 4);
      break;
    }
    // BF16 destination: a merged tensor whose chosen type is BF16 itself
    // re-encodes here after its delta was added in f32. Unmerged same-type
    // tensors are kept verbatim and never reach the encoder.
    case (Type)30: {
      std::uint16_t* o16 = (std::uint16_t*)out;
      for (std::int64_t i = 0; i < k; ++i) o16[i] = F32ToBf16(x[i]);
      break;
    }
    default: throw std::runtime_error("EncodeRow: unsupported type " + std::to_string(t));
  }
}

/// Dequantize source rows [r0, r1) of one tensor (ne0 inner dim) to f32 in
/// `out` (which holds (r1-r0)*ne0 floats). v0.6's ranged form of the old
/// whole-tensor DequantizeToF32: identical per-element arithmetic, so every
/// element is still written exactly once and chunk splits are byte-identical.
/// The plan pre-pass checks the source type first and throws this same
/// message for an unsupported source (as the old caller did).
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
__attribute__((target("avx2"))) static void DequantBf16Avx2(
    const std::uint8_t* raw, std::uint64_t flat0, std::uint64_t n,
    float* out) noexcept {
  std::uint64_t i = 0;
  const std::uint64_t n8 = n & ~7ULL;
  for (; i < n8; i += 8) {
    __m128i v16 = _mm_loadu_si128(
        (const __m128i*)(raw + (flat0 + i) * 2));
    __m256i v32 = _mm256_cvtepu16_epi32(v16);
    v32 = _mm256_slli_epi32(v32, 16);
    _mm256_storeu_ps(out + i, _mm256_castsi256_ps(v32));
  }
  for (; i < n; ++i) {
    std::uint16_t h;
    std::memcpy(&h, raw + (flat0 + i) * 2, 2);
    std::uint32_t u = (std::uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    out[i] = f;
  }
}
#endif
static void DequantizeRowsToF32(const std::uint8_t* raw, Type src,
                                std::uint64_t ne0, std::uint64_t r0,
                                std::uint64_t r1, float* out) {
  const std::uint64_t base = r0 * ne0;
  if (src == (Type)0) {
    for (std::uint64_t r = r0; r < r1; ++r)
      for (std::uint64_t i = 0; i < ne0; ++i) {
        std::uint64_t k = r * ne0 + i;
        std::memcpy(&out[k - base], &raw[k * 4], 4);
      }
  } else if (src == (Type)1) {
    for (std::uint64_t r = r0; r < r1; ++r)
      for (std::uint64_t i = 0; i < ne0; ++i) {
        std::uint64_t k = r * ne0 + i;
        std::uint16_t h; std::memcpy(&h, &raw[k * 2], 2);
        out[k - base] = ::GGML_FP16_TO_FP32(h);
      }
  } else if (src == (Type)30) {
#if defined(__x86_64__) || defined(__i386__)
    if (gqt::x86::Path() >= 1) {
      DequantBf16Avx2(raw, r0 * ne0, (r1 - r0) * ne0, out);
    } else
#endif
    for (std::uint64_t r = r0; r < r1; ++r)
      for (std::uint64_t i = 0; i < ne0; ++i) {
        std::uint64_t k = r * ne0 + i;
        std::uint16_t h; std::memcpy(&h, &raw[k * 2], 2);
        out[k - base] = Bf16ToF32(h);
      }
  } else if (src == (Type)8) {
    // Q8_0 (only with --allow-requantize): blocks of 32, a half-precision
    // scale before 32 signed bytes.
    const std::uint64_t blocks = ne0 / 32;
    for (std::uint64_t r = r0; r < r1; ++r)
      for (std::uint64_t b = 0; b < blocks; ++b) {
        const std::uint8_t* const block = raw + (r * blocks + b) * 34;
        std::uint16_t h; std::memcpy(&h, block, 2);
        const float scale = ::GGML_FP16_TO_FP32(h);
        float* const o = out + (r - r0) * ne0 + b * 32;
        for (int i = 0; i < 32; ++i)
          o[i] = scale * (float)(std::int8_t)block[2 + i];
      }
  } else {
    throw std::runtime_error("source tensor type " + std::to_string((int)src) +
                             " not supported (need F32/F16/BF16 source)");
  }
}

// The importance matrix is recorded by file name only: a path names a
// machine and a user, and the output file is published. Its SHA-256 beside
// it identifies the file.
static std::string ImatrixName(const std::string& path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

static const char* kToolVersion = "superroc-quant 0.10";
// Encoder id (SPEC-FQ1 part 5): changes whenever encoder bytes could change
// (scale search, code selection, dequant, row encoders). Bump with any such
// change; reuse requires an exact match.
static const char* kEncoderId = "sq-enc-0.10";
static std::string ToolVersionForManifest() {
  if (const char* v = ::superroc::core::GetEnv("GQT_TOOL_VERSION_FOR_TEST"))
    if (*v) return std::string(v);
  return kToolVersion;
}

// ---- v0.9: publish + one-writer helpers -------------------------

// A test-only hook. When SUPERROC_QUANT_TEST_HOOKS is defined (ONLY the separate
// `superroc-quant-testhooks` target defines it -- the shipped `superroc-quant` target
// never does), a chunk task can be made to throw in the middle of the encode
// by setting SUPERROC_QUANT_TEST_FAIL_CHUNK=1, exercising the real
// worker-throw -> writer-wake -> unlink -> exit-2 path. In the
// shipped tool the macro expands to nothing and the code does not exist.
#ifdef SUPERROC_QUANT_TEST_HOOKS
#define SUPERROC_QUANT_CHUNK_HOOK()                                              \
  do {                                                                      \
    const char* gq_hook = ::superroc::core::GetEnv("SUPERROC_QUANT_TEST_FAIL_CHUNK");        \
    if (gq_hook && *gq_hook && *gq_hook != '0')                              \
      throw std::runtime_error("test hook: injected mid-encode chunk fail"); \
  } while (0)
#else
#define SUPERROC_QUANT_CHUNK_HOOK() ((void)0)
#endif

// The directory part of a path ("." when the path has no slash).
static std::string DirName(const std::string& p) {
  size_t s = p.find_last_of('/');
  return (s == std::string::npos) ? std::string(".") : p.substr(0, s);
}

// fsync a path's data (open O_RDONLY) -- throws on any failure. Used for the
// model partial and the manifest partial before either is renamed.
static void FsyncPath(const std::string& path, const char* what) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error(std::string("cannot reopen ") + what + " for fsync: " +
                             path + ": " + std::strerror(errno));
  if (::fsync(fd) != 0) {
    int e = errno;
    ::close(fd);
    throw std::runtime_error(std::string("fsync failed: ") + what + ": " + path +
                             ": " + std::strerror(e));
  }
  ::close(fd);
}

// fsync a directory once (after a rename) -- throws on failure. Durability of
// the rename itself.
static void FsyncDirOnce(const std::string& dir) {
  int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (dfd < 0)
    throw std::runtime_error("cannot open directory for fsync: " + dir + ": " +
                             std::strerror(errno));
  if (::fsync(dfd) != 0) {
    int e = errno;
    ::close(dfd);
    throw std::runtime_error("fsync failed: directory " + dir + ": " +
                             std::strerror(e));
  }
  ::close(dfd);
}

// RAII holder for the per-output write claim (lock removal included).
// The claim is a flock(LOCK_EX) on `<out>.gq-lock`, held for the whole
// run: exactly one writer per output. v0.9.1 also REMOVES the lock file at
// every exit so a run leaves no leftovers, without reopening the race F2
// closed. Two ideas make that safe:
//
//   * Acquire() opens/creates the path, takes the lock, then proves the fd it
//     locked is still the file the path names (fstat on the fd vs stat on the
//     path, comparing dev+ino). If a previous owner unlinked or replaced the
//     path while we were between open() and flock(), we hold the lock on an
//     orphaned inode -- not on the path -- so we close and start over on a
//     fresh file. (Without this check the removal below could be defeated.)
//   * The destructor unlinks the path WHILE still holding the lock, then
//     closes. Unlinking under the lock is what keeps it safe: a peer that
//     opened the old file before our unlink acquires the lock on the now
//     orphaned inode only after we release it, then its own fstat/stat check
//     mismatches and it retries on the fresh file; a peer that opens after our
//     unlink sees no file (or a fresh one) and claims cleanly. We unlink only
//     when the path still names our inode, so we never delete a peer's file.
//
// The lock is dropped only by close() (or by the kernel if the process dies).
// A run killed by a signal therefore leaves the file but no lock; the next
// Acquire() takes it over cleanly and that run removes it at its own exit.
struct OutputClaim {
  int fd = -1;
  std::string path_;  // the lock path we own; empty until we hold the claim
  OutputClaim() = default;
  OutputClaim(const OutputClaim&) = delete;
  OutputClaim& operator=(const OutputClaim&) = delete;
  ~OutputClaim() { Release(); }  // unlink while locked, then close

  // Remove our lock file and drop the lock. Idempotent; never throws.
  void Release() {
    if (fd < 0) return;
    if (!path_.empty()) {
      // Unlink only if the path still names the inode we locked: if a peer has
      // already replaced the file (our unlink already ran, or someone raced a
      // fresh one in), the path is not ours to remove.
      struct stat fst, pst;
      if (::fstat(fd, &fst) == 0 && ::stat(path_.c_str(), &pst) == 0 &&
          fst.st_dev == pst.st_dev && fst.st_ino == pst.st_ino)
        ::unlink(path_.c_str());
    }
    ::close(fd);  // drops the flock (the last close of this open file)
    fd = -1;
    path_.clear();
  }

  // Returns "" on success, or an error message (no "error: " prefix) when the
  // output is already being written by a live process.
  std::string Acquire(const std::string& out) {
    std::string lock = out + ".gq-lock";
    int lfd = -1;
    // Bounded retry: each pass either proves we own the path's lock or finds
    // our lock orphaned (a peer unlinked the path between our open and flock)
    // and starts over. The bound can only be hit under pathological churn.
    for (int attempt = 0; attempt < 1000; ++attempt) {
      lfd = ::open(lock.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
      if (lfd < 0)
        return "cannot open claim file " + lock + ": " + std::strerror(errno);
      if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        int e = errno;
        std::string holder;
        { std::ifstream hf(lock); hf >> holder; }
        ::close(lfd);
        if (e == EWOULDBLOCK)
          return out + " is being written by pid " +
                 (holder.empty() ? std::string("?") : holder);
        return "cannot lock claim file " + lock + ": " + std::strerror(e);
      }
      // We hold the lock: prove the fd still IS the file the path names. If a
      // previous owner unlinked/replaced the path after our open, we hold an
      // orphaned inode and must retry on a fresh file (else the removal below
      // would delete a file we do not own, or leave ours behind).
      struct stat fst, pst;
      if (::fstat(lfd, &fst) == 0 && ::stat(lock.c_str(), &pst) == 0 &&
          fst.st_dev == pst.st_dev && fst.st_ino == pst.st_ino)
        break;
      ::close(lfd);  // orphaned: drop it and retry on the (fresh) path
      lfd = -1;
    }
    if (lfd < 0)
      return "cannot claim " + lock + ": the path kept changing under us";
    // We hold the exclusive claim: no live writer for `out` can exist now, so
    // remove every leftover partial -- v0.8's fixed-name `<out>.partial` and
    // any `<out>.partial.<deadpid>` from a killed run. (A `<out>.partial.<pid>`
    // whose process is still alive but holds no claim is a refusal.)
    std::string dir = DirName(out);
    std::string base = out.substr(dir == "." ? 0 : dir.size() + 1);
    const std::string prefix = base + ".partial";
    std::vector<std::string> stale;
    if (DIR* d = ::opendir(dir.c_str())) {
      while (struct dirent* de = ::readdir(d)) {
        std::string n = de->d_name;
        if (n == prefix) { stale.push_back(n); continue; }  // old fixed name
        if (n.rfind(prefix + ".", 0) != 0) continue;
        std::string suf = n.substr(prefix.size() + 1);
        if (suf.find_first_not_of("0123456789") != std::string::npos) continue;
        long pid = std::strtol(suf.c_str(), nullptr, 10);
        if (pid > 0 && (::kill((pid_t)pid, 0) == 0 || errno != ESRCH)) {
          ::close(lfd);
          return out + " is being written by pid " + suf;
        }
        stale.push_back(n);
      }
      ::closedir(d);
    }
    for (auto& n : stale) ::unlink((dir == "." ? n : dir + "/" + n).c_str());
    // Record our pid for the next run's diagnostic message.
    if (::ftruncate(lfd, 0) == 0) {
      std::string pid = std::to_string((long)::getpid());
      ssize_t wr = ::write(lfd, pid.data(), pid.size());
      (void)wr;
      ::fsync(lfd);
    }
    fd = lfd;
    path_ = lock;
    return "";
  }
};

// RAII joiner for the input-hash threads: the destructor joins
// whatever a failure path left, so no early return can leave a joinable
// thread behind (std::terminate). It never rethrows -- reporting is the
// explicit Join()'s job, so the destructor is safe during unwinding.
class HashThreadJoiner {
 public:
  ~HashThreadJoiner() {
    for (auto& th : threads_)
      if (th.joinable()) th.join();
  }
  void Add(std::thread t) { threads_.push_back(std::move(t)); }
  std::vector<std::exception_ptr>& Errors() { return ex_; }
  void Join() {  // idempotent: join, then rethrow the first stored error
    for (auto& th : threads_)
      if (th.joinable()) th.join();
    threads_.clear();
    for (auto& e : ex_)
      if (e) std::rethrow_exception(e);
  }
 private:
  std::vector<std::thread> threads_;
  std::vector<std::exception_ptr> ex_;
};


// ---- input-hash given/cache helpers (SPEC-FQ1 part 3) ----
static std::string BaseNameOf(const std::string& p) {
  size_t q = p.find_last_of("/\\");
  return q == std::string::npos ? p : p.substr(q + 1);
}
static bool IsHex64(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
          (c >= 'A' && c <= 'F')))
      return false;
  return true;
}
static std::string LowerHex(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'F') c = (char)(c - 'A' + 'a');
  return s;
}
// Parse a sha256sum-format file: lines "sha256  basename" (two spaces or
// "*"). Returns basename -> lowercase sha. Throws on malformed lines.
static std::map<std::string, std::string> LoadGivenShaFile(
    const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open --input-sha256 file: " + path);
  std::map<std::string, std::string> out;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos) continue;  // blank
    if (line[a] == '#') continue;
    size_t b = line.find_first_of(" \t", a);
    if (b == std::string::npos)
      throw std::runtime_error("--input-sha256 " + path + ":" +
                               std::to_string(lineno) + ": bad line");
    std::string hash = line.substr(a, b - a);
    size_t c = line.find_first_not_of(" \t", b);
    if (c == std::string::npos)
      throw std::runtime_error("--input-sha256 " + path + ":" +
                               std::to_string(lineno) + ": bad line");
    if (line[c] == '*') ++c;
    std::string name = line.substr(c);
    // trim trailing whitespace
    while (!name.empty() && (name.back() == ' ' || name.back() == '\t'))
      name.pop_back();
    if (!IsHex64(hash))
      throw std::runtime_error("--input-sha256 " + path + ":" +
                               std::to_string(lineno) + ": bad sha256");
    if (name.empty())
      throw std::runtime_error("--input-sha256 " + path + ":" +
                               std::to_string(lineno) + ": bad line");
    out[BaseNameOf(name)] = LowerHex(hash);
  }
  return out;
}
struct HashCacheKey {
  std::uint64_t dev = 0, ino = 0, size = 0, mtime_ns = 0;
  std::string Str() const {
    char b[128];
    std::snprintf(b, sizeof b, "%llu:%llu:%llu:%llu",
                  (unsigned long long)dev, (unsigned long long)ino,
                  (unsigned long long)size, (unsigned long long)mtime_ns);
    return b;
  }
};
static bool StatCacheKey(const std::string& path, HashCacheKey& k,
                         std::uint64_t& size_out) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) return false;
  k.dev = (std::uint64_t)st.st_dev;
  k.ino = (std::uint64_t)st.st_ino;
  k.size = (std::uint64_t)st.st_size;
#if defined(__linux__)
  k.mtime_ns = (std::uint64_t)st.st_mtim.tv_sec * 1000000000ULL +
               (std::uint64_t)st.st_mtim.tv_nsec;
#else
  k.mtime_ns = (std::uint64_t)st.st_mtime * 1000000000ULL;
#endif
  size_out = k.size;
  return true;
}
static std::string HashCachePath() {
  const char* xdg = ::superroc::core::GetEnv("XDG_CACHE_HOME");
  std::string base;
  if (xdg && *xdg)
    base = xdg;
  else {
    const char* home = ::superroc::core::GetEnv("HOME");
    if (!home || !*home) return "";
    base = std::string(home) + "/.cache";
  }
  return base + "/superroc/quant-hash.json";
}
// Our cache JSON: {"version":1,"entries":[{"dev":D,"ino":I,"size":S,
// "mtime_ns":M,"sha256":"..."}, ...]}. Parser only handles our writer's
// fixed key order.
static std::map<std::string, std::string> LoadHashCache(
    const std::string& path) {
  std::map<std::string, std::string> out;
  std::ifstream f(path, std::ios::binary);
  if (!f) return out;
  std::string s((std::istreambuf_iterator<char>(f)),
                std::istreambuf_iterator<char>());
  size_t p = 0;
  auto parse_ull = [&](const char* key, std::uint64_t& v, size_t& pos) -> bool {
    size_t k = s.find(key, pos);
    if (k == std::string::npos) return false;
    k = s.find(':', k);
    if (k == std::string::npos) return false;
    ++k;
    while (k < s.size() && (s[k] == ' ' || s[k] == '\t')) ++k;
    std::uint64_t x = 0;
    bool any = false;
    while (k < s.size() && s[k] >= '0' && s[k] <= '9') {
      x = x * 10 + (std::uint64_t)(s[k] - '0');
      ++k;
      any = true;
    }
    if (!any) return false;
    v = x;
    pos = k;
    return true;
  };
  while (true) {
    size_t dpos = p;
    std::uint64_t dev, ino, size, mns;
    if (!parse_ull("\"dev\"", dev, dpos)) break;
    if (!parse_ull("\"ino\"", ino, dpos)) break;
    if (!parse_ull("\"size\"", size, dpos)) break;
    if (!parse_ull("\"mtime_ns\"", mns, dpos)) break;
    size_t hk = s.find("\"sha256\"", dpos);
    if (hk == std::string::npos) break;
    hk = s.find('"', hk + 8);
    if (hk == std::string::npos) break;
    ++hk;
    size_t he = s.find('"', hk);
    if (he == std::string::npos) break;
    std::string sha = s.substr(hk, he - hk);
    if (!IsHex64(sha)) {
      p = he + 1;
      continue;
    }
    char kb[128];
    std::snprintf(kb, sizeof kb, "%llu:%llu:%llu:%llu",
                  (unsigned long long)dev, (unsigned long long)ino,
                  (unsigned long long)size, (unsigned long long)mns);
    out[kb] = LowerHex(sha);
    p = he + 1;
  }
  return out;
}
static void SaveHashCache(const std::string& path,
                          const std::map<std::string, std::string>& m) {
  if (path.empty() || m.empty()) return;
  try {
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
      std::error_code ec;
      std::filesystem::create_directories(path.substr(0, slash), ec);
    }
    std::string tmp = path + ".tmp." + std::to_string((long)::getpid());
    {
      std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
      if (!f) return;
      f << "{\"version\":1,\"entries\":[";
      bool first = true;
      for (auto& [k, sha] : m) {
        // k is "dev:ino:size:mtime_ns"
        unsigned long long dev = 0, ino = 0, size = 0, mns = 0;
        std::sscanf(k.c_str(), "%llu:%llu:%llu:%llu", &dev, &ino, &size, &mns);
        if (!first) f << ",";
        first = false;
        f << "{\"dev\":" << dev << ",\"ino\":" << ino << ",\"size\":" << size
          << ",\"mtime_ns\":" << mns << ",\"sha256\":\"" << sha << "\"}";
      }
      f << "]}";
      f.flush();
      f.close();
      if (!f) {
        ::unlink(tmp.c_str());
        return;
      }
    }
    ::rename(tmp.c_str(), path.c_str());
  } catch (...) {
  }
}

// `superroc-quant census <file.gguf> [--json]`: header census.
int CensusMain(const std::vector<std::string>& args) {
  std::string file;
  bool json = false;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i] == "--json") {
      json = true;
    } else if (!args[i].empty() && args[i][0] == '-') {
      std::cerr << "unknown census option: " << args[i] << "\n";
      return 2;
    } else if (file.empty()) {
      file = args[i];
    } else {
      std::cerr << "census takes one file\n";
      return 2;
    }
  }
  if (file.empty()) {
    std::cerr << "usage: superroc-quant census <file.gguf> [--json]\n";
    return 2;
  }
  gqt::GgufFile f;
  try {
    f = gqt::LoadCensusFile(file);
  } catch (const std::exception& e) {
    std::cerr << "superroc-quant census: " << e.what() << "\n";
    return 2;
  }
  gqt::Census c = gqt::ComputeCensus(f);
  if (json) {
    std::cout << gqt::CensusJson(c, file);
  } else {
    std::string base = file;
    auto slash = base.find_last_of("/\\");
    if (slash != std::string::npos) base = base.substr(slash + 1);
    std::cout << gqt::CensusText(c, base);
  }
  return 0;
}

// `superroc-quant types FILE.gguf`: print the .tsv that --like accepts
// (name<TAB>TYPE per tensor, with "#file_type<TAB>N" first).
int TypesMain(const std::vector<std::string>& args) {
  std::string file;
  for (size_t i = 1; i < args.size(); ++i) {
    if (!args[i].empty() && args[i][0] == '-') {
      std::cerr << "unknown types option: " << args[i] << "\n";
      return 2;
    } else if (file.empty()) {
      file = args[i];
    } else {
      std::cerr << "types takes one file\n";
      return 2;
    }
  }
  if (file.empty()) {
    std::cerr << "usage: superroc-quant types <file.gguf>\n";
    return 2;
  }
  gqt::GgufFile f;
  try {
    f = gqt::LoadCensusFile(file);
  } catch (const std::exception& e) {
    std::cerr << "superroc-quant types: " << e.what() << "\n";
    return 2;
  }
  std::uint32_t ftype = 0;
  bool has_ftype = false;
  for (auto& [k, v] : f.kv) {
    if (k == "general.file_type" && v.type == gqt::ValType::kUint32 &&
        v.scalar_bytes.size() >= 4) {
      std::memcpy(&ftype, v.scalar_bytes.data(), 4);
      has_ftype = true;
      break;
    }
  }
  if (has_ftype) std::cout << "#file_type\t" << ftype << "\n";
  for (auto& t : f.tensors)
    std::cout << t.name << "\t" << gqt::TypeName(t.type) << "\n";
  return 0;
}

// ---- SPEC-FQ3 part 3: verify-manifest helpers ----
static std::string JsonStringField(const std::string& js, const std::string& key,
                                   bool& found);
static std::string JsonNestedSha(const std::string& js, const std::string& outer,
                                 bool& is_null);
// Parse one JSON string literal starting at s (s[*p] == '"'); appends the
// unescaped value to out and advances *p past the closing quote.
static bool JsonParseString(const std::string& s, size_t* p, std::string* out) {
  size_t i = *p;
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  std::string o;
  while (i < s.size() && s[i] != '"') {
    if (s[i] == '\\' && i + 1 < s.size()) {
      ++i;
      char e = s[i];
      if (e == 'n') o += '\n';
      else if (e == 'r') o += '\r';
      else if (e == 't') o += '\t';
      else if (e == 'b') o += '\b';
      else if (e == 'f') o += '\f';
      else if (e == 'u' && i + 4 < s.size()) {
        unsigned v = 0;
        for (int k = 1; k <= 4; ++k) {
          char h = s[i + k];
          v <<= 4;
          if (h >= '0' && h <= '9') v += (unsigned)(h - '0');
          else if (h >= 'a' && h <= 'f') v += (unsigned)(h - 'a' + 10);
          else if (h >= 'A' && h <= 'F') v += (unsigned)(h - 'A' + 10);
          else { o += '?'; v = 0; break; }
        }
        o += (char)(v & 0xFF);
        i += 4;
      } else o += e;
      ++i;
    } else {
      o += s[i++];
    }
  }
  if (i >= s.size()) return false;
  *p = i + 1;
  *out = o;
  return true;
}
// Bounds [lb, rb] of the object value of "key" at or after pos, or false.
static bool JsonObjectBounds(const std::string& s, const std::string& key,
                             size_t pos, size_t* lb, size_t* rb) {
  std::string pat = "\"" + key + "\"";
  size_t k = s.find(pat, pos);
  if (k == std::string::npos) return false;
  k = s.find(':', k + pat.size());
  if (k == std::string::npos) return false;
  ++k;
  while (k < s.size() && (s[k] == ' ' || s[k] == '\t' || s[k] == '\n' || s[k] == '\r')) ++k;
  if (k >= s.size() || s[k] != '{') return false;
  int depth = 0;
  bool in_str = false;
  for (size_t i = k; i < s.size(); ++i) {
    if (in_str) {
      if (s[i] == '\\') { ++i; continue; }
      if (s[i] == '"') in_str = false;
      continue;
    }
    if (s[i] == '"') { in_str = true; continue; }
    if (s[i] == '{') ++depth;
    if (s[i] == '}') {
      if (--depth == 0) { *lb = k; *rb = i; return true; }
    }
  }
  return false;
}
// All "name": value pairs inside object bounds [lb, rb]; values are the raw
// JSON (unescaped strings without quotes, numbers/bare words as written).
static std::map<std::string, std::string> JsonObjectPairs(const std::string& s,
                                                          size_t lb, size_t rb) {
  std::map<std::string, std::string> out;
  size_t p = lb + 1;
  while (p < rb) {
    size_t q = s.find('"', p);
    if (q == std::string::npos || q >= rb) break;
    std::string key;
    size_t qp = q;
    if (!JsonParseString(s, &qp, &key)) break;
    size_t c = s.find(':', qp);
    if (c == std::string::npos || c >= rb) break;
    size_t v = c + 1;
    while (v < rb && (s[v] == ' ' || s[v] == '\t' || s[v] == '\n' || s[v] == '\r')) ++v;
    if (v >= rb) break;
    if (s[v] == '"') {
      std::string val;
      if (!JsonParseString(s, &v, &val)) break;
      out[key] = val;
      p = v;
    } else {
      size_t e = v;
      while (e < rb && s[e] != ',' && s[e] != '}') ++e;
      std::string val = s.substr(v, e - v);
      while (!val.empty() && (val.back() == ' ' || val.back() == '\t' ||
                              val.back() == '\n' || val.back() == '\r'))
        val.pop_back();
      out[key] = val;
      p = e + 1;
    }
  }
  return out;
}

// `superroc-quant verify-manifest OUT.gguf [MANIFEST]`: recompute the output's
// sha256 and size and compare with the manifest; check every
// superroc.quant.* key the manifest lists is in the header with the same
// value. Exit 0 on success, 4 with one line per mismatch, 2 on usage/IO.
int VerifyManifestMain(const std::vector<std::string>& args) {
  std::string out, man;
  for (size_t i = 1; i < args.size(); ++i) {
    if (!args[i].empty() && args[i][0] == '-' && args[i] != "-") {
      std::cerr << "unknown verify-manifest option: " << args[i] << "\n";
      return 2;
    } else if (out.empty()) {
      out = args[i];
    } else if (man.empty()) {
      man = args[i];
    } else {
      std::cerr << "usage: superroc-quant verify-manifest OUT.gguf [MANIFEST]\n";
      return 2;
    }
  }
  if (out.empty()) {
    std::cerr << "usage: superroc-quant verify-manifest OUT.gguf [MANIFEST]\n";
    return 2;
  }
  if (man.empty()) man = out + ".manifest.json";
  std::string js;
  {
    std::ifstream f(man, std::ios::binary);
    if (!f) { std::cerr << "error: cannot open manifest: " << man << "\n"; return 2; }
    js.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  }
  gqt::GgufFile f;
  try {
    f = gqt::LoadGgufHeaderOnly(out);
  } catch (const std::exception& e) {
    std::cerr << "error: cannot open output: " << out << ": " << e.what() << "\n";
    return 2;
  }
  std::vector<std::string> mismatches;
  // Output sha256 + size.
  {
    std::uint64_t actual_bytes = 0;
    std::string actual_sha;
    try {
      actual_sha = gqt::Sha256File(out, &actual_bytes);
    } catch (const std::exception& e) {
      std::cerr << "error: cannot hash output: " << out << ": " << e.what() << "\n";
      return 2;
    }
    size_t ok = js.find("\"output\"");
    bool have_output = false;
    std::string exp_sha;
    std::uint64_t exp_bytes = 0;
    bool exp_have_bytes = false;
    if (ok != std::string::npos) {
      size_t c = js.find(':', ok + 8);
      if (c != std::string::npos) {
        size_t v = c + 1;
        while (v < js.size() && (js[v] == ' ' || js[v] == '\t' || js[v] == '\n' || js[v] == '\r')) ++v;
        if (js.compare(v, 4, "null") != 0 && v < js.size() && js[v] == '{') {
          size_t lb = 0, rb = 0;
          if (JsonObjectBounds(js, "output", 0, &lb, &rb)) {
            auto pairs = JsonObjectPairs(js, lb, rb);
            auto it = pairs.find("sha256");
            if (it != pairs.end() && it->second != "null" && !it->second.empty()) {
              exp_sha = it->second;
              have_output = true;
            }
            auto ib = pairs.find("bytes");
            if (ib != pairs.end()) {
              try { exp_bytes = std::stoull(ib->second); exp_have_bytes = true; } catch (...) {}
            }
          }
        }
      }
    }
    if (!have_output) {
      mismatches.push_back("mismatch output.sha256: manifest has no output sha256");
    } else if (LowerHex(exp_sha) != LowerHex(actual_sha)) {
      mismatches.push_back("mismatch output.sha256: manifest " + LowerHex(exp_sha) +
                           " != file " + LowerHex(actual_sha));
    }
    if (!exp_have_bytes) {
      mismatches.push_back("mismatch output.bytes: manifest has no output bytes");
    } else if (exp_bytes != actual_bytes) {
      mismatches.push_back("mismatch output.bytes: manifest " + std::to_string(exp_bytes) +
                           " != file " + std::to_string(actual_bytes));
    }
  }
  // Expected superroc.quant.* keys from the manifest.
  std::map<std::string, std::string> expected;
  {
    // Legacy top-level fields (old manifests without quant_keys).
    bool bfound = false;
    std::string tool = JsonStringField(js, "tool", bfound);
    if (bfound) expected["superroc.quant.tool"] = tool;
    std::string recipe = JsonStringField(js, "recipe", bfound);
    if (bfound) expected["superroc.quant.recipe"] = recipe;
    bool nfound = false;
    std::string imsha = JsonNestedSha(js, "imatrix", nfound);
    bool have_imatrix = (!nfound && !imsha.empty());
    if (have_imatrix) expected["superroc.quant.imatrix.sha256"] = imsha;
    // post_pass is only in the header when --imatrix was given (same gate as
    // the writer above), so only expect it for weighted manifests.
    if (have_imatrix) {
      bool pfound = false;
      std::string pp2 = JsonStringField(js, "post_pass", pfound);
      if (pfound) expected["superroc.quant.post_pass"] = pp2;
    }
    std::string like = JsonNestedSha(js, "like", nfound);
    if (!nfound && !like.empty()) expected["superroc.quant.like"] = like;
    size_t hk = js.find("\"head_flags\"");
    if (hk != std::string::npos) {
      size_t hb = js.find('{', hk), he = js.find('}', hk);
      if (hb != std::string::npos && he != std::string::npos && he > hb) {
        std::string seg = js.substr(hb, he - hb);
        size_t qk = seg.find("\"output_tensor_type\"");
        if (qk != std::string::npos) {
          size_t cc = seg.find(':', qk);
          if (cc != std::string::npos) {
            size_t vv = cc + 1;
            while (vv < seg.size() && (seg[vv] == ' ' || seg[vv] == '\t')) ++vv;
            if (seg.compare(vv, 4, "null") != 0 && vv < seg.size() && seg[vv] == '"') {
              ++vv;
              size_t ee = seg.find('"', vv);
              if (ee != std::string::npos)
                expected["superroc.quant.output_tensor_type"] = seg.substr(vv, ee - vv);
            }
          }
        }
        qk = seg.find("\"token_embedding_type\"");
        if (qk != std::string::npos) {
          size_t cc = seg.find(':', qk);
          if (cc != std::string::npos) {
            size_t vv = cc + 1;
            while (vv < seg.size() && (seg[vv] == ' ' || seg[vv] == '\t')) ++vv;
            if (seg.compare(vv, 4, "null") != 0 && vv < seg.size() && seg[vv] == '"') {
              ++vv;
              size_t ee = seg.find('"', vv);
              if (ee != std::string::npos)
                expected["superroc.quant.token_embedding_type"] = seg.substr(vv, ee - vv);
            }
          }
        }
      }
    }
    // quant_keys object (new manifests): full superroc.quant.* keys.
    size_t qlb = 0, qrb = 0;
    if (JsonObjectBounds(js, "quant_keys", 0, &qlb, &qrb)) {
      for (auto& kv : JsonObjectPairs(js, qlb, qrb)) expected[kv.first] = kv.second;
    }
    // provenance object (new manifests): KEY -> superroc.quant.KEY.
    size_t plb = 0, prb = 0;
    if (JsonObjectBounds(js, "provenance", 0, &plb, &prb)) {
      for (auto& kv : JsonObjectPairs(js, plb, prb)) {
        if (kv.second == "null") continue;
        expected["superroc.quant." + kv.first] = kv.second;
      }
    }
  }
  std::map<std::string, const gqt::KvValue*> header;
  for (auto& [k, v] : f.kv) header[k] = &v;
  auto header_string = [&](const gqt::KvValue* v) -> std::string {
    if (v->type == gqt::ValType::kString) return v->str;
    if (v->type == gqt::ValType::kUint32 && v->scalar_bytes.size() >= 4) {
      std::uint32_t x = 0;
      std::memcpy(&x, v->scalar_bytes.data(), 4);
      return std::to_string(x);
    }
    if (v->type == gqt::ValType::kFloat32 && v->scalar_bytes.size() >= 4) {
      float x = 0;
      std::memcpy(&x, v->scalar_bytes.data(), 4);
      char b[64];
      std::snprintf(b, sizeof b, "%.6g", (double)x);
      return std::string(b);
    }
    return "";
  };
  for (auto& kv : expected) {
    auto it = header.find(kv.first);
    if (it == header.end()) {
      mismatches.push_back("mismatch " + kv.first + ": manifest lists '" +
                           kv.second + "' but header is missing");
      continue;
    }
    std::string got = header_string(it->second);
    std::string want = kv.second;
    bool same = (got == want);
    if (!same && it->second->type == gqt::ValType::kUint32) {
      // Numeric compare (manifest numbers vs quoted digits).
      try {
        same = (std::stoull(got) == std::stoull(want));
      } catch (...) {}
    }
    if (!same) {
      mismatches.push_back("mismatch " + kv.first + ": manifest '" + want +
                           "' != header '" + got + "'");
    }
  }
  for (auto& m : mismatches) std::cout << m << "\n";
  return mismatches.empty() ? 0 : 4;
}

// ---- --like helpers (SPEC-FQ1 part 4) ----
struct LikeTable {
  std::map<std::string, Type> types;  // tensor name -> type
  int file_type = -1;                 // from REF gguf or #file_type, -1 if none
  int format_version = 1;             // REF gguf superroc.quant.format_version
  std::string sha;                    // sha256 of canonical type table
};
static std::string CanonicalLikeString(const std::map<std::string, Type>& m) {
  std::string s;
  for (auto& [n, t] : m) {
    s += n;
    s += '\t';
    s += gqt::TypeName(t);
    s += '\n';
  }
  return s;
}
static bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static LikeTable LoadLikeRef(const std::string& ref) {
  LikeTable lt;
  if (EndsWith(ref, ".gguf")) {
    gqt::GgufFile f = gqt::LoadCensusFile(ref);  // header only
    for (auto& t : f.tensors) lt.types[t.name] = t.type;
    for (auto& [k, v] : f.kv) {
      if (k == "general.file_type" && v.type == gqt::ValType::kUint32 &&
          v.scalar_bytes.size() >= 4) {
        std::uint32_t x = 0;
        std::memcpy(&x, v.scalar_bytes.data(), 4);
        lt.file_type = (int)x;
      } else if (k == "superroc.quant.format_version" &&
                 v.type == gqt::ValType::kUint32 &&
                 v.scalar_bytes.size() >= 4) {
        std::uint32_t x = 0;
        std::memcpy(&x, v.scalar_bytes.data(), 4);
        lt.format_version = (int)x;
      }
    }
  } else {
    std::ifstream fi(ref, std::ios::binary);
    if (!fi) throw std::runtime_error("cannot open --like file: " + ref);
    std::string line;
    int lineno = 0;
    while (std::getline(fi, line)) {
      ++lineno;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (line[0] == '#') {
        // Only #file_type is meaningful; ignore other # lines.
        auto tab = line.find('\t');
        if (tab != std::string::npos && line.substr(0, tab) == "#file_type") {
          try {
            lt.file_type = std::stoi(line.substr(tab + 1));
          } catch (...) {
            throw std::runtime_error("--like " + ref + ":" +
                                     std::to_string(lineno) + ": bad file_type");
          }
        }
        continue;
      }
      auto tab = line.find('\t');
      if (tab == std::string::npos)
        throw std::runtime_error("--like " + ref + ":" +
                                 std::to_string(lineno) + ": bad line");
      std::string name = line.substr(0, tab);
      std::string typ = line.substr(tab + 1);
      while (!typ.empty() && (typ.back() == ' ' || typ.back() == '\t'))
        typ.pop_back();
      auto it = TypeNames().find(typ);
      if (it == TypeNames().end())
        throw std::runtime_error("--like " + ref + ":" +
                                 std::to_string(lineno) + ": unknown type " +
                                 typ);
      lt.types[name] = it->second;
      bool has_g4 = (it->second == (Type)120 || it->second == (Type)121);
      if (has_g4) lt.format_version = 2;
    }
    if (lt.types.empty())
      throw std::runtime_error("--like " + ref + ": no entries");
  }
  if (lt.types.empty())
    throw std::runtime_error("--like " + ref + ": no entries");
  {
    std::string canon = CanonicalLikeString(lt.types);
    lt.sha = gqt::Sha256Hex(
        std::vector<std::uint8_t>(canon.begin(), canon.end()));
  }
  return lt;
}
// Nearest lower blk.N donor for a missing tensor: same name with blk.K for
// the largest K < N present in the table. Returns "" when none.
static std::string LikeDonor(const std::string& name,
                             const std::map<std::string, Type>& m) {
  auto p = name.find("blk.");
  if (p == std::string::npos) return "";
  size_t q = p + 4;
  long n = 0;
  bool any = false;
  size_t r = q;
  while (r < name.size() && name[r] >= '0' && name[r] <= '9') {
    n = n * 10 + (name[r] - '0');
    any = true;
    ++r;
  }
  if (!any) return "";
  std::string pre = name.substr(0, q), post = name.substr(r);
  for (long k = n - 1; k >= 0; --k) {
    std::string cand = pre + std::to_string(k) + post;
    if (m.find(cand) != m.end()) return cand;
  }
  return "";
}
static std::string RecipeNameForFtype(int ftype, int fmt) {
  if (fmt == 2) {
    if (ftype == 105) return "G4_STRIX";
    if (ftype == 106) return "G4_STRIX_LEAN";
  }
  switch (ftype) {
    case 100: return "ROCmFP4";
    case 101: return "LEAN";
    case 102: return "COHERENT";
    case 103: return "FAST";
    case 104: return "FAST_COHERENT";
    case 105: return "STRIX";
    case 106: return "STRIX_LEAN";
    default: return "";
  }
}

// ---- --reuse helpers (SPEC-FQ1 part 5, minimal JSON readers) ----
static std::string JsonStringField(const std::string& js, const std::string& key,
                                   bool& found) {
  found = false;
  std::string pat = "\"" + key + "\"";
  size_t k = js.find(pat);
  if (k == std::string::npos) return "";
  k = js.find(':', k + pat.size());
  if (k == std::string::npos) return "";
  ++k;
  while (k < js.size() && (js[k] == ' ' || js[k] == '\t' || js[k] == '\n' ||
                           js[k] == '\r'))
    ++k;
  if (k < js.size() && js.compare(k, 4, "null") == 0) return "";
  if (k >= js.size() || js[k] != '"') return "";
  ++k;
  std::string out;
  while (k < js.size() && js[k] != '"') {
    if (js[k] == '\\' && k + 1 < js.size()) {
      ++k;
      out += js[k++];
    } else {
      out += js[k++];
    }
  }
  found = true;
  return out;
}
struct JsonTensorEntry {
  std::vector<std::uint64_t> dims;
  std::string source, target;
};
static bool JsonFieldIsNull(const std::string& js, const std::string& key) {
  std::string pat = "\"" + key + "\"";
  size_t k = js.find(pat);
  if (k == std::string::npos) return false;
  k = js.find(':', k + pat.size());
  if (k == std::string::npos) return false;
  ++k;
  while (k < js.size() && (js[k] == ' ' || js[k] == '\t')) ++k;
  return js.compare(k, 4, "null") == 0;
}
static std::string JsonNestedSha(const std::string& js, const std::string& outer,
                                 bool& is_null) {
  is_null = false;
  std::string pat = "\"" + outer + "\"";
  size_t k = js.find(pat);
  if (k == std::string::npos) return "";
  k = js.find(':', k + pat.size());
  if (k == std::string::npos) return "";
  ++k;
  while (k < js.size() && (js[k] == ' ' || js[k] == '\t')) ++k;
  if (js.compare(k, 4, "null") == 0) {
    is_null = true;
    return "";
  }
  size_t s = js.find("\"sha256\"", k);
  if (s == std::string::npos) return "";
  // Bound to outer object: find matching }? Assume first sha256 after outer
  // key within a few hundred chars belongs to it (our writer emits
  // {"path":..., "sha256":...}).
  s = js.find(':', s + 8);
  if (s == std::string::npos) return "";
  ++s;
  while (s < js.size() && (js[s] == ' ' || js[s] == '\t')) ++s;
  if (js.compare(s, 4, "null") == 0) return "";
  if (s >= js.size() || js[s] != '"') return "";
  ++s;
  size_t e = js.find('"', s);
  if (e == std::string::npos) return "";
  return js.substr(s, e - s);
}
static double JsonNestedScale(const std::string& js, const std::string& outer,
                              bool& found) {
  found = false;
  std::string pat = "\"" + outer + "\"";
  size_t k = js.find(pat);
  if (k == std::string::npos) return 0;
  size_t s = js.find("\"scale\"", k);
  if (s == std::string::npos) return 0;
  // Ensure scale belongs to outer (before next top-level key like "like" or
  // "prune_layers"): bound search to 500 chars.
  if (s > k + 500) return 0;
  s = js.find(':', s + 7);
  if (s == std::string::npos) return 0;
  ++s;
  while (s < js.size() && (js[s] == ' ' || js[s] == '\t')) ++s;
  size_t e = s;
  while (e < js.size() && (isdigit((unsigned char)js[e]) || js[e] == '.' ||
                           js[e] == '-' || js[e] == '+' || js[e] == 'e' ||
                           js[e] == 'E'))
    ++e;
  if (e == s) return 0;
  try {
    double v = std::stod(js.substr(s, e - s));
    found = true;
    return v;
  } catch (...) {
    return 0;
  }
}
static std::map<std::string, JsonTensorEntry> JsonTensorTable(
    const std::string& js) {
  std::map<std::string, JsonTensorEntry> out;
  size_t tk = js.find("\"tensor_table\"");
  if (tk == std::string::npos) return out;
  size_t lb = js.find('[', tk);
  if (lb == std::string::npos) return out;
  size_t p = lb + 1;
  while (true) {
    size_t nk = js.find("\"name\"", p);
    if (nk == std::string::npos) break;
    // Stop at closing of tensor_table ("]" before next name? Heuristic:
    // names only appear inside table; after table comes "}\n". Break when
    // we've passed the table's closing bracket: find matching ']' by depth.
    // Simpler: bound by searching for next "\"name\"" – if none, done.
    nk = js.find(':', nk + 6);
    if (nk == std::string::npos) break;
    ++nk;
    while (nk < js.size() && js[nk] != '"') ++nk;
    if (nk >= js.size()) break;
    ++nk;
    size_t ne = js.find('"', nk);
    if (ne == std::string::npos) break;
    std::string name = js.substr(nk, ne - nk);
    // dims
    size_t dk = js.find("\"dims\"", ne);
    if (dk == std::string::npos) break;
    dk = js.find('[', dk);
    if (dk == std::string::npos) break;
    size_t de = js.find(']', dk);
    if (de == std::string::npos) break;
    JsonTensorEntry e;
    {
      std::string inner = js.substr(dk + 1, de - dk - 1);
      size_t q = 0;
      while (q < inner.size()) {
        while (q < inner.size() && (inner[q] == ' ' || inner[q] == ',' ||
                                    inner[q] == '\t'))
          ++q;
        if (q >= inner.size()) break;
        size_t r = q;
        while (r < inner.size() && isdigit((unsigned char)inner[r])) ++r;
        if (r == q) break;
        e.dims.push_back(std::stoull(inner.substr(q, r - q)));
        q = r;
      }
    }
    size_t sk = js.find("\"source\"", de);
    if (sk == std::string::npos) break;
    sk = js.find('"', sk + 8);
    if (sk == std::string::npos) break;
    ++sk;
    size_t se = js.find('"', sk);
    if (se == std::string::npos) break;
    e.source = js.substr(sk, se - sk);
    size_t tk2 = js.find("\"target\"", se);
    if (tk2 == std::string::npos) break;
    tk2 = js.find('"', tk2 + 8);
    if (tk2 == std::string::npos) break;
    ++tk2;
    size_t te = js.find('"', tk2);
    if (te == std::string::npos) break;
    e.target = js.substr(tk2, te - tk2);
    out[name] = e;
    p = te + 1;
    // Stop if we've reached the end of the array: next ']' before next name?
    size_t next_name = js.find("\"name\"", p);
    size_t next_close = js.find(']', p);
    // tensor_table is the last array before final "}"; dims arrays also have
    // ']' – the heuristic above (next_close before next_name) would stop
    // early because dims ']' appears... but we've already consumed dims.
    // Instead, stop when no more names before the final "}\n}\n"? Just
    // continue; loop ends when no more "\"name\"" (our manifest has no other
    // "name" keys after tensor_table? tensor infos? No. Good.)
    if (next_name == std::string::npos) break;
    (void)next_close;
  }
  return out;
}
// ---- SPEC-FQ3 part 1: --provenance KEY=VALUE validation ----
static bool IsProvenanceKey(const std::string& k) {
  if (k.empty() || k.size() > 48) return false;
  for (char c : k) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.'))
      return false;
  }
  return true;
}
static bool IsProvenanceValue(const std::string& v) {
  if (v.size() > 512) return false;
  for (unsigned char c : v) {
    if (c < 0x20 || c > 0x7E) return false;
  }
  return true;
}
// --sampling KEY=NUMBER as the key of the file, with the types that other
// converters write; nothing when the key is unknown or the number out of the
// range that the server follows.
static std::optional<gqt::ExtraKv> SamplingKv(const std::string& key,
                                              const std::string& number) {
  struct Known { const char* key; bool whole; double low, high; };
  static constexpr Known kKnown[] = {
      {"temp", false, 0.0, 5.0},          {"top_k", true, 0.0, 1048576.0},
      {"top_p", false, 0.01, 1.0},        {"min_p", false, 0.0, 0.99},
      {"penalty_repeat", false, 0.1, 10.0},
      {"penalty_last_n", true, 0.0, 1048576.0}};
  for (const Known& known : kKnown) {
    if (key != known.key) continue;
    char* end = nullptr;
    const double x = std::strtod(number.c_str(), &end);
    if (number.empty() || *end != '\0' || !(x >= known.low && x <= known.high) ||
        (known.whole && x != static_cast<double>(static_cast<std::int32_t>(x))))
      return std::nullopt;
    gqt::ExtraKv e;
    e.key = "general.sampling." + key;
    e.v.type = known.whole ? gqt::ValType::kInt32 : gqt::ValType::kFloat32;
    e.v.scalar_bytes.resize(4);
    const std::int32_t whole = static_cast<std::int32_t>(x);
    const float real = static_cast<float>(x);
    std::memcpy(e.v.scalar_bytes.data(),
                known.whole ? static_cast<const void*>(&whole) : &real, 4);
    return e;
  }
  return std::nullopt;
}
// True when KEY collides with a key the tool writes itself as
// superroc.quant.<KEY>: the exact tool keys plus the imatrix.* family and
// the lora* family (any KEY starting with "lora").
static bool IsProvenanceCollision(const std::string& k) {
  if (k == "tool" || k == "recipe" || k == "format_version" || k == "like" ||
      k == "post_pass" || k == "output_tensor_type" ||
      k == "token_embedding_type" || k == "fp4_steps")
    return true;
  if (k == "imatrix" || (k.size() > 8 && k.compare(0, 8, "imatrix.") == 0))
    return true;
  if (k.size() >= 4 && k.compare(0, 4, "lora") == 0) return true;
  return false;
}

static std::vector<std::string> JsonInputShas(const std::string& js) {
  std::vector<std::string> out;
  size_t ik = js.find("\"inputs\"");
  if (ik == std::string::npos) return out;
  size_t lb = js.find('[', ik);
  if (lb == std::string::npos) return out;
  // Inputs entries contain no arrays, so the first ']' closes the list.
  size_t rb = js.find(']', lb);
  if (rb == std::string::npos) return out;
  size_t p = lb;
  while (true) {
    size_t k = js.find("\"sha256\"", p);
    if (k == std::string::npos || k > rb) break;
    k = js.find(':', k + 8);
    if (k == std::string::npos || k > rb) break;
    ++k;
    while (k < rb && (js[k] == ' ' || js[k] == '\t')) ++k;
    if (k + 4 <= rb && js.compare(k, 4, "null") == 0) {
      out.push_back("");
      p = k + 4;
      continue;
    }
    if (k >= rb || js[k] != '"') break;
    ++k;
    size_t e = js.find('"', k);
    if (e == std::string::npos || e > rb) break;
    out.push_back(js.substr(k, e - k));
    p = e + 1;
  }
  return out;
}

// The header of a file that is still arriving at `part` (and is renamed to
// `in` when it is complete). Only bytes that are there are read: when the
// header reaches past them, it is read again as soon as more have come.
static gqt::GgufFile LoadArrivingGguf(const std::string& part,
                                      const std::string& in,
                                      const gqt::ArrivingInput& arriving) {
  std::uint64_t ready = arriving.WaitForMoreThan(0);
  int fd = ::open(part.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) fd = ::open(in.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open " + part + " or " + in);
  std::string head;
  for (std::uint64_t most = 64ull << 20;;) {
    while (head.size() < std::min(ready, most)) {
      const std::size_t at = head.size();
      head.resize(std::min<std::uint64_t>(std::min(ready, most), at + (16u << 20)));
      const ssize_t n = ::pread(fd, head.data() + at, head.size() - at, (off_t)at);
      head.resize(at + (n > 0 ? (std::size_t)n : 0));
      if (n <= 0 && errno != EINTR) throw std::runtime_error("cannot read " + part);
    }
    std::istringstream bytes(head);
    try {
      gqt::HeaderResult header = gqt::LoadHeaderStream(bytes);
      gqt::GgufFile f;
      f.alignment = header.alignment;
      f.kv = std::move(header.kv);
      f.tensors = std::move(header.tensors);
      f.shard_paths.push_back(in);
      f.shard_databases.push_back(header.data_base);
      f.open_fd = fd;
      for (const auto& [key, value] : f.kv) {
        if (key == "split.count" && value.scalar_bytes != std::vector<std::uint8_t>{1, 0})
          throw std::runtime_error("a split input cannot be read while it arrives");
      }
      return f;
    } catch (const std::exception&) {
      if (!bytes.fail()) throw;  // not a matter of missing bytes
    }
    if (head.size() == most) {
      most *= 4;
      continue;
    }
    const std::uint64_t more = arriving.WaitForMoreThan(ready);
    if (more <= ready) throw std::runtime_error("the input ends inside its header");
    ready = more;
  }
}

int main(int argc, char** argv) {
  // v0.8: an 8 GiB file-size limit (RLIMIT_FSIZE) must
  // arrive as a failed write -- handled, exit 2 -- instead of killing the
  // process with SIGXFSZ before any cleanup runs.
  std::signal(SIGXFSZ, SIG_IGN);
  const auto t_start = std::chrono::steady_clock::now();
  std::vector<std::string> args(argv + 1, argv + argc);
  if (!args.empty() && args[0] == "census") return CensusMain(args);
  if (!args.empty() && args[0] == "types") return TypesMain(args);
  if (!args.empty() && args[0] == "verify-manifest") return VerifyManifestMain(args);
  bool allow_requantize = false, pure = false, dry_run = false, leave_output = false;
  bool g4_format2 = false;  // G4 files carry superroc.quant.format_version = 2
  std::vector<std::pair<std::string, Type>> overrides;
  std::string in, out, recipe_name, recipe_file;
  std::string imatrix_file;  // Fork imatrix GGUF (weighted ROC encode)
  std::string lora_file;     // Low-rank adapter GGUF merged before encoding
  double lora_scale = 1.0;
  std::string prune_layers;  // Comma/space list of block layers to drop
  // v0.5: --protect files, the fork head flags, trace, manifest.
  std::vector<std::string> protect_files;
  bool protect_allow_unmatched = false;
  bool has_output_type = false, has_token_type = false;
  Type output_tensor_type = 0, token_embedding_type = 0;
  bool tensor_type_trace = false;
  bool show_time = false;
  std::string manifest_file;
  // Joint scale+code post-pass. Default OFF: on MiMo-9B the post-pass
  // lowers per-block weighted MSE by construction but DEGRADES held-out PPL
  // (7.71 -> 8.60), while the imatrix weighting alone beats the fork. The flag
  // remains for the user who wants the weighted-MSE-optimal variant.
  bool post_pass = false;
  // FP4 step set: 1 (types 100/101), 2 (130/131), 3 (132/133) or 4 (134/135).
  // Default 1.
  int steps = 1;
  bool steps_given = false;
  int nthread = 1;
  bool nthread_given = false;
  std::string input_sha256_file;
  std::string input_part;  // --input-part: the input still arrives here
  bool rehash = false;
  std::string like_ref;
  std::string reuse_prev, reuse_manifest;
  bool no_manifest = false;
  // SPEC-FQ3 part 1: --provenance KEY=VALUE (repeatable), kept in
  // command-line order.
  std::vector<std::pair<std::string, std::string>> provenance;
  std::vector<gqt::ExtraKv> sampling;

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "--allow-requantize") allow_requantize = true;
    else if (a == "--pure") pure = true;
    else if (a == "--dry-run") dry_run = true;
    else if (a == "--leave-output-tensor") leave_output = true;
    else if (a == "--recipe-file") {
      if (++i >= args.size()) { std::cerr << "missing --recipe-file value\n"; return 2; }
      recipe_file = args[i];
    }
    else if (a == "--tensor-type") {
      if (++i >= args.size()) { std::cerr << "missing --tensor-type value\n"; return 2; }
      const std::string v = args[i];
      // Split at the LAST '=': v0.5 RULEs may start with '=' (exact match),
      // and tensor names never contain '=', so legacy `name=TYPE` (one '=')
      // splits identically to the old first-'=' split. An empty pattern
      // (`=Q8_0`) keeps its old meaning: substring "" matches every tensor.
      auto eq = v.rfind('=');
      if (eq == std::string::npos) { std::cerr << "bad --tensor-type " << v << "\n"; return 2; }
      auto it = TypeNames().find(v.substr(eq + 1));
      if (it == TypeNames().end()) { std::cerr << "unknown type " << v.substr(eq + 1) << "\n"; return 2; }
      overrides.emplace_back(v.substr(0, eq), it->second);
    }
    else if (a == "--tensor-type-trace") tensor_type_trace = true;
    else if (a == "--protect") {
      if (++i >= args.size()) { std::cerr << "missing --protect value\n"; return 2; }
      protect_files.push_back(args[i]);
    }
    else if (a == "--protect-allow-unmatched") protect_allow_unmatched = true;
    else if (a == "--output-tensor-type") {
      if (++i >= args.size()) { std::cerr << "missing --output-tensor-type value\n"; return 2; }
      auto it = TypeNames().find(args[i]);
      if (it == TypeNames().end()) { std::cerr << "unknown type " << args[i] << "\n"; return 2; }
      output_tensor_type = it->second;
      has_output_type = true;
    }
    else if (a == "--token-embedding-type") {
      if (++i >= args.size()) { std::cerr << "missing --token-embedding-type value\n"; return 2; }
      auto it = TypeNames().find(args[i]);
      if (it == TypeNames().end()) { std::cerr << "unknown type " << args[i] << "\n"; return 2; }
      token_embedding_type = it->second;
      has_token_type = true;
    }
    else if (a == "--manifest") {
      if (++i >= args.size()) { std::cerr << "missing --manifest value\n"; return 2; }
      manifest_file = args[i];
    }
    else if (a == "--time") show_time = true;
    else if (a == "--imatrix") {
      if (++i >= args.size()) { std::cerr << "missing --imatrix value\n"; return 2; }
      imatrix_file = args[i];
    }
    else if (a == "--prune-layers") {
      if (++i >= args.size()) { std::cerr << "missing --prune-layers value\n"; return 2; }
      prune_layers = args[i];
    }
    else if (a == "--lora") {
      if (++i >= args.size()) { std::cerr << "missing --lora value\n"; return 2; }
      lora_file = args[i];
    }
    else if (a == "--lora-scale") {
      if (++i >= args.size()) { std::cerr << "missing --lora-scale value\n"; return 2; }
      try {
        size_t used = 0;
        lora_scale = std::stod(args[i], &used);
        if (used != args[i].size()) throw std::runtime_error("trailing characters");
      } catch (...) {
        std::cerr << "bad --lora-scale value: " << args[i] << "\n"; return 2;
      }
      if (!std::isfinite(lora_scale)) {
        std::cerr << "bad --lora-scale value: " << args[i] << "\n"; return 2;
      }
    }
    else if (a == "--post-pass") post_pass = true;
    else if (a == "--no-post-pass") post_pass = false;
    else if (a == "--steps") {
      if (++i >= args.size()) { std::cerr << "missing --steps value\n"; return 2; }
      if (args[i] == "1") { steps = 1; steps_given = true; }
      else if (args[i] == "2") { steps = 2; steps_given = true; }
      else if (args[i] == "3") { steps = 3; steps_given = true; }
      else if (args[i] == "4") { steps = 4; steps_given = true; }
      else { std::cerr << "bad --steps value: " << args[i] << " (want 1, 2, 3 or 4)\n"; return 2; }
    }
    else if (a == "--input-sha256") {
      if (++i >= args.size()) { std::cerr << "missing --input-sha256 value\n"; return 2; }
      input_sha256_file = args[i];
    }
    else if (a == "--input-part") {
      if (++i >= args.size()) { std::cerr << "missing --input-part value\n"; return 2; }
      input_part = args[i];
    }
    else if (a == "--rehash") rehash = true;
    else if (a == "--like") {
      if (++i >= args.size()) { std::cerr << "missing --like value\n"; return 2; }
      like_ref = args[i];
    }
    else if (a == "--reuse") {
      if (++i >= args.size()) { std::cerr << "missing --reuse value\n"; return 2; }
      reuse_prev = args[i];
    }
    else if (a == "--reuse-manifest") {
      if (++i >= args.size()) { std::cerr << "missing --reuse-manifest value\n"; return 2; }
      reuse_manifest = args[i];
    }
    else if (a == "--no-manifest") no_manifest = true;
    else if (a == "--provenance") {
      if (++i >= args.size()) { std::cerr << "missing --provenance value\n"; return 2; }
      const std::string v = args[i];
      auto eq = v.find('=');
      if (eq == std::string::npos) {
        std::cerr << "bad --provenance " << v << ": want KEY=VALUE\n";
        return 2;
      }
      std::string key = v.substr(0, eq), val = v.substr(eq + 1);
      if (!IsProvenanceKey(key)) {
        std::cerr << "bad --provenance " << v << ": bad key '" << key << "'\n";
        return 2;
      }
      if (!IsProvenanceValue(val)) {
        std::cerr << "bad --provenance " << v << ": bad value for key '" << key << "'\n";
        return 2;
      }
      for (auto& kv : provenance) {
        if (kv.first == key) {
          std::cerr << "bad --provenance " << v << ": duplicate key '" << key << "'\n";
          return 2;
        }
      }
      if (IsProvenanceCollision(key)) {
        std::cerr << "bad --provenance " << v << ": key '" << key
                  << "' collides with a tool-written key\n";
        return 2;
      }
      provenance.emplace_back(key, val);
    }
    else if (a == "--sampling") {
      if (++i >= args.size()) { std::cerr << "missing --sampling value\n"; return 2; }
      const std::string v = args[i];
      const auto eq = v.find('=');
      auto kv = eq == std::string::npos
                    ? std::nullopt
                    : SamplingKv(v.substr(0, eq), v.substr(eq + 1));
      if (!kv || std::any_of(sampling.begin(), sampling.end(),
                             [&](const auto& s) { return s.key == kv->key; })) {
        std::cerr << "bad --sampling " << v << ": want one of temp, top_k, "
                  << "top_p, min_p, penalty_repeat, penalty_last_n once, "
                  << "=NUMBER\n";
        return 2;
      }
      sampling.push_back(std::move(*kv));
    }
    else if (!a.empty() && a[0] == '-' && a != "-") {
      std::cerr << "unknown option: " << a << "\n"; return 2;
    } else {
      if (in.empty()) in = a;
      else if (out.empty()) out = a;
      else if (recipe_name.empty()) recipe_name = a;
      else { nthread = std::atoi(a.c_str()); nthread_given = true; }
    }
  }
  // With --like, RECIPE may be omitted; a lone numeric third positional is threads.
  if (!like_ref.empty() && !recipe_name.empty() && !nthread_given) {
    bool numeric = !recipe_name.empty();
    for (char c : recipe_name) numeric = numeric && (c >= '0' && c <= '9');
    if (numeric) {
      nthread = std::atoi(recipe_name.c_str());
      nthread_given = true;
      recipe_name.clear();
    }
  }
  if (in.empty() || out.empty() || (recipe_name.empty() && like_ref.empty())) {
    std::cerr << "usage: superroc-quant [opts] in.gguf out.gguf RECIPE [nthreads]\n"; return 2;
  }
  if (no_manifest && !manifest_file.empty()) {
    std::cerr << "error: --no-manifest with --manifest\n";
    return 2;
  }
  if (!input_part.empty() && (dry_run || rehash || !reuse_prev.empty())) {
    std::cerr << "error: --input-part does not go with --dry-run, --rehash or --reuse\n";
    return 2;
  }
  // Manifest is always written now (SPEC-FQ1 part 5); default OUT.manifest.json.
  if (!no_manifest && manifest_file.empty()) manifest_file = out + ".manifest.json";
  LikeTable like;
  bool has_like = false;
  if (!like_ref.empty()) {
    try {
      like = LoadLikeRef(like_ref);
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 2;
    }
    has_like = true;
    if (recipe_name.empty()) {
      std::string derived = RecipeNameForFtype(like.file_type, like.format_version);
      if (derived.empty()) {
        std::cerr << "error: --like " << like_ref
                  << " has no file_type and no RECIPE was given\n";
        return 2;
      }
      recipe_name = derived;
      std::cerr << "like: recipe " << recipe_name << " from " << like_ref << "\n";
    }
  }
  Recipe recipe = Recipe::kRocmFp4;
  // First-class EVEN names force --pure (fork: Q4_0_ROCMFP4_EVEN/FAST_EVEN).
  // Handles both the exact "ROCmFP4_EVEN"/"FAST_EVEN" and any legacy
  // "<recipe>_EVEN" alias (which is rejected unless it is one of the EVEN pair
  // or resolves to a known recipe).
  auto pr = PureRecipes().find(recipe_name);
  if (pr != PureRecipes().end()) {
    pure = true;
    recipe = pr->second;
  } else {
    // legacy "<recipe>_EVEN" alias -> pure=true + base recipe
    auto pos = recipe_name.rfind("_EVEN");
    if (pos != std::string::npos && pos + 5 == recipe_name.size()) {
      std::string base = recipe_name.substr(0, pos);
      auto b = RecipeNames().find(base);
      if (b != RecipeNames().end()) { pure = true; recipe = b->second; }
      else { std::cerr << "unknown EVEN base recipe: " << base << "\n"; return 2; }
    } else {
      auto rc = RecipeNames().find(recipe_name);
      if (rc == RecipeNames().end()) { std::cerr << "unknown recipe: " << recipe_name << "\n"; return 2; }
      recipe = rc->second;
    }
  }
  if (!nthread_given) {
    const unsigned hc = std::thread::hardware_concurrency();
    nthread = hc ? (int)hc : 1;
  }
  if (nthread < 1) nthread = 1;
  std::cerr << "threads=" << nthread << "\n";
  if (gqt::IsG4(recipe)) g4_format2 = true;

  // Optional TOML recipe file: load the class->type table and verify it matches
  // the (byte-exact, proven) built-in selection for every category. Recipes are
  // shipped as data in tools/superroc-quant/recipes/*.toml; this both consumes that
  // data and guards against drift.
  if (!recipe_file.empty()) {
    auto tbl = gqt::ParseToml(recipe_file);
    auto get_int = [&](const std::string& k) -> std::int64_t {
      auto it = tbl.find("classes." + k);
      if (it == tbl.end()) return -1;
      try { return std::stoll(it->second); } catch (...) { return -1; }
    };
    // Map every TOML class with a concrete integer type.
    std::map<gqt::Cat, Type> from_toml;
    auto assign = [&](gqt::Cat c, const std::string& key) {
      auto v = get_int(key);
      if (v != -1) from_toml[c] = (Type)v;
    };
    assign(gqt::Cat::kOutput, "output");
    assign(gqt::Cat::kTokenEmbd, "token_embd");
    assign(gqt::Cat::kAttnQkv, "attn_qkv");
    assign(gqt::Cat::kAttnKvB, "attn_kv_b");
    assign(gqt::Cat::kAttnV, "attn_v");
    assign(gqt::Cat::kAttnK, "attn_k");
    assign(gqt::Cat::kAttnQ, "attn_q");
    assign(gqt::Cat::kAttnOut, "attn_out");
    assign(gqt::Cat::kFfnUp, "ffn_up");
    assign(gqt::Cat::kFfnGate, "ffn_gate");
    assign(gqt::Cat::kOther, "other");
    // Step set from the recipe file (top-level `steps = 1`, 2, 3 or 4);
    // an explicit --steps on the command line wins over the file.
    if (!steps_given) {
      auto sit = tbl.find("steps");
      if (sit != tbl.end()) {
        std::int64_t sv = -1;
        try { sv = std::stoll(sit->second); } catch (...) { sv = -1; }
        if (sv < 1 || sv > 4) {
          std::cerr << "recipe-file has a bad steps value: " << sit->second
                    << " (want 1, 2, 3 or 4)\n";
          return 2;
        }
        steps = (int)sv;
      }
    }
    // For class -> type classes with NO layer-position predicate, the built-in
    // per-tensor result equals the TOML class type. Probe each with an
    // arbitrary representative tensor and compare. (Predicate classes —
    // ffn_down, output-vs-embd head, ffn_gate use_more_bits — are pruned below.)
    std::map<gqt::Cat, std::string> probe_name = {
      {gqt::Cat::kAttnQkv, "blk.3.attn_qkv.weight"},
      {gqt::Cat::kAttnV, "blk.3.attn_v.weight"},
      {gqt::Cat::kAttnKvB, "blk.3.attn_kv_b.weight"},
      {gqt::Cat::kAttnK, "blk.3.attn_k.weight"},
      {gqt::Cat::kAttnQ, "blk.3.attn_q.weight"},
      {gqt::Cat::kAttnOut, "blk.3.attn_output.weight"},
      {gqt::Cat::kFfnUp, "blk.3.ffn_up.weight"},
      {gqt::Cat::kOther, "blk.3.custom.weight"},
    };
    int mism = 0;
    for (auto& [cat, nm] : probe_name) {
      auto it = from_toml.find(cat);
      if (it == from_toml.end()) continue;  // not in TOML
      Type builtin = gqt::SelectType(recipe, nm, cat, gqt::RecipeDefault(recipe),
                                     /*ne0*/256, /*n_layer*/24, false, false);
      if (it->second != builtin) {
        std::cerr << "[recipe-file] mismatch " << gqt::CatName(cat) << ": toml="
                  << gqt::TypeName(it->second) << " builtin=" << gqt::TypeName(builtin) << "\n";
        ++mism;
      }
    }
    if (mism) { std::cerr << "recipe-file does not match built-in table\n"; return 2; }
    std::cerr << "recipe-file OK: " << recipe_file << " matches built-in table\n";
  }

  // The post-pass does not know the types of step sets 2, 3 and 4: for them
  // it is skipped, and an explicit --post-pass with --steps 2, 3 or 4 says so
  // here.
  if (steps != 1 && post_pass)
    std::cerr << "post-pass: skipped for steps-" << steps << " types ("
              << (steps == 2 ? "130/131"
                             : steps == 3 ? "132/133" : "134/135")
              << ")\n";

  // v0.8 (F1): every failure below -- input errors, plan errors, pipeline
  // errors -- ends in `return 2` with one stderr line. No escaping exception
  // (no exit 134), no joinable thread left behind (the quantize branch joins
  // everything before any throw can propagate past it).
  try {
  // ---- load ----
  // --input-part: the header is read as soon as it has arrived, each tensor
  // when its bytes have, and nothing is published before the sender's "ok".
  std::unique_ptr<gqt::ArrivingInput> arriving;
  gqt::GgufFile f;
  if (input_part.empty()) {
    f = gqt::LoadGgufStreaming(in);
  } else {
    arriving = std::make_unique<gqt::ArrivingInput>(STDIN_FILENO);
    f = LoadArrivingGguf(input_part, in, *arriving);
  }

  // An explicit --imatrix enables the fork-verbatim weighted ROC encode
  // (types 100/101); the joint post-pass (§2) refines it unless disabled.
  ImatrixMap imatrix;
  std::string imatrix_sha;
  if (!imatrix_file.empty()) {
    imatrix = LoadImatrix(imatrix_file, &imatrix_sha);
    // post_pass stays whatever the CLI set: default true (spec: fused §1+§2),
    // --no-post-pass disables it. Do NOT force it here (that broke isolation).
    std::cerr << "imatrix.sha256=" << imatrix_sha << " post_pass=" << (post_pass ? 1 : 0) << "\n";
  }

  // Parse --prune-layers (comma and/or space separated integers).
  std::vector<int> prune_list;
  if (!prune_layers.empty()) {
    std::stringstream ss(prune_layers);
    std::string tok;
    while (ss >> tok) {
      std::string sub;
      std::stringstream ss2(tok);
      while (std::getline(ss2, sub, ',')) {
        if (sub.empty()) continue;
        try { prune_list.push_back(std::stoi(sub)); }
        catch (...) { std::cerr << "bad --prune-layers value: " << sub << "\n"; return 2; }
      }
    }
    std::sort(prune_list.begin(), prune_list.end());
    prune_list.erase(std::unique(prune_list.begin(), prune_list.end()), prune_list.end());
    std::cerr << "prune: layers ["; for (int x : prune_list) std::cerr << x << " "; std::cerr << "]\n";
  }
  if (!prune_list.empty()) {
    auto layer_of_name = [](const std::string& name) -> int {
      auto p = name.find("blk.");
      if (p == std::string::npos) return -1;
      size_t q = p + 4; long v = 0; bool any = false;
      while (q < name.size() && name[q] >= '0' && name[q] <= '9') { v = v * 10 + (name[q] - '0'); any = true; ++q; }
      return any ? (int)v : -1;
    };
    std::vector<gqt::GgufTensor> kept;
    kept.reserve(f.tensors.size());
    int dropped = 0;
    for (auto& t : f.tensors) {
      int l = layer_of_name(t.name);
      if (l >= 0 && std::find(prune_list.begin(), prune_list.end(), l) != prune_list.end()) {
        ++dropped; continue;
      }
      kept.push_back(std::move(t));
    }
    std::cerr << "prune: dropped " << dropped << " tensors\n";
    f.tensors = std::move(kept);
    int max_blk = 0;
    for (auto& t : f.tensors) {
      int l = layer_of_name(t.name);
      if (l + 1 > max_blk) max_blk = l + 1;
    }
    if (max_blk > 0) {
      for (auto& [k, v] : f.kv) {
        if (k.find("block_count") != std::string::npos && v.scalar_bytes.size() >= 4) {
          std::uint32_t x = (std::uint32_t)max_blk;
          std::memcpy(&v.scalar_bytes[0], &x, 4);
        }
      }
    }
    // The fork's prune rewrites block_count and leaves nextn_predict_layers.
    // On Qwen3.5 that leftover 1 makes the loader treat blk.<n_layer-1> as an
    // MTP block and require blk.<n_layer-1>.nextn.eh_proj, which was pruned
    // with the old last layer. The served file omits the key (default 0).
    // Drop it only when the prune removed every nextn tensor.
    bool any_nextn = false;
    for (const auto& t : f.tensors) {
      if (t.name.find("nextn.") != std::string::npos) any_nextn = true;
    }
    if (!any_nextn) {
      std::vector<std::pair<std::string, gqt::KvValue>> kv2;
      kv2.reserve(f.kv.size());
      for (auto& [k, v] : f.kv) {
        const std::string tail = "nextn_predict_layers";
        if (k.size() >= tail.size() &&
            k.compare(k.size() - tail.size(), tail.size(), tail) == 0) {
          std::cerr << "prune: drop KV " << k
                    << " (no nextn tensors left)\n";
          continue;
        }
        kv2.push_back({k, std::move(v)});
      }
      f.kv = std::move(kv2);
    }
  }

  // When the input was split, the merged single output must drop the
  // split.* KVs (the fork's llama-quantize calls gguf_remove_key on them). On a
  // single file they are absent; harmless no-op otherwise.
  {
    std::vector<std::pair<std::string, gqt::KvValue>> kv2;
    kv2.reserve(f.kv.size());
    for (auto& [k, v] : f.kv) {
      if (k == "split.no" || k == "split.count" || k == "split.tensors.count") continue;
      kv2.push_back({k, v});
    }
    f.kv = std::move(kv2);
  }

  int n_layer = 32;
  for (auto& [k, v] : f.kv) {
    if (k.find("block_count") != std::string::npos && v.scalar_bytes.size() >= 4) {
      std::uint32_t bc = 0; std::memcpy(&bc, v.scalar_bytes.data(), 4);
      n_layer = (int)bc;
      break;
    }
  }
  // Sort tensors like the fork's weight_name_comparer: layer (blk.<N>., -1 for
  // non-blk) ascending, then full name lexicographic. This fixes output order.
  auto layer_of = [](const std::string& name) -> int {
    constexpr const char* pat = "blk.";
    auto p = name.find(pat);
    if (p == std::string::npos) return -1;
    size_t q = p + 4; long v = 0; bool any = false;
    while (q < name.size() && name[q] >= '0' && name[q] <= '9') { v = v * 10 + (name[q] - '0'); any = true; q++; if (q - (p+4) > 9) break; }
    return any ? (int)v : -1;
  };
  std::stable_sort(f.tensors.begin(), f.tensors.end(),
    [&](const gqt::GgufTensor& a, const gqt::GgufTensor& b) {
      int la = layer_of(a.name), lb = layer_of(b.name);
      if (la != lb) return la < lb;
      return a.name < b.name;
    });

  // The adapter is validated against the final (pruned, sorted) tensor list;
  // each of its targets must be present with a fitting shape.
  std::map<std::string, LoraDelta> lora_deltas;
  std::string lora_sha;
  if (!lora_file.empty()) {
    LoraAdapter adapter = LoadLoraAdapter(lora_file, &lora_sha);
    lora_deltas = BuildLoraDeltas(adapter, f, lora_scale);
    char sbuf[64];
    std::snprintf(sbuf, sizeof sbuf, "%g", lora_scale);
    std::cerr << "lora: merged " << lora_deltas.size()
              << " tensors, scale " << sbuf << "\n";
  }

  bool quantize_output = !leave_output;
  bool tied = true;
  for (auto& t : f.tensors) if (t.name == "output.weight") { tied = false; break; }
  bool has_expert = false;
  for (auto& t : f.tensors) if (t.dims.size() >= 3 && t.dims[2] > 1) { has_expert = true; break; }

  // v0.5 rule list: --protect rules (file order) BEFORE --tensor-type rules
  // (command-line order); the first matching rule wins for each tensor.
  std::vector<gqt::Rule> rules;
  for (auto& pf : protect_files) {
    try {
      auto pr = gqt::ParseProtectFile(pf);
      rules.insert(rules.end(), pr.begin(), pr.end());
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 2;
    }
  }
  for (auto& [pat, ov] : overrides) rules.push_back(gqt::ParseRule(pat, ov, "cli"));
  std::vector<std::uint64_t> rule_matches(rules.size(), 0);

  // Fork head flags: --output-tensor-type applies to OUTPUT
  // (exact `output.weight`, plus the fork's NextN mirror
  // `nextn.shared_head_head`), --token-embedding-type to TOKEN_EMBD (exact
  // `token_embd.weight` / `per_layer_token_embd.weight`, plus
  // `nextn.embed_tokens`) — the same categories recipe.hpp ports from the
  // fork. On a tied model (no output.weight) --output-tensor-type is a no-op
  // with a warning (the fork instead routes it to token_embd through
  // its ladder — see docs/superroc-quant.md).
  if (has_output_type && tied) {
    std::cerr << "warning: --output-tensor-type is a no-op on this model "
                 "(tied embeddings: no output.weight)\n";
  }

  Type default_type = gqt::RecipeDefault(recipe);
  std::vector<Type> dst_types(f.tensors.size());
  std::vector<bool> allows(f.tensors.size());
  std::vector<std::string> via(f.tensors.size());  // --tensor-type-trace text

  // Explicit --tensor-type overrides may target tensors that are otherwise
  // gated off. Track
  // which tensors were overridden so they bypass the quantization gate.
  std::vector<bool> tf_overridden(f.tensors.size(), false);
  for (size_t i = 0; i < f.tensors.size(); ++i) {
    auto& t = f.tensors[i];
    std::string name = t.name;
    gqt::Cat cat = gqt::Categorize(name);
    std::uint64_t ne0 = t.dims.empty() ? 0 : t.dims[0];
    // Fork rule: ggml_n_dims(t) < 2 -> never quantize (norms, ssm_a, router
    // shexp, ... are stored with trailing-1 dims and read as 1-D). ggml_n_dims
    // counts dims up through the last dimension > 1.
    int ndims = 0;
    if (!t.dims.empty()) {
      int last_non1 = -1;
      for (int di = 0; di < (int)t.dims.size(); ++di) if (t.dims[di] > 1) last_non1 = di;
      ndims = last_non1 + 1;
    }
    bool allow = gqt::TensorAllowsQuantization(name, quantize_output) && ndims >= 2;
    // Precedence (docs/superroc-quant.md): fork head flags (gated, like the fork)
    // first, then the first matching rule (which bypasses the gate: the superroc
    // extension the router override relies on), then the recipe ladder.
    bool head_hit = false;
    Type dst = t.type;
    if (allow) {
      if (has_output_type && !tied && cat == gqt::Cat::kOutput) {
        dst = output_tensor_type;
        head_hit = true;
        via[i] = "via --output-tensor-type";
      } else if (has_token_type && cat == gqt::Cat::kTokenEmbd) {
        dst = token_embedding_type;
        head_hit = true;
        via[i] = "via --token-embedding-type";
      }
    }
    if (head_hit) {
      allows[i] = true;
      dst_types[i] = dst;
      tf_overridden[i] = true;
      continue;
    }
    bool overridden = false;
    for (auto& r : rules)
      if (r.Matches(name)) { dst = r.type; overridden = true; via[i] = "via rule '" + r.text + "' " + r.source; break; }
    tf_overridden[i] = overridden;
    if (overridden) {
      // A manual override always wins over the standard ladder; it also unlocks
      // tensors the recipe normally leaves alone (router, output, norms...).
      allows[i] = true;
      dst_types[i] = dst;
    } else if (has_like && !pure) {
      // --like replaces the recipe ladder (--tensor-type rules above still win).
      auto lit = like.types.find(name);
      if (lit != like.types.end()) {
        allows[i] = true;
        dst_types[i] = lit->second;
        via[i] = "via like";
      } else {
        std::string donor = LikeDonor(name, like.types);
        if (donor.empty()) {
          std::cerr << "error: --like " << like_ref << ": tensor '" << name
                    << "' not in reference and no lower blk donor\n";
          return 2;
        }
        Type dt = like.types.find(donor)->second;
        std::cerr << "like: " << name << " missing, using " << donor
                  << " type " << gqt::TypeName(dt) << "\n";
        allows[i] = true;
        dst_types[i] = dt;
        via[i] = "via like(" + donor + ")";
      }
    } else {
      allows[i] = allow;
      if (!allow) { dst_types[i] = t.type; via[i] = "via kept"; }
      else if (pure) { dst_types[i] = default_type; via[i] = "via recipe(pure)"; }
      else { dst_types[i] = gqt::SelectType(recipe, name, cat, default_type, ne0, n_layer, has_expert, tied); via[i] = "via recipe"; }
    }
  }

  // Match counts per rule (name matches, regardless of precedence: a rule that
  // matches but loses to an earlier rule still counts as matching). A
  // --protect rule matching zero tensors is an error unless
  // --protect-allow-unmatched; CLI rules keep the old silent behavior.
  for (size_t r = 0; r < rules.size(); ++r)
    for (auto& t : f.tensors)
      if (rules[r].Matches(t.name)) rule_matches[r]++;
  {
    bool fail = false;
    for (size_t r = 0; r < rules.size(); ++r) {
      if (rule_matches[r] != 0) continue;
      if (rules[r].source.compare(0, 8, "protect:") != 0) continue;
      if (protect_allow_unmatched) {
        std::cerr << "protect: rule '" << rules[r].text << "' (" << rules[r].source
                  << ") matched 0 tensors (allowed by --protect-allow-unmatched)\n";
      } else {
        std::cerr << "error: --protect rule '" << rules[r].text << "' ("
                  << rules[r].source << ") matched 0 tensors\n";
        fail = true;
      }
    }
    if (fail) return 2;
  }

  // ---- v0.6 plan pre-pass (serial, tensor order) ----
  // encode_one's per-tensor decisions (kept vs encode, source support,
  // imatrix lookup, output sizes) run here, in the same order and with the
  // same throws, so the header -- and hence every output offset -- is known
  // before the first byte is encoded. Throw order within a tensor matches
  // v0.5 exactly: kept-checks, source support, RowSize, imatrix size.
  using Clock = std::chrono::steady_clock;
  auto tlog = [&](const std::string& stage, double s) {
    if (!show_time) return;
    char b[160];
    std::snprintf(b, sizeof b, "[time] %s=%.2fs", stage.c_str(), s);
    std::cerr << b << "\n";
  };
  struct TensorPlan {
    bool encode = false;  // false => kept (output payload = source raw)
    std::uint64_t ne0 = 0, nrows = 0, rowb = 0, out_size = 0;
    std::uint64_t ne1 = 1, ne2 = 1;
    const float* irow = nullptr;  // imatrix weights (ne0*ne2), or null
    const LoraDelta* lora = nullptr;  // adapter delta for this tensor, or null
  };
  std::vector<TensorPlan> plans(f.tensors.size());
  std::string unreadable;  // a quantized source that cannot be read back
  for (size_t i = 0; i < f.tensors.size(); ++i) {
    auto& t = f.tensors[i];
    TensorPlan p;
    Type dt = dst_types[i];
    auto lora_it = lora_deltas.find(t.name);
    const LoraDelta* lora =
        lora_it == lora_deltas.end() ? nullptr : &lora_it->second;
    // A tensor with an adapter delta always encodes, even at its own type:
    // keeping its raw payload would silently drop the merge.
    if ((dt == t.type || !allows[i]) && !lora) { p.out_size = t.size_bytes; plans[i] = p; continue; }
    std::uint64_t ne0 = t.dims[0], nrows = 1;
    for (size_t d = 1; d < t.dims.size(); ++d) nrows *= t.dims[d];
    if (nrows == 0) { p.out_size = t.size_bytes; plans[i] = p; continue; }
    if (!(t.type == (Type)0 || t.type == (Type)1 || t.type == (Type)30)) {
      // A merge needs the float rows; a quantized source cannot supply them.
      if (lora)
        throw std::runtime_error("lora: cannot merge into " + t.name +
                                 ": source tensor type " +
                                 std::to_string((int)t.type) +
                                 " not supported (need F32/F16/BF16 source)");
      // Same rethrow the old encode_one catch performed for an unsupported
      // source (e.g. quantized input without --allow-requantize).
      // With it, Q8_0 rows are read back and encoded again. Any other
      // quantized source is refused: its bytes cannot stand under a new type.
      // That refusal waits until the step sets have been compared below, whose
      // message says more.
      if (!allow_requantize)
        throw std::runtime_error("source tensor type " + std::to_string((int)t.type) +
                                 " not supported (need F32/F16/BF16 source)");
      if (t.type != (Type)8 || ne0 % 32 != 0) {
        if (unreadable.empty())
          unreadable = "source tensor type " + std::to_string((int)t.type) +
                       " not supported (need F32/F16/BF16 source or Q8_0)";
        p.out_size = t.size_bytes; plans[i] = p; continue;
      }
    }
    // v0.8 (F4): a float-to-float request the tool cannot do exactly is
    // rejected here -- on the dry-run AND the real path (this pre-pass runs
    // for both, so the message and the exit-2 are identical). The two exact
    // widenings (F16/BF16 -> F32) encode; the recipe's own F16 shape fallback
    // (fork-exact, e.g. ple_conv1d with ne0=4 on real Qwen rosters) still
    // applies; an explicitly requested lossy float conversion (rules, head
    // flags) does not. Same-type keeps continued above; the source is float
    // (checked just above), so only the destination needs testing. A
    // same-type destination is not a conversion at all: it is a merged tensor
    // re-encoding at its own type after the delta was added in f32.
    {
      const bool dst_float = (dt == (Type)0 || dt == (Type)1 || dt == (Type)30);
      const bool widening =
          (dt == (Type)0 && (t.type == (Type)1 || t.type == (Type)30));
      const bool recipe_selected = via[i].compare(0, 10, "via recipe") == 0;
      if (dst_float && dt != t.type && !widening && !recipe_selected)
        throw std::runtime_error("unsupported float conversion " +
                                 gqt::TypeName(t.type) + " -> " +
                                 gqt::TypeName(dt) + " for " + t.name +
                                 " (only the exact F16 -> F32 and BF16 -> F32 "
                                 "widenings are supported)");
    }
    p.encode = true;
    p.lora = lora;
    p.ne0 = ne0; p.nrows = nrows;
    p.ne1 = t.dims.size() > 1 ? t.dims[1] : 1;
    p.ne2 = t.dims.size() > 2 ? t.dims[2] : 1;
    p.rowb = gqt::RowSize(dt, ne0);
    // Look up this tensor's imatrix row(s). The fork requires the
    // imatrix entry length to be ne[0]*ne[2]; expert i03 (over ne[2]) uses the
    // weight vector e[i03*ne0 ..] applied to the ne[1] rows of that expert.
    if (!imatrix.empty()) {
      auto it = imatrix.find(t.name);
      if (it != imatrix.end()) {
        if (it->second.size() == (size_t)(ne0 * p.ne2)) {
          p.irow = it->second.data();
        } else {
          // Hardening (fork llama-quant.cpp:1605-1615): a size-mismatched
          // imatrix entry is a serious error — most of the model would silently
          // quantize unweighted. The fork throws, except token_embd which always
          // triggers the mismatch and is deliberately ignored (stays unweighted).
          const bool is_tok = t.name == "token_embd.weight" ||
                              t.name == "per_layer_token_embd.weight";
          if (!is_tok)
            throw std::runtime_error("imatrix size " +
                std::to_string(it->second.size()) + " is different from tensor size " +
                std::to_string((size_t)(ne0 * p.ne2)) + " for " + t.name);
          // token_embd: irow stays null -> unweighted, matching the fork.
        }
      }
    }
    p.out_size = p.rowb * nrows;
    plans[i] = p;
  }
  std::vector<std::uint64_t> out_sizes(f.tensors.size());
  std::uint64_t total = 0;
  for (size_t i = 0; i < f.tensors.size(); ++i) {
    out_sizes[i] = plans[i].out_size;
    total += out_sizes[i];
  }
  // Step set 2, 3 or 4, one pass over the final type list: every encoded
  // tensor at 100 or 101 is written as 130 or 131 (set 3: 132 or 133, set 4:
  // 134 or 135). Kept payloads
  // (copied or reused bytes) stay as they are. A file holds one set only:
  // refuse when two sets would meet in one file.
  if (steps != 1) {
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      if (!plans[i].encode) continue;
      if (dst_types[i] == (Type)100) dst_types[i] = (Type)(126 + 2 * steps);
      else if (dst_types[i] == (Type)101) dst_types[i] = (Type)(127 + 2 * steps);
    }
  }
  {
    bool has[4] = {false, false, false, false};
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      Type disk = plans[i].encode ? dst_types[i] : f.tensors[i].type;
      if (disk == (Type)100 || disk == (Type)101) has[0] = true;
      if (disk == (Type)130 || disk == (Type)131) has[1] = true;
      if (disk == (Type)132 || disk == (Type)133) has[2] = true;
      if (disk == (Type)134 || disk == (Type)135) has[3] = true;
    }
    if (has[0] + has[1] + has[2] + has[3] > 1) {
      std::cerr << "error: model mixes fp4 step sets"
                << (has[0] ? " 1 (types 100/101)" : "")
                << (has[1] ? " 2 (types 130/131)" : "")
                << (has[2] ? " 3 (types 132/133)" : "")
                << (has[3] ? " 4 (types 134/135)" : "")
                << "; a file holds one set only\n";
      return 2;
    }
    // Types taken from a reference file or a rule may name set 2, 3 or 4
    // directly: the file's own record says so too.
    if (has[1]) steps = 2;
    if (has[2]) steps = 3;
    if (has[3]) steps = 4;
  }
  if (!unreadable.empty()) throw std::runtime_error(unreadable);
  const auto t_load_end = Clock::now();
  tlog("header_read", std::chrono::duration<double>(t_load_end - t_start).count());

  // ---- report table (identical format in dry-run and real runs) ----
  // Sizes come from the pre-pass; the pipeline writes exactly out_sizes[i]
  // bytes per tensor, so this table matches a real run's byte for byte.
  auto print_table = [&]() {
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      if (tensor_type_trace) {
        std::printf("%-40s %-8s -> %-8s  %8llu -> %8llu bytes  %s\n",
                    f.tensors[i].name.c_str(), gqt::TypeName(f.tensors[i].type).c_str(),
                    gqt::TypeName(dst_types[i]).c_str(),
                    (unsigned long long)f.tensors[i].size_bytes,
                    (unsigned long long)out_sizes[i], via[i].c_str());
      } else {
        std::printf("%-40s %-8s -> %-8s  %8llu -> %8llu bytes\n",
                    f.tensors[i].name.c_str(), gqt::TypeName(f.tensors[i].type).c_str(),
                    gqt::TypeName(dst_types[i]).c_str(),
                    (unsigned long long)f.tensors[i].size_bytes,
                    (unsigned long long)out_sizes[i]);
      }
    }
    std::printf("total data bytes: %llu\n", (unsigned long long)total);
  };

  // ---- write ----
  std::vector<gqt::ExtraKv> extra;
  { gqt::ExtraKv e; e.key = "superroc.quant.tool"; e.v.type = gqt::ValType::kString;
    e.v.str = ToolVersionForManifest(); extra.push_back(e); }
  { gqt::ExtraKv e; e.key = "superroc.quant.recipe"; e.v.type = gqt::ValType::kString;
    e.v.str = recipe_name; extra.push_back(e); }
  { gqt::ExtraKv e; e.key = "superroc.quant.format_version"; e.v.type = gqt::ValType::kUint32;
    // G4 files (split-scale-plane types 120/121) are format v2; classical ROC
    // recipes keep v1.
    std::uint32_t x = g4_format2 ? 2u : 1u;
    e.v.scalar_bytes.assign((std::uint8_t*)&x, (std::uint8_t*)&x + 4);
    extra.push_back(e); }
  // Step set 2 only: records which step set the 4-bit types use.
  if (steps != 1) {
    gqt::ExtraKv e; e.key = "superroc.quant.fp4_steps"; e.v.type = gqt::ValType::kUint32;
    std::uint32_t x = (std::uint32_t)steps;
    e.v.scalar_bytes.assign((std::uint8_t*)&x, (std::uint8_t*)&x + 4);
    extra.push_back(e);
  }
  // Imatrix provenance (exact bytes) + encoder settings, so any weighted
  // output is reproducible. Only written when --imatrix was given.
  if (!imatrix_sha.empty()) {
    { gqt::ExtraKv e; e.key = "superroc.quant.imatrix.sha256"; e.v.type = gqt::ValType::kString;
      e.v.str = imatrix_sha; extra.push_back(e); }
    { gqt::ExtraKv e; e.key = "superroc.quant.post_pass"; e.v.type = gqt::ValType::kString;
      e.v.str = post_pass ? "joint-scale-code" : "off"; extra.push_back(e); }
    { gqt::ExtraKv e; e.key = "superroc.quant.imatrix.source";
      e.v.type = gqt::ValType::kString;
      e.v.str = ImatrixName(imatrix_file); extra.push_back(e); }
  }
  // Adapter merge provenance: the adapter file name, its exact bytes, and
  // the requested scale, so a merged output stays reproducible.
  if (!lora_file.empty()) {
    std::string base = lora_file;
    auto slash = base.find_last_of('/');
    if (slash != std::string::npos) base = base.substr(slash + 1);
    { gqt::ExtraKv e; e.key = "superroc.lora.source"; e.v.type = gqt::ValType::kString;
      e.v.str = base; extra.push_back(e); }
    { gqt::ExtraKv e; e.key = "superroc.lora.sha256"; e.v.type = gqt::ValType::kString;
      e.v.str = lora_sha; extra.push_back(e); }
    { gqt::ExtraKv e; e.key = "superroc.lora.scale"; e.v.type = gqt::ValType::kFloat32;
      float x = (float)lora_scale;
      e.v.scalar_bytes.assign((std::uint8_t*)&x, (std::uint8_t*)&x + 4);
      extra.push_back(e); }
  }
  // v0.5: the fork head flags are recorded so the receipt is reproducible.
  // Only written when the flag was given (like the imatrix keys above).
  if (has_output_type) {
    gqt::ExtraKv e; e.key = "superroc.quant.output_tensor_type";
    e.v.type = gqt::ValType::kString;
    e.v.str = gqt::TypeName(output_tensor_type); extra.push_back(e);
  }
  if (has_token_type) {
    gqt::ExtraKv e; e.key = "superroc.quant.token_embedding_type";
    e.v.type = gqt::ValType::kString;
    e.v.str = gqt::TypeName(token_embedding_type); extra.push_back(e);
  }
  if (has_like) {
    gqt::ExtraKv e; e.key = "superroc.quant.like";
    e.v.type = gqt::ValType::kString;
    e.v.str = like.sha; extra.push_back(e);
  }
  // SPEC-FQ3 part 1: user provenance, in command-line order, after every
  // superroc.quant.* key the tool writes itself. Empty when the flag is
  // absent, so outputs without the flag are byte-identical to before.
  for (auto& kv : provenance) {
    gqt::ExtraKv e;
    e.key = "superroc.quant." + kv.first;
    e.v.type = gqt::ValType::kString;
    e.v.str = kv.second;
    extra.push_back(e);
  }
  // What the source says itself stays.
  for (auto& kv : sampling) {
    if (std::none_of(f.kv.begin(), f.kv.end(),
                     [&](const auto& own) { return own.first == kv.key; }))
      extra.push_back(kv);
  }

  // G4 recipes write file_type = their STRIX base (105/106); the g4 recipe is
  // recorded in superroc.quant.recipe + format_version 2.
  std::uint32_t out_ftype = (std::uint32_t)recipe;
  if (g4_format2) out_ftype = (recipe == gqt::Recipe::kG4Strix) ? 105u : 106u;

  if (!dry_run) {
    // The writer opens `out` while the fetch thread still reads the input,
    // so out must not be the input (v0.5 read everything first and got away
    // with it; streaming would corrupt the input mid-read).
    for (auto& p : f.shard_paths) {
      bool same = (p == out);
      if (!same) {
        struct stat sa, sb;
        same = (!stat(p.c_str(), &sa) && !stat(out.c_str(), &sb) &&
                sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino);
      }
      if (same) { std::cerr << "error: output is an input shard: " << out << "\n"; return 2; }
    }
    // v0.8 (F1): fail fast when the output path is a directory (the rename
    // below could never publish over it); exit 2, nothing created.
    {
      struct stat dost;
      if (!stat(out.c_str(), &dost) && S_ISDIR(dost.st_mode)) {
        std::cerr << "error: output is a directory: " << out << "\n";
        return 2;
      }
    }
  }

  // ---- input hashes (side stream, --manifest only) ----
  // One thread per shard, each a sequential pass over its own shard: the
  // shards hash in parallel with each other and with the encode, instead of
  // v0.5's serial post-pass. Same bytes hashed, same hexes out.
  // SPEC-FQ1 part 3: --input-sha256 FILE supplies "sha256  basename" lines
  // (source "given", no hashing for listed shards); otherwise a cache in
  // $XDG_CACHE_HOME or ~/.cache/superroc/quant-hash.json keyed by
  // device/inode/size/mtime-ns supplies "source":"cache"; --rehash ignores
  // both; otherwise hash as today ("source":"hashed").
  struct HashedFile {
    std::string path, sha, source = "none";
    std::uint64_t bytes = 0;
  };
  std::vector<HashedFile> inputs(f.shard_paths.size());
  std::vector<double> hash_wall(f.shard_paths.size(), 0.0);
  // v0.9 (F6): the threads live in an RAII joiner so every return path joins
  // them (a bare vector + lambda relied on each branch remembering to join).
  HashThreadJoiner hashes;
  hashes.Errors().resize(f.shard_paths.size());
  std::map<std::string, std::string> given_map;
  if (!input_sha256_file.empty() && !rehash && !manifest_file.empty()) {
    given_map = LoadGivenShaFile(input_sha256_file);
  }
  std::string cache_path;
  std::map<std::string, std::string> cache_map;
  if (!manifest_file.empty()) {
    cache_path = HashCachePath();
    if (!rehash && !cache_path.empty()) cache_map = LoadHashCache(cache_path);
  }
  std::map<std::string, std::string> cache_updates;
  // A dry-run is header-only: sizes come from the pre-pass and stat, never
  // from a content read, so no input hashing even with --manifest (the
  // manifest records sizes with sha256 null and says so; see hash_note).
  // Given/cache values are still usable without any read.
  if (!manifest_file.empty() && !dry_run) {
    for (size_t s = 0; s < f.shard_paths.size(); ++s) {
      inputs[s].path = f.shard_paths[s];
      std::string bn = BaseNameOf(f.shard_paths[s]);
      auto git = given_map.find(bn);
      if (git != given_map.end()) {
        HashCacheKey k;
        std::uint64_t sz = 0;
        if (StatCacheKey(f.shard_paths[s], k, sz)) {
          inputs[s].bytes = sz;
          cache_updates[k.Str()] = git->second;
        }
        inputs[s].sha = git->second;
        inputs[s].source = "given";
        continue;
      }
      HashCacheKey k;
      std::uint64_t sz = 0;
      if (StatCacheKey(f.shard_paths[s], k, sz)) {
        auto cit = cache_map.find(k.Str());
        if (cit != cache_map.end()) {
          inputs[s].bytes = sz;
          inputs[s].sha = cit->second;
          inputs[s].source = "cache";
          continue;
        }
      }
      if (arriving != nullptr) {
        throw std::runtime_error("--input-part needs the input's hash: name it with --input-sha256, or use --no-manifest");
      }
      inputs[s].source = "hashed";
      hashes.Add(std::thread([&, s]() {
        try {
          auto h0 = Clock::now();
          inputs[s].sha = gqt::Sha256File(f.shard_paths[s], &inputs[s].bytes);
          hash_wall[s] = std::chrono::duration<double>(Clock::now() - h0).count();
        } catch (...) {
          hashes.Errors()[s] = std::current_exception();
        }
      }));
    }
  }
  // Dry-run is header-only and deterministic: sizes from stat, sha null,
  // unless --input-sha256 explicitly supplies a value (no read needed).
  // The cache is not consulted here (a dry run must not depend on cache
  // state; real runs populate it).
  if (!manifest_file.empty() && dry_run) {
    for (size_t s = 0; s < f.shard_paths.size(); ++s) {
      inputs[s].path = f.shard_paths[s];
      struct stat stb;
      if (!stat(f.shard_paths[s].c_str(), &stb))
        inputs[s].bytes = (std::uint64_t)stb.st_size;
      std::string bn = BaseNameOf(f.shard_paths[s]);
      auto git = given_map.find(bn);
      if (git != given_map.end()) {
        inputs[s].sha = git->second;
        inputs[s].source = "given";
        continue;
      }
      inputs[s].source = "none";
    }
  }
  HashedFile outh;
  outh.path = out;
  // SPEC-FQ3 part 2: fetch/encode/write wall split. The pipeline stages
  // overlap (fetch thread reads ahead while the pool encodes and this thread
  // writes), so the parts do not sum to the wall time; each is the wall time
  // spent in that stage. Set after the pipeline; zero on the dry-run path.
  std::atomic<std::uint64_t> fetch_ns{0}, write_ns{0};
  double encode_wall_s = 0.0, output_write_s = 0.0;

  // The receipt JSON. Built once per run, before any publish,
  // so the manifest is durable before either final name appears.
  auto BuildManifestJson = [&]() -> std::string {
    const double wall_s =
        std::chrono::duration<double>(Clock::now() - t_start).count();
    double hash_s = 0.0;
    for (double w : hash_wall) hash_s = std::max(hash_s, w);
    tlog("input_hash", hash_s);
    // Per-family OUTPUT type table (all tensors, incl. kept 1-D at source).
    std::map<std::string, std::map<std::string, std::uint64_t>> fam;
    std::uint64_t out_elems = 0;
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      fam[gqt::CensusFamily(f.tensors[i].name)][gqt::TypeName(dst_types[i])]++;
      std::uint64_t e = 1;
      for (auto d : f.tensors[i].dims) e *= d;
      out_elems += e;
    }
    double out_bpw = 0.0;
    if (!dry_run && out_elems) out_bpw = 8.0 * (double)total / (double)out_elems;
    std::ostringstream mf;
    mf << "{\n";
    mf << "  \"tool\": \"" << gqt::JsonEscape(ToolVersionForManifest()) << "\",\n";
    mf << "  \"encoder\": \"" << gqt::JsonEscape(kEncoderId) << "\",\n";
    mf << "  \"recipe\": \"" << gqt::JsonEscape(recipe_name) << "\",\n";
    mf << "  \"recipe_ftype\": " << out_ftype << ",\n";
    mf << "  \"pure\": " << (pure ? "true" : "false") << ",\n";
    mf << "  \"dry_run\": " << (dry_run ? "true" : "false") << ",\n";
    mf << "  \"threads\": " << nthread << ",\n";
    {
      char b[64];
      std::snprintf(b, sizeof b, "  \"wall_seconds\": %.2f,\n", wall_s);
      mf << b;
      std::snprintf(b, sizeof b, "  \"hash_seconds\": %.2f,\n", hash_s);
      mf << b;
      double fetch_s = (double)fetch_ns.load() / 1e9;
      double write_s = output_write_s > 0.0
                           ? output_write_s
                           : (double)write_ns.load() / 1e9;
      char sb[160];
      std::snprintf(sb, sizeof sb,
                    "  \"seconds\": {\"fetch\": %.2f, \"encode\": %.2f, "
                    "\"write\": %.2f, \"hash\": %.2f},\n",
                    fetch_s, encode_wall_s, write_s, hash_s);
      mf << sb;
    }
    mf << "  \"inputs\": [";
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (i) mf << ",";
      mf << "\n    {\"path\": \"" << gqt::JsonEscape(inputs[i].path)
         << "\", \"sha256\": ";
      if (inputs[i].sha.empty())
        mf << "null";
      else
        mf << "\"" << inputs[i].sha << "\"";
      mf << ", \"bytes\": " << inputs[i].bytes << ", \"source\": \""
         << gqt::JsonEscape(inputs[i].source) << "\"}";
    }
    mf << (inputs.empty() ? "],\n" : "\n  ],\n");
    if (dry_run)
      mf << "  \"hash_note\": \"dry-run is header-only: input sizes from stat, "
            "sha256 not computed\",\n";
    if (imatrix_file.empty()) {
      mf << "  \"imatrix\": null,\n";
    } else {
      mf << "  \"imatrix\": {\"path\": \"" << gqt::JsonEscape(imatrix_file)
         << "\", \"sha256\": \"" << imatrix_sha << "\"},\n";
    }
    if (lora_file.empty()) {
      mf << "  \"lora\": null,\n";
    } else {
      char lb[64];
      std::snprintf(lb, sizeof lb, "%.6g", lora_scale);
      mf << "  \"lora\": {\"path\": \"" << gqt::JsonEscape(lora_file)
         << "\", \"sha256\": \"" << lora_sha << "\", \"scale\": " << lb << "},\n";
    }
    if (!has_like) {
      mf << "  \"like\": null,\n";
    } else {
      mf << "  \"like\": {\"path\": \"" << gqt::JsonEscape(like_ref)
         << "\", \"sha256\": \"" << like.sha << "\"},\n";
    }
    mf << "  \"prune_layers\": [";
    for (size_t i = 0; i < prune_list.size(); ++i) {
      if (i) mf << ", ";
      mf << prune_list[i];
    }
    mf << "],\n";
    mf << "  \"post_pass\": \"" << (post_pass ? "joint-scale-code" : "off") << "\",\n";
    mf << "  \"head_flags\": {\"output_tensor_type\": "
       << (has_output_type ? ("\"" + gqt::TypeName(output_tensor_type) + "\"") : "null")
       << ", \"token_embedding_type\": "
       << (has_token_type ? ("\"" + gqt::TypeName(token_embedding_type) + "\"") : "null")
       << "},\n";
    // SPEC-FQ3 parts 1-2: user provenance (KEY -> VALUE, command-line order)
    // and the full superroc.quant.* header inventory verify-manifest checks.
    mf << "  \"provenance\": {";
    for (size_t i = 0; i < provenance.size(); ++i) {
      if (i) mf << ",";
      mf << "\n    \"" << gqt::JsonEscape(provenance[i].first) << "\": \""
         << gqt::JsonEscape(provenance[i].second) << "\"";
    }
    mf << (provenance.empty() ? "},\n" : "\n  },\n");
    {
      std::uint32_t fmtv = g4_format2 ? 2u : 1u;
      mf << "  \"quant_keys\": {\n";
      mf << "    \"superroc.quant.tool\": \"" << gqt::JsonEscape(ToolVersionForManifest()) << "\",\n";
      mf << "    \"superroc.quant.recipe\": \"" << gqt::JsonEscape(recipe_name) << "\",\n";
      mf << "    \"superroc.quant.format_version\": " << fmtv;
      if (steps != 1) mf << ",\n    \"superroc.quant.fp4_steps\": " << steps;
      if (!imatrix_sha.empty()) {
        mf << ",\n    \"superroc.quant.imatrix.sha256\": \"" << imatrix_sha << "\",";
        mf << "\n    \"superroc.quant.post_pass\": \"" << (post_pass ? "joint-scale-code" : "off") << "\",";
        mf << "\n    \"superroc.quant.imatrix.source\": \"" << gqt::JsonEscape(ImatrixName(imatrix_file)) << "\"";
      }
      if (has_output_type)
        mf << ",\n    \"superroc.quant.output_tensor_type\": \"" << gqt::TypeName(output_tensor_type) << "\"";
      if (has_token_type)
        mf << ",\n    \"superroc.quant.token_embedding_type\": \"" << gqt::TypeName(token_embedding_type) << "\"";
      if (has_like) mf << ",\n    \"superroc.quant.like\": \"" << like.sha << "\"";
      for (auto& kv : provenance)
        mf << ",\n    \"superroc.quant." << gqt::JsonEscape(kv.first) << "\": \""
           << gqt::JsonEscape(kv.second) << "\"";
      mf << "\n  },\n";
    }
    mf << "  \"rules\": [";
    for (size_t i = 0; i < rules.size(); ++i) {
      if (i) mf << ",";
      mf << "\n    {\"rule\": \"" << gqt::JsonEscape(rules[i].text)
         << "\", \"source\": \"" << gqt::JsonEscape(rules[i].source)
         << "\", \"kind\": \"" << gqt::RuleKindName(rules[i].kind)
         << "\", \"type\": \"" << gqt::TypeName(rules[i].type)
         << "\", \"matches\": " << rule_matches[i] << "}";
    }
    mf << (rules.empty() ? "],\n" : "\n  ],\n");
    mf << "  \"families\": {";
    {
      bool first = true;
      for (auto& [fn, tm] : fam) {
        if (!first) mf << ",";
        first = false;
        mf << "\n    \"" << gqt::JsonEscape(fn) << "\": {";
        bool f2 = true;
        for (auto& [tn, n] : tm) {
          if (!f2) mf << ",";
          f2 = false;
          mf << "\"" << gqt::JsonEscape(tn) << "\": " << n;
        }
        mf << "}";
      }
    }
    mf << (fam.empty() ? "},\n" : "\n  },\n");
    if (dry_run) {
      mf << "  \"output\": null,\n";
    } else {
      mf << "  \"output\": {\"path\": \"" << gqt::JsonEscape(out)
         << "\", \"sha256\": \"" << outh.sha << "\", \"bytes\": " << outh.bytes
         << ", \"tensors\": " << f.tensors.size() << ", \"data_bytes\": " << total;
      char b[64];
      std::snprintf(b, sizeof b, ", \"bpw\": %.4f},\n", out_bpw);
      mf << b;
    }
    mf << "  \"tensors\": " << f.tensors.size() << ",\n";
    mf << "  \"tensor_table\": [";
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      if (i) mf << ",";
      mf << "\n    {\"name\": \"" << gqt::JsonEscape(f.tensors[i].name)
         << "\", \"dims\": [";
      for (size_t d = 0; d < f.tensors[i].dims.size(); ++d) {
        if (d) mf << ", ";
        mf << f.tensors[i].dims[d];
      }
      mf << "], \"source\": \"" << gqt::TypeName(f.tensors[i].type)
         << "\", \"target\": \"" << gqt::TypeName(dst_types[i]) << "\"}";
    }
    mf << (f.tensors.empty() ? "]\n" : "\n  ]\n");
    mf << "}\n";
    return mf.str();
  };

  if (dry_run) {
    // Sizes only: no tensor reads past the headers, no encode. The table is
    // identical to a real run's (same pre-pass, same printf).
    print_table();
    std::cerr << "dry-run: nothing written\n";
    // v0.9: a dry-run manifest is published atomically too
    // (partial -> fsync -> rename -> dir fsync), and a failure is `error:`+2.
    if (!manifest_file.empty()) {
      try {
        std::string js = BuildManifestJson();
        const std::string mpart =
            manifest_file + ".partial." + std::to_string((long)::getpid());
        {
          std::ofstream mfo(mpart, std::ios::binary);
          if (!mfo)
            throw std::runtime_error("cannot write manifest partial " + mpart +
                                     ": " + std::strerror(errno));
          mfo << js;
          mfo.flush();
          mfo.close();
          if (!mfo)
            throw std::runtime_error("cannot write manifest partial " + mpart);
        }
        FsyncPath(mpart, "manifest partial");
        if (::rename(mpart.c_str(), manifest_file.c_str()) != 0)
          throw std::runtime_error("cannot rename " + mpart + " to " +
                                   manifest_file + ": " + std::strerror(errno));
        FsyncDirOnce(DirName(manifest_file));
        std::cerr << "wrote " << manifest_file << "\n";
      } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
      } catch (...) {
        std::cerr << "error: unknown failure\n";
        return 2;
      }
    }
  } else {
    // ---- SPEC-FQ1 part 5: --reuse evaluation (before pipeline) ----
    std::vector<bool> reuse_flag(f.tensors.size(), false);
    std::vector<int> reuse_prev_idx(f.tensors.size(), -1);
    gqt::GgufFile prev_f;
    if (!reuse_prev.empty()) {
      // Need input hashes now (they otherwise run concurrently with encode).
      try {
        hashes.Join();
      } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
      } catch (...) {
        std::cerr << "error: input hash failed\n";
        return 2;
      }
      std::string rman =
          reuse_manifest.empty() ? (reuse_prev + ".manifest.json") : reuse_manifest;
      std::string prev_js;
      {
        std::ifstream rf(rman, std::ios::binary);
        if (rf) prev_js.assign((std::istreambuf_iterator<char>(rf)),
                               std::istreambuf_iterator<char>());
      }
      bool ok = !prev_js.empty();
      std::string why;
      std::vector<std::string> prev_shas;
      std::map<std::string, JsonTensorEntry> prev_tab;
      if (ok) {
        bool efound = false;
        std::string enc = JsonStringField(prev_js, "encoder", efound);
        if (!efound || enc != kEncoderId) {
          ok = false;
          why = "encoder";
        }
      }
      if (ok) {
        prev_shas = JsonInputShas(prev_js);
        if (prev_shas.size() != inputs.size()) {
          ok = false;
          why = "inputs";
        } else {
          for (size_t s = 0; s < inputs.size(); ++s) {
            if (inputs[s].sha.empty() || prev_shas[s] != inputs[s].sha) {
              ok = false;
              why = "inputs";
              break;
            }
          }
        }
      }
      if (ok) {
        if (prev_js.find("\"imatrix\"") == std::string::npos ||
            prev_js.find("\"post_pass\"") == std::string::npos ||
            prev_js.find("\"lora\"") == std::string::npos) {
          ok = false;
          why = "provenance";
        }
      }
      if (ok) {
        bool pnull = false;
        std::string psha = JsonNestedSha(prev_js, "imatrix", pnull);
        bool cur_null = imatrix_sha.empty();
        if (cur_null != pnull || (!cur_null && psha != imatrix_sha)) {
          ok = false;
          why = "imatrix";
        }
      }
      if (ok) {
        bool pfound = false;
        std::string pp = JsonStringField(prev_js, "post_pass", pfound);
        std::string cur = post_pass ? "joint-scale-code" : "off";
        if (!pfound || pp != cur) {
          ok = false;
          why = "post_pass";
        }
      }
      if (ok) {
        bool cur_null = lora_file.empty();
        bool pnull = JsonFieldIsNull(prev_js, "lora");
        bool has_lora_key = prev_js.find("\"lora\"") != std::string::npos;
        if (!has_lora_key) {
          ok = false;
          why = "lora";
        } else if (cur_null != pnull) {
          ok = false;
          why = "lora";
        } else if (!cur_null) {
          bool pn = false;
          std::string psha = JsonNestedSha(prev_js, "lora", pn);
          bool sfound = false;
          double pscale = JsonNestedScale(prev_js, "lora", sfound);
          if (psha != lora_sha || !sfound || pscale != lora_scale) {
            ok = false;
            why = "lora";
          }
        }
      }
      if (ok) {
        prev_tab = JsonTensorTable(prev_js);
        if (prev_tab.empty()) {
          ok = false;
          why = "tensor_table";
        }
      }
      if (ok) {
        try {
          prev_f = gqt::LoadGgufStreaming(reuse_prev);
        } catch (const std::exception& e) {
          ok = false;
          why = std::string("prev: ") + e.what();
        }
      }
      if (ok) {
        std::unordered_map<std::string, size_t> prev_by_name;
        for (size_t i = 0; i < prev_f.tensors.size(); ++i)
          prev_by_name[prev_f.tensors[i].name] = i;
        for (size_t i = 0; i < f.tensors.size(); ++i) {
          auto it = prev_tab.find(f.tensors[i].name);
          if (it == prev_tab.end()) continue;
          const JsonTensorEntry& e = it->second;
          if (e.dims != f.tensors[i].dims) continue;
          if (e.source != gqt::TypeName(f.tensors[i].type)) continue;
          if (e.target != gqt::TypeName(dst_types[i])) continue;
          auto pi = prev_by_name.find(f.tensors[i].name);
          if (pi == prev_by_name.end()) continue;
          size_t pj = pi->second;
          if (prev_f.tensors[pj].dims != f.tensors[i].dims) continue;
          if (prev_f.tensors[pj].type != dst_types[i]) continue;
          if (prev_f.tensors[pj].size_bytes != out_sizes[i]) continue;
          reuse_flag[i] = true;
          reuse_prev_idx[i] = (int)pj;
        }
      }
      size_t n_reuse = 0;
      std::uint64_t reuse_bytes = 0, n_enc = 0;
      for (size_t i = 0; i < f.tensors.size(); ++i) {
        if (reuse_flag[i]) {
          ++n_reuse;
          reuse_bytes += out_sizes[i];
        } else if (plans[i].encode) {
          ++n_enc;
        }
      }
      if (!ok && why.empty()) why = "manifest";
      if (!ok) {
        std::cerr << "reuse: no reusable tensors (" << why
                  << "), encoding all\n";
      }
      char gb[64];
      std::snprintf(gb, sizeof gb, "%.2f", (double)reuse_bytes / 1e9);
      std::cerr << "reused " << n_reuse << " tensors, " << gb << " GB; encoded "
                << n_enc << "\n";
    }
    // ---- streaming pipeline: header first, then fetch/encode/write ----
    // One fetch thread reads tensors in index order under a byte budget; the
    // persistent pool steals fixed chunk tasks across tensor boundaries; this
    // thread writes each payload in index order as its encode completes (the
    // output hash feeds as a side stream of the write). Chunk boundaries are
    // a pure function of shape (kChunkElems), never of thread count, and
    // every chunk writes a disjoint range -- bytes are identical for any
    // scheduling (threads 1/8/32 provably identical, as v0.2 was).
    //
    // v0.9: one writer per output. Claim the output first
    // with a flock-held `<out>.gq-lock`; a live claim is a refusal. The model
    // goes to a per-run unique `<out>.partial.<pid>` and the manifest (when
    // asked) to `<manifest>.partial.<pid>`; leftovers of dead runs and the old
    // fixed-name `<out>.partial` are removed by the claim. v0.9.1: the
    // claim file itself is removed when this scope ends -- after success and
    // after every handled failure (the `return 2`s below) -- by ~OutputClaim.
    OutputClaim claim;
    {
      std::string claim_err = claim.Acquire(out);
      if (!claim_err.empty()) {
        std::cerr << "error: " << claim_err << "\n";
        return 2;
      }
    }
    const std::string pid_s = std::to_string((long)::getpid());
    const std::string partial = out + ".partial." + pid_s;
    std::string manifest_partial;
    if (!manifest_file.empty())
      manifest_partial = manifest_file + ".partial." + pid_s;
    bool pipe_failed = false;
    bool model_published = false;  // set once the model rename succeeds
    std::string pipe_msg;
    try {
    gqt::GgufWriteHeader hdr =
        gqt::BuildGgufHeader(f, dst_types, out_sizes, out_ftype, extra);
    gqt::Sha256 out_hash_state;
    gqt::Sha256* out_hash = manifest_file.empty() ? nullptr : &out_hash_state;
    const auto t_write0 = Clock::now();
    gqt::GgufStreamWriter writer(partial, hdr.bytes, f.alignment, out_hash);

    constexpr std::uint64_t kChunkElems = 1 << 20;
    constexpr std::uint64_t kFetchBudget = 8ull << 30;
    struct Job {
      TensorPlan plan;
      std::uint8_t* payload = nullptr;  // into payloads[i]; null when kept
      std::uint8_t pad_byte = 0;        // valid target for 0-byte payloads
      std::atomic<std::uint64_t> left{0};
      bool done = false;  // under mu
      Clock::time_point t_enq, t_done;
    };
    std::vector<Job> jobs(f.tensors.size());
    std::vector<std::vector<std::uint8_t>> payloads(f.tensors.size());
    std::mutex mu;
    std::condition_variable cv;
    bool pipe_error = false;
    std::uint64_t inflight = 0;  // raw+payload bytes held (under mu)
    std::atomic<std::uint64_t> encode_cpu_ns{0};
    gqt::ThreadPool pool(nthread);
    // v0.8 (F2): a throwing chunk task wakes this thread's pipeline wait --
    // without this the writer slept forever when the throwing tensor was the
    // last one in flight (the pool's own done_cv_ is a different variable).
    pool.SetErrorCallback([&]() {
      std::lock_guard<std::mutex> lk(mu);
      pipe_error = true;
      cv.notify_all();
    });
    const auto t_enc0 = Clock::now();
    double max_tensor_s = 0.0;

    std::exception_ptr fetch_ex;
    std::thread fetch_thr([&]() {
      try {
        for (size_t i = 0; i < f.tensors.size(); ++i) {
          if (!reuse_prev.empty() && reuse_flag[i]) {
            Job& jb = jobs[i];
            jb.plan = plans[i];
            jb.t_enq = Clock::now();
            jb.t_done = jb.t_enq;
            {
              std::lock_guard<std::mutex> lk(mu);
              jb.done = true;
            }
            cv.notify_all();
            continue;
          }
          if (arriving != nullptr) {
            const std::uint64_t end = f.shard_databases[0] +
                                      f.tensors[i].offset +
                                      f.tensors[i].size_bytes;
            while (!arriving->WaitFor(end, std::chrono::milliseconds(200))) {
              std::lock_guard<std::mutex> lk(mu);
              if (pipe_error || pool.error()) return;
            }
          }
          const std::uint64_t need =
              f.tensors[i].size_bytes + (plans[i].encode ? plans[i].out_size : 0);
          {
            std::unique_lock<std::mutex> lk(mu);
            // Always admit when nothing is in flight (one tensor may exceed
            // the budget); otherwise wait for the writer to drain.
            cv.wait(lk, [&]() {
              return pipe_error || pool.error() || inflight == 0 ||
                     inflight + need <= kFetchBudget;
            });
            if (pipe_error || pool.error()) return;
            inflight += need;
          }
          {
            const auto f0 = Clock::now();
            gqt::FetchTensorData(f, i);
            fetch_ns.fetch_add(
                (std::uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - f0).count(),
                std::memory_order_relaxed);
          }
          Job& jb = jobs[i];
          jb.plan = plans[i];
          jb.t_enq = Clock::now();
          if (!plans[i].encode) {
            std::lock_guard<std::mutex> lk(mu);
            jb.t_done = jb.t_enq;
            jb.done = true;
            cv.notify_all();
            continue;
          }
          payloads[i].resize(plans[i].out_size);
          jb.payload = payloads[i].empty() ? &jb.pad_byte : payloads[i].data();
          const std::uint64_t ne0 = plans[i].ne0, nrows = plans[i].nrows;
          std::uint64_t rpc = ne0 ? kChunkElems / ne0 : 1;
          if (rpc < 1) rpc = 1;
          const std::uint64_t nchunks = (nrows + rpc - 1) / rpc;
          jb.left.store(nchunks, std::memory_order_relaxed);
          for (std::uint64_t c = 0; c < nchunks; ++c) {
            const std::uint64_t r0 = c * rpc;
            const std::uint64_t r1 = std::min(r0 + rpc, nrows);
            pool.Submit([&, i, r0, r1]() {
              SUPERROC_QUANT_CHUNK_HOOK();  // test-only; absent in the shipped tool
              thread_local std::vector<float> tmp;  // reused f32 scratch
              const auto c0 = Clock::now();
              Job& wj = jobs[i];
              const TensorPlan& p = wj.plan;
              const std::uint8_t* raw = f.tensors[i].raw.data();
              const std::uint64_t needf = (r1 - r0) * p.ne0;
              if (tmp.size() < needf) tmp.resize(needf);
              DequantizeRowsToF32(raw, f.tensors[i].type, p.ne0, r0, r1,
                                  tmp.data());
              if (p.lora) ApplyLoraDelta(*p.lora, tmp.data(), p.ne0, r0, r1);
              Type dt = dst_types[i];
              for (std::uint64_t r = r0; r < r1; ++r) {
                // Per-row weight pointer (weight vector advances every ne1
                // rows), verbatim the old row_weights helper.
                const float* qw = nullptr;
                if (p.irow) {
                  std::uint64_t expert = (p.ne1 > 0) ? (r / p.ne1) : 0;
                  qw = p.irow + expert * p.ne0;
                }
                EncodeRow(dt, tmp.data() + (r - r0) * p.ne0,
                          wj.payload + r * p.rowb, (std::int64_t)p.ne0, qw,
                          post_pass);
              }
              encode_cpu_ns.fetch_add(
                  (std::uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                      Clock::now() - c0).count(),
                  std::memory_order_relaxed);
              if (wj.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu);
                wj.t_done = Clock::now();
                wj.done = true;
                cv.notify_all();
              }
            });
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (!fetch_ex) fetch_ex = std::current_exception();
        pipe_error = true;
        cv.notify_all();
      }
    });

    // Writer: this thread. Waits for each tensor in index order, writes it,
    // frees its buffers, and moves on.
    bool write_ok = true;
    std::string write_err;
    for (size_t i = 0; i < f.tensors.size(); ++i) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return jobs[i].done || pipe_error || pool.error(); });
      }
      if (!jobs[i].done) { write_ok = false; break; }
      auto& t = f.tensors[i];
      // v0.8 (F1): a write failure stops the pipeline like any other error:
      // record it, wake the fetch thread, and break to the join below (the
      // partial is unlinked after the join; the final name is never touched).
      try {
        const auto w0 = Clock::now();
        if (!reuse_prev.empty() && reuse_flag[i]) {
          int pj = reuse_prev_idx[i];
          gqt::FetchTensorData(prev_f, (size_t)pj);
          auto& pt = prev_f.tensors[(size_t)pj];
          if (pt.size_bytes != out_sizes[i])
            throw std::runtime_error("reuse size mismatch for " + t.name);
          writer.WritePayload(pt.raw.empty() ? nullptr : pt.raw.data(),
                              pt.raw.size());
          std::vector<std::uint8_t>().swap(pt.raw);
        } else if (plans[i].encode) {
          writer.WritePayload(payloads[i].empty() ? nullptr : payloads[i].data(),
                              payloads[i].size());
        } else {
          writer.WritePayload(t.raw.empty() ? nullptr : t.raw.data(), t.raw.size());
        }
        write_ns.fetch_add(
            (std::uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - w0).count(),
            std::memory_order_relaxed);
      } catch (const std::exception& e) {
        write_err = e.what();
        write_ok = false;
        { std::lock_guard<std::mutex> lk(mu); pipe_error = true; }
        cv.notify_all();
        break;
      } catch (...) {
        write_err = "write failed: " + partial;
        write_ok = false;
        { std::lock_guard<std::mutex> lk(mu); pipe_error = true; }
        cv.notify_all();
        break;
      }
      bool accounting_ok = true;
      {
        std::lock_guard<std::mutex> lk(mu);
        // What the fetch thread admitted for this tensor. A reused tensor was
        // never admitted (its bytes come from the previous file, here in the
        // writer), so it holds nothing. Subtracting its size took the counter
        // below zero, and a fetch thread that reached its admission wait
        // after that slept forever. Seen only when the fetch thread was held
        // up (3 of 167 runs on a fully loaded machine; none in 40 runs on a
        // real 1.5 GB model on an idle one).
        const bool reused = !reuse_prev.empty() && reuse_flag[i];
        const std::uint64_t held =
            reused ? 0
                   : t.size_bytes + (plans[i].encode ? payloads[i].size() : 0);
        if (held > inflight) {
          // The fetch thread waits on this counter. Below zero it would wrap
          // and the fetch thread could wait forever: stop with an error.
          accounting_ok = false;
          pipe_error = true;
        } else {
          inflight -= held;
        }
        double ts =
            std::chrono::duration<double>(jobs[i].t_done - jobs[i].t_enq).count();
        if (ts > max_tensor_s) max_tensor_s = ts;
      }
      if (!accounting_ok) {
        write_err = "internal error: in-flight bytes below zero at " + t.name;
        write_ok = false;
        cv.notify_all();
        break;
      }
      t.raw.clear(); t.raw.shrink_to_fit(); t.raw_loaded = false;
      payloads[i].clear(); payloads[i].shrink_to_fit();
      cv.notify_all();
    }
    const auto t_write1 = Clock::now();
    encode_wall_s =
        std::chrono::duration<double>(t_write1 - t_enc0).count();
    output_write_s =
        std::chrono::duration<double>(t_write1 - t_write0).count();
    fetch_thr.join();
    pool.Shutdown();
    if (!write_ok || pipe_error || pool.error()) {
      // v0.8 (F1): no output behind a failure. The final name was never
      // touched (the writer used the partial); capture the first error's
      // message and throw it to the branch catch, which unlinks the partial,
      // joins the hash threads, and returns 2. Nothing propagates past this
      // branch with a joinable thread alive.
      try { writer.Close(); } catch (...) {}
      std::string msg = write_err;
      if (msg.empty() && fetch_ex) {
        try {
          std::rethrow_exception(fetch_ex);
        } catch (const std::exception& e) {
          msg = e.what();
        } catch (...) {
          msg = "fetch failed";
        }
      }
      if (msg.empty()) {
        try {
          pool.RethrowIfError();
        } catch (const std::exception& e) {
          msg = e.what();
        } catch (...) {
          msg = "encode failed";
        }
      }
      if (msg.empty()) msg = "encode pipeline failed";
      throw std::runtime_error(msg);
    }
    writer.Close();
    if (arriving != nullptr) {
      arriving->WaitForOk();  // the input is whole and is the right file
      HashCacheKey k;
      if (!inputs.empty() && StatCacheKey(in, k, inputs[0].bytes) &&
          !inputs[0].sha.empty()) {
        cache_updates[k.Str()] = inputs[0].sha;
      }
    }
    // v0.9: join the input-hash threads BEFORE anything is
    // published, so a hash failure aborts while only the partials exist.
    hashes.Join();
    // SPEC-FQ1 part 3: persist freshly hashed (and given) inputs to the cache.
    if (!manifest_file.empty() && !cache_path.empty()) {
      std::map<std::string, std::string> fresh = cache_updates;
      for (size_t s = 0; s < inputs.size(); ++s) {
        if (inputs[s].source == "hashed" && !inputs[s].sha.empty()) {
          HashCacheKey k;
          std::uint64_t sz = 0;
          if (StatCacheKey(inputs[s].path, k, sz)) {
            inputs[s].bytes = sz;
            fresh[k.Str()] = inputs[s].sha;
          }
        }
      }
      if (!fresh.empty()) {
        std::map<std::string, std::string> merged = cache_map;
        for (auto& kv : fresh) merged[kv.first] = kv.second;
        SaveHashCache(cache_path, merged);
      }
    }

    // ---- one publish sequence for the model AND its manifest ----
    // model partial -> close (writer.Close above) -> fsync; manifest (when
    // asked) to ITS partial -> close -> fsync; rename the model; rename the
    // manifest; fsync the containing directory (once per directory). Any
    // failure before the first rename leaves NEITHER final name; a failure
    // between the two renames leaves the model COMPLETE at <out> and only the
    // manifest absent (the branch catch below says exactly that).
    FsyncPath(partial, "model partial");
    outh.sha = manifest_file.empty() ? std::string() : out_hash_state.Hex();
    {
      struct stat stb;
      if (!::stat(partial.c_str(), &stb)) outh.bytes = (std::uint64_t)stb.st_size;
    }

    if (!manifest_file.empty()) {
      const std::string js = BuildManifestJson();
      {
        std::ofstream mfo(manifest_partial, std::ios::binary);
        if (!mfo)
          throw std::runtime_error("cannot write manifest partial " +
                                   manifest_partial + ": " + std::strerror(errno));
        mfo << js;
        mfo.flush();
        mfo.close();
        if (!mfo)
          throw std::runtime_error("cannot write manifest partial " +
                                   manifest_partial);
      }
      FsyncPath(manifest_partial, "manifest partial");
    }

    if (::rename(partial.c_str(), out.c_str()) != 0)
      throw std::runtime_error("cannot rename " + partial + " to " + out + ": " +
                               std::strerror(errno));
    model_published = true;
    if (!manifest_file.empty()) {
      if (::rename(manifest_partial.c_str(), manifest_file.c_str()) != 0)
        throw std::runtime_error("cannot rename " + manifest_partial + " to " +
                                 manifest_file + ": " + std::strerror(errno));
    }
    // Durability of the renames themselves: fsync each containing
    // directory once.
    FsyncDirOnce(DirName(out));
    if (!manifest_file.empty() && DirName(manifest_file) != DirName(out))
      FsyncDirOnce(DirName(manifest_file));

    tlog("encode_wall",
         std::chrono::duration<double>(t_write1 - t_enc0).count());
    tlog("encode_cpu", (double)encode_cpu_ns.load() / 1e9);
    tlog("encode_max_tensor", max_tensor_s);
    tlog("output_write",
         std::chrono::duration<double>(t_write1 - t_write0).count());
    print_table();
    std::cerr << "wrote " << out << "\n";
    if (!manifest_file.empty()) std::cerr << "wrote " << manifest_file << "\n";
    } catch (const std::exception& e) {
      pipe_failed = true;
      pipe_msg = e.what();
    } catch (...) {
      pipe_failed = true;
      pipe_msg = "unknown failure";
    }
    // v0.9 (F6): the RAII joiner guarantees a join on every path; the explicit
    // join here reports a hash exception as the run's failure.
    if (!pipe_failed) {
      try {
        hashes.Join();
      } catch (const std::exception& e) {
        pipe_failed = true;
        pipe_msg = e.what();
      } catch (...) {
        pipe_failed = true;
        pipe_msg = "input hash failed";
      }
    } else {
      try {
        hashes.Join();
      } catch (...) {
      }
    }
    if (pipe_failed) {
      // v0.9: remove our partials. If the model was already
      // renamed, it is COMPLETE at <out> and only the manifest is missing.
      if (model_published) {
        std::remove(manifest_partial.c_str());
        std::cerr << "error: model IS complete at " << out
                  << " but the manifest " << manifest_file
                  << " was not published: " << pipe_msg << "\n";
      } else {
        std::remove(partial.c_str());
        if (!manifest_partial.empty()) std::remove(manifest_partial.c_str());
        std::cerr << "error: " << pipe_msg << "\n";
      }
      return 2;
    }
  }
  return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  } catch (...) {
    std::cerr << "error: unknown failure\n";
    return 2;
  }
}
