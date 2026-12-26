// superroc_quant_lora_test — the quantizer's adapter merge (--lora).
//
// Builds a tiny F32 model and a rank-2 adapter in-process, runs the real
// superroc-quant binary with both targets pinned to F32 output, and checks
// the merged values exactly (all inputs are small dyadic numbers, so f32
// arithmetic is exact):
//   linear:    delta[o][i] = F * sum_k b[o][k] * a[k][i]
//   expert:    delta[e][o][i] = F * sum_k b[e][o][k] * a[e][k][i]
//   embedding: delta[t][d] = F * sum_k a[t][k] * b[d][k]
// with F = scale * adapter.lora_alpha / rank. The adapter carries alpha=4
// at rank 2, so --lora-scale 0.5 gives F=1 and the default scale gives F=2.
// One factor tensor is stored F16 (exact patterns) to cover that path. The
// provenance keys and every refusal (architecture, file type, missing
// tensor, shape, factor storage type) are checked through the binary.
//
// Usage: superroc_quant_lora_test <path-to-superroc-quant> [workdir]

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "sha256.hpp"

namespace gqt = superroc::quant_tool;

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

gqt::KvValue KvStr(const std::string& s) {
  gqt::KvValue v;
  v.type = gqt::ValType::kString;
  v.str = s;
  return v;
}
gqt::KvValue KvF32(float x) {
  gqt::KvValue v;
  v.type = gqt::ValType::kFloat32;
  v.scalar_bytes.assign((const std::uint8_t*)&x, (const std::uint8_t*)&x + 4);
  return v;
}

std::vector<std::uint8_t> F32Bytes(const std::vector<float>& xs) {
  std::vector<std::uint8_t> b(xs.size() * 4);
  if (!xs.empty())
    std::memcpy(b.data(), xs.data(), b.size());
  return b;
}
// Exact F16 patterns for the values used below (no converter needed).
std::vector<std::uint8_t> F16Bytes(const std::vector<std::uint16_t>& hs) {
  std::vector<std::uint8_t> b(hs.size() * 2);
  if (!hs.empty())
    std::memcpy(b.data(), hs.data(), b.size());
  return b;
}

void AddTensor(gqt::GgufFile& f, const std::string& name,
               std::vector<std::uint64_t> dims, std::uint32_t type,
               std::vector<std::uint8_t> raw) {
  gqt::GgufTensor t;
  t.name = name;
  t.dims = std::move(dims);
  t.type = type;
  t.raw = std::move(raw);
  t.size_bytes = t.raw.size();
  f.tensors.push_back(std::move(t));
}

void Save(const std::string& path, const gqt::GgufFile& f) {
  std::vector<gqt::Type> types;
  std::vector<std::vector<std::uint8_t>> payloads;
  for (auto& t : f.tensors) {
    types.push_back(t.type);
    payloads.push_back(t.raw);
  }
  gqt::WriteGguf(path, f, types, payloads, /*ftype=*/0, {});
}

// Base weights (row-major, GGUF order: each row holds ne0 values).
const std::vector<float> kLinW = {1, 2, -1, 0.5, 0, -2, 4, 1, 3, 0.25, -0.5, 2};
const std::vector<float> kEmbW = {1, 0,    -1, 2, 0.5, 0,    0, -2,
                                  1, 0.25, 1,  3, -1,  -0.5, 2};
const std::vector<float> kNorm = {1, 2, 3, 4};
// Linear factors: a is (in=4, r=2) rows k; b is (r=2, out=3) rows o.
const std::vector<float> kLinA = {1, 0, -1, 2, 0.5, 2, 0, -1};
const std::vector<float> kLinB = {2, -1, 0, 3, 1, 0.5};
// Embedding factors: a is (r=2, vocab=5) rows t; b is (r=2, embd=3) rows d.
const std::vector<float> kEmbA = {1, 0, 0, 2, -1, 1, 0.5, 0.5, 2, -1};
const std::vector<float> kEmbB = {1, 2, 0, -1, 0.5, 0.25};
// kEmbB as exact F16 bit patterns: 1, 2, 0, -1, 0.5, 0.25.
const std::vector<std::uint16_t> kEmbBF16 = {0x3C00, 0x4000, 0x0000,
                                             0xBC00, 0x3800, 0x3400};
// Expert weight: (in=4, out=3, experts=2), slice-major rows.
const std::vector<float> kExpW = {1,  0,    -1, 2, 0.5, 1,  0,  -2,
                                  3,  -0.5, 2,  1, 2,   -1, 1,  0.5,
                                  -1, 0.5,  3,  1, 0,   2,  -2, 0.25};
// Expert factors (rank 2, distinct per slice): a is (4, 2, 2) blocks [e][k][i];
// b is (2, 3, 2) rows [e][o][k].
const std::vector<float> kExpA = {1, 0, -1,  2,  0.5, 2, 0, -1,
                                  2, 1, 0.5, -1, -1,  0, 1, 0.5};
const std::vector<float> kExpB = {2, -1, 0, 3, 1, 0.5, -1, 2, 1, 0, 0.5, -2};

std::string MakeModel(const std::filesystem::path& dir) {
  gqt::GgufFile f;
  f.alignment = 32;
  f.kv.emplace_back("general.architecture", KvStr("lora-test"));
  AddTensor(f, "blk.0.ffn_down.weight", {4, 3}, 0, F32Bytes(kLinW));
  AddTensor(f, "blk.0.ffn_down_exps.weight", {4, 3, 2}, 0, F32Bytes(kExpW));
  AddTensor(f, "token_embd.weight", {3, 5}, 0, F32Bytes(kEmbW));
  AddTensor(f, "blk.0.attn_norm.weight", {4}, 0, F32Bytes(kNorm));
  const std::string path = (dir / "model.gguf").string();
  Save(path, f);
  return path;
}

enum class Variant {
  kGood,
  kBadArch,
  kBadType,
  kMissing,
  kBadShape,
  kBadShape3D,
  kBadStore
};

std::string MakeAdapter(const std::filesystem::path& dir, Variant v,
                        const std::string& file) {
  gqt::GgufFile f;
  f.alignment = 32;
  f.kv.emplace_back("general.architecture",
                    KvStr(v == Variant::kBadArch ? "other-arch" : "lora-test"));
  f.kv.emplace_back("general.type",
                    KvStr(v == Variant::kBadType ? "model" : "adapter"));
  f.kv.emplace_back("adapter.type", KvStr("lora"));
  f.kv.emplace_back("adapter.lora_alpha", KvF32(4.0f));
  if (v == Variant::kMissing) {
    AddTensor(f, "blk.9.ffn_down.weight.lora_a", {4, 2}, 0, F32Bytes(kLinA));
    AddTensor(f, "blk.9.ffn_down.weight.lora_b", {2, 3}, 0, F32Bytes(kLinB));
  } else if (v == Variant::kBadShape) {
    AddTensor(f, "blk.0.ffn_down.weight.lora_a", {3, 2}, 0,
              F32Bytes({1, 0, -1, 0.5, 2, 0}));
    AddTensor(f, "blk.0.ffn_down.weight.lora_b", {2, 3}, 0, F32Bytes(kLinB));
  } else if (v == Variant::kBadShape3D) {
    // Expert factor claims 3 slices for a 2-expert weight.
    AddTensor(f, "blk.0.ffn_down_exps.weight.lora_a", {4, 2, 3}, 0,
              F32Bytes(std::vector<float>(24, 1.0f)));
    AddTensor(f, "blk.0.ffn_down_exps.weight.lora_b", {2, 3, 2}, 0,
              F32Bytes(kExpB));
  } else if (v == Variant::kBadStore) {
    AddTensor(f, "blk.0.ffn_down.weight.lora_a", {4, 2}, 30,
              std::vector<std::uint8_t>(16, 0));
    AddTensor(f, "blk.0.ffn_down.weight.lora_b", {2, 3}, 0, F32Bytes(kLinB));
  } else {
    AddTensor(f, "blk.0.ffn_down.weight.lora_a", {4, 2}, 0, F32Bytes(kLinA));
    AddTensor(f, "blk.0.ffn_down.weight.lora_b", {2, 3}, 0, F32Bytes(kLinB));
    AddTensor(f, "blk.0.ffn_down_exps.weight.lora_a", {4, 2, 2}, 0,
              F32Bytes(kExpA));
    AddTensor(f, "blk.0.ffn_down_exps.weight.lora_b", {2, 3, 2}, 0,
              F32Bytes(kExpB));
    AddTensor(f, "token_embd.weight.lora_a", {2, 5}, 0, F32Bytes(kEmbA));
    AddTensor(f, "token_embd.weight.lora_b", {2, 3}, 1, F16Bytes(kEmbBF16));
  }
  const std::string path = (dir / file).string();
  Save(path, f);
  return path;
}

int RunQuant(const std::string& quant, const std::string& model,
             const std::string& out, const std::string& adapter,
             const std::string& scale_args, const std::string& log) {
  const std::string cmd = quant + " " + model + " " + out + " STRIX 1 --lora " +
                          adapter + scale_args +
                          " --tensor-type =blk.0.ffn_down.weight=F32"
                          " --tensor-type =blk.0.ffn_down_exps.weight=F32"
                          " --tensor-type =token_embd.weight=F32 > " +
                          log + " 2>&1";
  return std::system(cmd.c_str());
}

std::vector<float> TensorF32(const gqt::GgufFile& f, const std::string& name) {
  for (auto& t : f.tensors) {
    if (t.name != name)
      continue;
    Expect(t.type == 0, "tensor " + name + " is not F32 in the output");
    std::vector<float> xs(t.raw.size() / 4);
    if (!xs.empty())
      std::memcpy(xs.data(), t.raw.data(), t.raw.size());
    return xs;
  }
  Expect(false, "tensor " + name + " missing from the output");
  return {};
}

const gqt::KvValue* FindKv(const gqt::GgufFile& f, const std::string& key) {
  for (auto& [k, v] : f.kv)
    if (k == key)
      return &v;
  return nullptr;
}

void CheckMerged(const std::string& out_path, float factor,
                 const std::string& adapter_path, float want_scale) {
  gqt::GgufFile out = gqt::LoadGguf(out_path);
  // Linear: W'[o][i] = W[o][i] + F * sum_k b[o][k] * a[k][i] (in=4, out=3).
  std::vector<float> want_lin = kLinW;
  for (int o = 0; o < 3; ++o)
    for (int i = 0; i < 4; ++i)
      want_lin[o * 4 + i] += factor * (kLinB[o * 2 + 0] * kLinA[0 * 4 + i] +
                                       kLinB[o * 2 + 1] * kLinA[1 * 4 + i]);
  Expect(TensorF32(out, "blk.0.ffn_down.weight") == want_lin,
         "linear merge values");
  // Embedding: W'[t][d] = W[t][d] + F * sum_k a[t][k] * b[d][k]
  // (embd=3, vocab=5).
  std::vector<float> want_emb = kEmbW;
  for (int t = 0; t < 5; ++t)
    for (int d = 0; d < 3; ++d)
      want_emb[t * 3 + d] += factor * (kEmbA[t * 2 + 0] * kEmbB[d * 2 + 0] +
                                       kEmbA[t * 2 + 1] * kEmbB[d * 2 + 1]);
  Expect(TensorF32(out, "token_embd.weight") == want_emb,
         "embedding merge values");
  // Expert: W'[e][o][i] = W[e][o][i] + F * sum_k b[e][o][k] * a[e][k][i]
  // (in=4, out=3, experts=2).
  std::vector<float> want_exp = kExpW;
  for (int e = 0; e < 2; ++e)
    for (int o = 0; o < 3; ++o)
      for (int i = 0; i < 4; ++i)
        want_exp[e * 12 + o * 4 + i] +=
            factor * (kExpB[e * 6 + o * 2 + 0] * kExpA[e * 8 + 0 * 4 + i] +
                      kExpB[e * 6 + o * 2 + 1] * kExpA[e * 8 + 1 * 4 + i]);
  Expect(TensorF32(out, "blk.0.ffn_down_exps.weight") == want_exp,
         "expert merge values");
  if (factor == 1.0f) {
    // Hand-computed rows, independent of the loops above.
    const std::vector<float> lin = TensorF32(out, "blk.0.ffn_down.weight");
    Expect(std::vector<float>(lin.begin(), lin.begin() + 4) ==
               std::vector<float>({2.5f, 0.0f, -3.0f, 5.5f}),
           "linear row 0 literals");
    const std::vector<float> expw =
        TensorF32(out, "blk.0.ffn_down_exps.weight");
    Expect(std::vector<float>(expw.begin(), expw.begin() + 4) ==
               std::vector<float>({2.5f, -2.0f, -3.0f, 7.0f}),
           "expert slice 0 row 0 literals");
    Expect(std::vector<float>(expw.begin() + 20, expw.begin() + 24) ==
               std::vector<float>({3.0f, 2.5f, -3.75f, -1.25f}),
           "expert slice 1 row 2 literals");
    const std::vector<float> emb = TensorF32(out, "token_embd.weight");
    Expect(std::vector<float>(emb.begin() + 6, emb.begin() + 9) ==
               std::vector<float>({1.0f, -3.0f, 0.75f}),
           "embedding row 2 literals");
  }
  // The untargeted tensor passes through unchanged.
  Expect(TensorF32(out, "blk.0.attn_norm.weight") == kNorm,
         "untargeted tensor changed");
  // Provenance keys.
  const gqt::KvValue* src = FindKv(out, "superroc.lora.source");
  Expect(
      src && src->type == gqt::ValType::kString && src->str == "adapter.gguf",
      "superroc.lora.source");
  const gqt::KvValue* sha = FindKv(out, "superroc.lora.sha256");
  Expect(sha && sha->str == gqt::Sha256Hex(gqt::ReadFileBytes(adapter_path)),
         "superroc.lora.sha256");
  const gqt::KvValue* scale = FindKv(out, "superroc.lora.scale");
  Expect(scale && scale->type == gqt::ValType::kFloat32 &&
             scale->scalar_bytes.size() == 4,
         "superroc.lora.scale present as float32");
  float got_scale = 0;
  std::memcpy(&got_scale, scale->scalar_bytes.data(), 4);
  Expect(got_scale == want_scale, "superroc.lora.scale value");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: superroc_quant_lora_test <path-to-superroc-quant> "
                 "[workdir]\n";
    return 2;
  }
  const std::string quant = argv[1];
  std::filesystem::path dir;
  if (argc > 2) {
    dir = argv[2];
  } else {
    dir = std::filesystem::temp_directory_path() /
          ("superroc-quant-lora-test-" + std::to_string((long)getpid()));
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  Expect(!ec, "cannot create workdir " + dir.string());
  const std::string log = (dir / "quant.log").string();

  const std::string model = MakeModel(dir);
  const std::string adapter = MakeAdapter(dir, Variant::kGood, "adapter.gguf");

  // scale 0.5 * alpha 4 / rank 2 = factor 1.
  const std::string out1 = (dir / "merged-half.gguf").string();
  Expect(RunQuant(quant, model, out1, adapter, " --lora-scale 0.5", log) == 0,
         "merge run at scale 0.5 failed (see " + log + ")");
  CheckMerged(out1, 1.0f, adapter, 0.5f);

  // Default scale 1 * alpha 4 / rank 2 = factor 2.
  const std::string out2 = (dir / "merged-default.gguf").string();
  Expect(RunQuant(quant, model, out2, adapter, "", log) == 0,
         "merge run at default scale failed (see " + log + ")");
  CheckMerged(out2, 2.0f, adapter, 1.0f);

  // Every refusal fails the run and publishes no output.
  const struct {
    Variant v;
    const char* what;
  } bad[] = {
      {Variant::kBadArch, "architecture mismatch"},
      {Variant::kBadType, "general.type not adapter"},
      {Variant::kMissing, "tensor missing from model"},
      {Variant::kBadShape, "factor shape mismatch"},
      {Variant::kBadShape3D, "expert factor shape mismatch"},
      {Variant::kBadStore, "factor storage type"},
  };
  int n = 0;
  for (auto& b : bad) {
    const std::string bad_adapter =
        MakeAdapter(dir, b.v, "adapter-bad-" + std::to_string(n) + ".gguf");
    const std::string out =
        (dir / ("merged-bad-" + std::to_string(n) + ".gguf")).string();
    Expect(RunQuant(quant, model, out, bad_adapter, "", log) != 0,
           std::string("refusal did not fail: ") + b.what);
    Expect(!std::filesystem::exists(out),
           std::string("refusal published an output: ") + b.what);
    ++n;
  }

  std::filesystem::remove_all(dir, ec);
  std::cout << "superroc_quant_lora_test PASS\n";
  return 0;
}
