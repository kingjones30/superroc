// SUPERROC_DFLASH_BLOCK4 levels on a drafter of random Q8_0 weights: which
// 4-bit copies each level builds, how far those copies and the hidden rows
// of one round move from level 0, that level 0 keeps its earlier bytes, and
// the time of one round at every level. The switch is read once a process,
// so every level runs in a process of its own. A second drafter of random
// Q4_K weights checks that level 2 keeps fc, K and V in that format and
// stays close to level 0. Needs a GPU and no model file.
#include <hip/hip_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/dflash_weights.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

namespace quant = superroc::quant;
using superroc::models::QwenTensorRef;
using superroc::test::OrInf;

// The shape of a five-layer 2048-wide drafter with a short vocabulary.
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kFf = 6144;
constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kLayers = 5;
constexpr std::uint32_t kTaps = 5;
constexpr std::uint32_t kVocab = 8192;
constexpr std::uint32_t kRank = 256;
constexpr std::uint32_t kTopK = 16;
constexpr std::uint32_t kConvK = 2;
constexpr std::uint32_t kConvG = 16;
constexpr std::uint32_t kBlock = 8;
constexpr std::uint32_t kWindow = 2048;
constexpr std::uint32_t kContext = 512;

// One round: two rows injected, three drafts in a block of four rows.
constexpr std::uint32_t kInjected = 2;
constexpr std::uint32_t kDrafts = 3;
constexpr std::uint32_t kAnchor = 7;
constexpr int kWarmups = 3;
constexpr int kTimed = 21;

constexpr std::uint64_t kSeed = 0x5EED4B17ULL;

// The shape of a five-layer 6656-wide drafter of Q4_K weights.
constexpr std::uint32_t kWideHidden = 6656;
constexpr std::uint32_t kWideFf = 19968;
constexpr std::uint32_t kWideBlock = 16;
constexpr std::uint32_t kWideVocab = kVocab;
constexpr std::uint32_t kWideRows[] = {2, 4, 8};
constexpr std::uint32_t kWidePrompt = 64;
constexpr double kWideLimit = 2e-3;

// FNV-1a of every traced tensor and drafted token of the level-0 round,
// recorded with the engine before levels 2 and 3 existed.
constexpr std::uint64_t kLevel0Digest = 0x8D8F37D999F67D4EULL;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

class Random {
public:
  explicit Random(std::uint64_t seed) : state_(seed) {}
  std::uint64_t Next() {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  // Uniform in [-1, 1).
  float Unit() { return static_cast<float>(Next() >> 40U) / 8388608.0F - 1.0F; }

private:
  std::uint64_t state_;
};

void PutU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    o.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
}

void PutU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    o.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
}

void PutStr(std::vector<std::uint8_t>& o, std::string_view s) {
  PutU64(o, s.size());
  o.insert(o.end(), s.begin(), s.end());
}

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type{0};
  std::vector<std::uint8_t> raw;
};

std::size_t Count(const std::vector<std::uint64_t>& dims) {
  std::size_t n = 1;
  for (const auto d : dims) {
    n *= static_cast<std::size_t>(d);
  }
  return n;
}

Tensor F32Tensor(std::string name, std::vector<std::uint64_t> dims,
                 const std::vector<float>& values) {
  Expect(values.size() == Count(dims), "F32 tensor size");
  Tensor t{
      .name = std::move(name), .dims = std::move(dims), .type = 0, .raw = {}};
  t.raw.resize(values.size() * sizeof(float));
  std::memcpy(t.raw.data(), values.data(), t.raw.size());
  return t;
}

Tensor Ones(std::string name, std::uint32_t n) {
  return F32Tensor(std::move(name), {n}, std::vector<float>(n, 1.0F));
}

// Q8_0 blocks of random codes whose values stay within `amplitude`.
Tensor Q8Tensor(std::string name, std::uint32_t columns, std::uint32_t rows,
                float amplitude, Random& random) {
  Tensor t{.name = std::move(name),
           .dims = {columns, rows},
           .type = static_cast<std::uint32_t>(superroc::core::GgmlType::kQ8_0),
           .raw = {}};
  const std::size_t blocks = std::size_t{columns} * rows / 32U;
  t.raw.resize(blocks * 34U);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* block = t.raw.data() + b * 34U;
    const float scale =
        amplitude / 127.0F * (0.75F + 0.25F * std::fabs(random.Unit()));
    const std::uint16_t half = quant::FloatToFp16(scale);
    std::memcpy(block, &half, 2);
    for (std::size_t i = 0; i < 32; i += 8) {
      std::uint64_t bits = random.Next();
      for (std::size_t j = 0; j < 8; ++j) {
        // -127..127: a byte of -128 is never written.
        const auto code = static_cast<std::int8_t>(bits & 0xFFU);
        block[2 + i + j] =
            static_cast<std::uint8_t>(code == -128 ? std::int8_t{-127} : code);
        bits >>= 8U;
      }
    }
  }
  return t;
}

// Q4_K superblocks of random codes whose values stay within `amplitude`.
// Every group takes a scale and a minimum of 1, so a code q reads as
// (q - 7.5) steps.
Tensor Q4KTensor(std::string name, std::uint32_t columns, std::uint32_t rows,
                 float amplitude, Random& random) {
  Tensor t{.name = std::move(name),
           .dims = {columns, rows},
           .type = static_cast<std::uint32_t>(superroc::core::GgmlType::kQ4_K),
           .raw = {}};
  constexpr std::size_t kBytes = 144;
  const std::size_t blocks = std::size_t{columns} * rows / 256U;
  t.raw.resize(blocks * kBytes);
  std::uint16_t steps[16];
  std::uint16_t offsets[16];
  for (int i = 0; i < 16; ++i) {
    const float reach =
        amplitude * (0.75F + 0.25F * static_cast<float>(i) / 15);
    steps[i] = quant::FloatToFp16(reach / 7.5F);
    offsets[i] = quant::FloatToFp16(reach);
  }
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* block = t.raw.data() + b * kBytes;
    const std::uint64_t pick = random.Next() & 15U;
    std::memcpy(block, &steps[pick], 2);
    std::memcpy(block + 2, &offsets[pick], 2);
    std::memset(block + 4, 0x01, 8);
    std::memset(block + 12, 0x11, 4);
    for (std::size_t i = 16; i < kBytes; i += 8) {
      const std::uint64_t bits = random.Next();
      std::memcpy(block + i, &bits, 8);
    }
  }
  return t;
}

// BF16 values drawn uniformly within `amplitude`.
Tensor Bf16Tensor(std::string name, std::uint32_t columns, std::uint32_t rows,
                  float amplitude, Random& random) {
  Tensor t{.name = std::move(name),
           .dims = {columns, rows},
           .type = static_cast<std::uint32_t>(superroc::core::GgmlType::kBF16),
           .raw = {}};
  const std::size_t n = std::size_t{columns} * rows;
  t.raw.resize(n * 2U);
  for (std::size_t i = 0; i < n; ++i) {
    const float value = amplitude * random.Unit();
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const auto half = static_cast<std::uint16_t>(bits >> 16U);
    std::memcpy(t.raw.data() + i * 2U, &half, 2);
  }
  return t;
}

class Gguf {
public:
  void Str(std::string_view key, std::string_view value) {
    Key(key, 8);
    PutStr(kv_, value);
  }
  void U32(std::string_view key, std::uint32_t value) {
    Key(key, 4);
    PutU32(kv_, value);
  }
  void F32(std::string_view key, float value) {
    Key(key, 6);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    PutU32(kv_, bits);
  }
  void Bool(std::string_view key, bool value) {
    Key(key, 7);
    kv_.push_back(value ? 1 : 0);
  }
  void U32Array(std::string_view key, const std::vector<std::uint32_t>& v) {
    Key(key, 9);
    PutU32(kv_, 4);
    PutU64(kv_, v.size());
    for (const auto value : v) {
      PutU32(kv_, value);
    }
  }
  void Add(Tensor tensor) { tensors_.push_back(std::move(tensor)); }

  void Write(const std::filesystem::path& path) const {
    constexpr std::uint64_t kAlign = 32;
    std::vector<std::uint8_t> o{'G', 'G', 'U', 'F'};
    PutU32(o, 3);
    PutU64(o, tensors_.size());
    PutU64(o, keys_);
    o.insert(o.end(), kv_.begin(), kv_.end());
    std::uint64_t run = 0;
    for (const auto& t : tensors_) {
      PutStr(o, t.name);
      PutU32(o, static_cast<std::uint32_t>(t.dims.size()));
      for (const auto d : t.dims) {
        PutU64(o, d);
      }
      PutU32(o, t.type);
      PutU64(o, run);
      run += (t.raw.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (o.size() % kAlign != 0) {
      o.push_back(0);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(o.data()),
              static_cast<std::streamsize>(o.size()));
    const std::vector<char> pad(kAlign, 0);
    for (const auto& t : tensors_) {
      out.write(reinterpret_cast<const char*>(t.raw.data()),
                static_cast<std::streamsize>(t.raw.size()));
      const std::uint64_t rest = (kAlign - t.raw.size() % kAlign) % kAlign;
      out.write(pad.data(), static_cast<std::streamsize>(rest));
    }
    Expect(out.good(), "write " + path.string());
  }

private:
  void Key(std::string_view key, std::uint32_t type) {
    PutStr(kv_, key);
    PutU32(kv_, type);
    ++keys_;
  }
  std::vector<std::uint8_t> kv_;
  std::uint64_t keys_{0};
  std::vector<Tensor> tensors_;
};

float Spread(std::uint32_t columns) {
  return 1.7F / std::sqrt(static_cast<float>(columns));
}

void WriteDrafter(const std::filesystem::path& path) {
  Random random(kSeed);
  constexpr std::uint32_t kAttn = kHeads * kHeadDim;
  constexpr std::uint32_t kKv = kKvHeads * kHeadDim;
  constexpr std::uint32_t kDynamic = 2U * kConvK * (kHidden / kConvG);
  constexpr std::uint32_t kFcIn = kTaps * kHidden;
  Gguf g;
  g.Str("general.architecture", "dflash");
  g.U32("dflash.embedding_length", kHidden);
  g.U32("dflash.feed_forward_length", kFf);
  g.U32("dflash.attention.head_count", kHeads);
  g.U32("dflash.attention.head_count_kv", kKvHeads);
  g.U32("dflash.attention.key_length", kHeadDim);
  g.U32("dflash.rope.dimension_count", kHeadDim);
  g.U32("dflash.context_length", 4096);
  g.U32("dflash.block_count", kLayers);
  g.F32("dflash.rope.freq_base", 10000.0F);
  g.U32("dflash.block_size", kBlock);
  g.U32("dflash.conv_kernel_size", kConvK);
  g.U32("dflash.conv_group_size", kConvG);
  g.U32("dflash.selector_rank", kRank);
  g.U32("dflash.selector_top_k", kTopK);
  g.U32("dflash.attention.sliding_window", kWindow);
  g.U32("tokenizer.ggml.mask_token_id", 1);
  g.Bool("dflash.attention.causal", false);
  g.U32Array("dflash.target_layers", {2, 10, 20, 30, 40});

  const auto matrix = [&](const std::string& name, std::uint32_t columns,
                          std::uint32_t rows) {
    g.Add(Q8Tensor(name, columns, rows, Spread(columns), random));
  };
  matrix("selector_predecessor.weight", kRank, kVocab);
  matrix("selector_successor.weight", kRank, kVocab);
  matrix("selector_hidden.weight", kHidden, kRank);
  matrix("fc.weight", kFcIn, kHidden);
  g.Add(Ones("enc.output_norm.weight", kHidden));
  g.Add(Ones("output_norm.weight", kHidden));
  // Each side passes the row itself and a quarter of the row before.
  std::vector<float> conv(std::size_t{kHidden} * kConvK * 2U);
  for (std::size_t i = 0; i < conv.size(); ++i) {
    conv[i] = (i / kHidden) % kConvK == 0 ? 1.0F : 0.25F;
  }
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    g.Add(Ones(p + "attn_norm.weight", kHidden));
    matrix(p + "attn_q.weight", kHidden, kAttn);
    matrix(p + "attn_k.weight", kHidden, kKv);
    matrix(p + "attn_v.weight", kHidden, kKv);
    matrix(p + "attn_output.weight", kAttn, kHidden);
    g.Add(Ones(p + "attn_q_norm.weight", kHeadDim));
    g.Add(Ones(p + "attn_k_norm.weight", kHeadDim));
    g.Add(Ones(p + "ffn_norm.weight", kHidden));
    matrix(p + "ffn_gate.weight", kHidden, kFf);
    matrix(p + "ffn_up.weight", kHidden, kFf);
    matrix(p + "ffn_down.weight", kFf, kHidden);
    g.Add(F32Tensor(p + "attn_conv_base", {kHidden, kConvK, 2}, conv));
    g.Add(Q8Tensor(p + "attn_conv_proj.weight", kHidden, kDynamic, 0.002F,
                   random));
    g.Add(F32Tensor(p + "ffn_conv_base", {kHidden, kConvK, 2}, conv));
    g.Add(Q8Tensor(p + "ffn_conv_proj.weight", kHidden, kDynamic, 0.002F,
                   random));
  }
  g.Write(path);
}

void WriteTarget(const std::filesystem::path& path) {
  Random random(kSeed + 1);
  Gguf g;
  g.Str("general.architecture", "qwen3");
  g.Add(Q8Tensor("token_embd.weight", kHidden, kVocab, 1.0F, random));
  g.Add(Q8Tensor("output.weight", kHidden, kVocab, Spread(kHidden), random));
  g.Write(path);
}

void WriteWideDrafter(const std::filesystem::path& path) {
  Random random(kSeed + 3);
  constexpr std::uint32_t kAttn = kHeads * kHeadDim;
  constexpr std::uint32_t kKv = kKvHeads * kHeadDim;
  constexpr std::uint32_t kDynamic = 2U * kConvK * (kWideHidden / kConvG);
  constexpr std::uint32_t kFcIn = kTaps * kWideHidden;
  Gguf g;
  g.Str("general.architecture", "dflash");
  g.U32("dflash.embedding_length", kWideHidden);
  g.U32("dflash.feed_forward_length", kWideFf);
  g.U32("dflash.attention.head_count", kHeads);
  g.U32("dflash.attention.head_count_kv", kKvHeads);
  g.U32("dflash.attention.key_length", kHeadDim);
  g.U32("dflash.rope.dimension_count", kHeadDim);
  g.U32("dflash.context_length", 4096);
  g.U32("dflash.block_count", kLayers);
  g.F32("dflash.rope.freq_base", 10000.0F);
  g.U32("dflash.block_size", kWideBlock);
  g.U32("dflash.conv_kernel_size", kConvK);
  g.U32("dflash.conv_group_size", kConvG);
  g.U32("dflash.selector_rank", kRank);
  g.U32("dflash.selector_top_k", kTopK);
  g.U32("dflash.attention.sliding_window", kWindow);
  g.U32("tokenizer.ggml.mask_token_id", 1);
  g.Bool("dflash.attention.causal", false);
  g.U32Array("dflash.target_layers", {2, 10, 20, 30, 40});

  const auto matrix = [&](const std::string& name, std::uint32_t columns,
                          std::uint32_t rows) {
    g.Add(Q4KTensor(name, columns, rows, Spread(columns), random));
  };
  const auto dense = [&](const std::string& name, std::uint32_t columns,
                         std::uint32_t rows, float amplitude) {
    g.Add(Bf16Tensor(name, columns, rows, amplitude, random));
  };
  dense("selector_predecessor.weight", kRank, kWideVocab, Spread(kRank));
  dense("selector_successor.weight", kRank, kWideVocab, Spread(kRank));
  dense("selector_hidden.weight", kWideHidden, kRank, Spread(kWideHidden));
  matrix("fc.weight", kFcIn, kWideHidden);
  g.Add(Ones("enc.output_norm.weight", kWideHidden));
  g.Add(Ones("output_norm.weight", kWideHidden));
  std::vector<float> conv(std::size_t{kWideHidden} * kConvK * 2U);
  for (std::size_t i = 0; i < conv.size(); ++i) {
    conv[i] = (i / kWideHidden) % kConvK == 0 ? 1.0F : 0.25F;
  }
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    g.Add(Ones(p + "attn_norm.weight", kWideHidden));
    matrix(p + "attn_q.weight", kWideHidden, kAttn);
    matrix(p + "attn_k.weight", kWideHidden, kKv);
    matrix(p + "attn_v.weight", kWideHidden, kKv);
    matrix(p + "attn_output.weight", kAttn, kWideHidden);
    g.Add(Ones(p + "attn_q_norm.weight", kHeadDim));
    g.Add(Ones(p + "attn_k_norm.weight", kHeadDim));
    g.Add(Ones(p + "ffn_norm.weight", kWideHidden));
    matrix(p + "ffn_gate.weight", kWideHidden, kWideFf);
    matrix(p + "ffn_up.weight", kWideHidden, kWideFf);
    matrix(p + "ffn_down.weight", kWideFf, kWideHidden);
    g.Add(F32Tensor(p + "attn_conv_base", {kWideHidden, kConvK, 2}, conv));
    dense(p + "attn_conv_proj.weight", kWideHidden, kDynamic, 0.002F);
    g.Add(F32Tensor(p + "ffn_conv_base", {kWideHidden, kConvK, 2}, conv));
    dense(p + "ffn_conv_proj.weight", kWideHidden, kDynamic, 0.002F);
  }
  g.Write(path);
}

void WriteWideTarget(const std::filesystem::path& path) {
  Random random(kSeed + 4);
  Gguf g;
  g.Str("general.architecture", "qwen3");
  g.Add(Q8Tensor("token_embd.weight", kWideHidden, kWideVocab, 1.0F, random));
  g.Add(Q8Tensor("output.weight", kWideHidden, kWideVocab, Spread(kWideHidden),
                 random));
  g.Write(path);
}

std::shared_ptr<const superroc::core::GgufReader> Open(
    const std::filesystem::path& path) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  Expect(reader != nullptr, error);
  return std::shared_ptr<const superroc::core::GgufReader>(std::move(reader));
}

// What one level's process hands back.
struct Result {
  std::uint64_t digest{0};
  std::uint64_t prompt_digest{0};
  double median_ms{0};
  double copy_error{0};
  std::vector<float> hidden;
};

void Save(const std::filesystem::path& path, const Result& r) {
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t n = r.hidden.size();
  out.write(reinterpret_cast<const char*>(&r.digest), sizeof r.digest);
  out.write(reinterpret_cast<const char*>(&r.prompt_digest),
            sizeof r.prompt_digest);
  out.write(reinterpret_cast<const char*>(&r.median_ms), sizeof r.median_ms);
  out.write(reinterpret_cast<const char*>(&r.copy_error), sizeof r.copy_error);
  out.write(reinterpret_cast<const char*>(&n), sizeof n);
  out.write(reinterpret_cast<const char*>(r.hidden.data()),
            static_cast<std::streamsize>(n * sizeof(float)));
  Expect(out.good(), "save result");
}

Result Load(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  Result r;
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&r.digest), sizeof r.digest);
  in.read(reinterpret_cast<char*>(&r.prompt_digest), sizeof r.prompt_digest);
  in.read(reinterpret_cast<char*>(&r.median_ms), sizeof r.median_ms);
  in.read(reinterpret_cast<char*>(&r.copy_error), sizeof r.copy_error);
  in.read(reinterpret_cast<char*>(&n), sizeof n);
  Expect(in.good(), "load result");
  r.hidden.resize(n);
  in.read(reinterpret_cast<char*>(r.hidden.data()),
          static_cast<std::streamsize>(n * sizeof(float)));
  Expect(in.good(), "load hidden rows");
  return r;
}

std::uint64_t Fnv(std::uint64_t h, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    h = (h ^ p[i]) * 0x100000001B3ULL;
  }
  return h;
}

// Relative L2 error of the dequantised copy against the Q8_0 values.
double CopyError(const QwenTensorRef& q8, const QwenTensorRef& copy) {
  Expect(q8.type == superroc::core::GgmlType::kQ8_0, "source is Q8_0");
  Expect(copy.type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST &&
             copy.num_elements == q8.num_elements,
         "copy is Q4_0_ROCMFP4_FAST of the source's size");
  std::vector<std::uint8_t> bytes(copy.num_elements / 32U * 17U);
  Expect(hipMemcpy(bytes.data(), copy.data, bytes.size(),
                   hipMemcpyDeviceToHost) == hipSuccess,
         "download copy");
  constexpr std::size_t kChunk = 1U << 16U;
  std::vector<float> want(kChunk);
  std::vector<float> got(kChunk);
  double error = 0;
  double size = 0;
  for (std::size_t at = 0; at < q8.num_elements; at += kChunk) {
    const std::size_t n = std::min(kChunk, q8.num_elements - at);
    quant::DequantizeQ8_0(
        static_cast<const std::uint8_t*>(q8.data) + at / 32U * 34U, want.data(),
        n);
    quant::DequantizeROCMFP4_Fast(bytes.data() + at / 32U * 17U, got.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      const double d = static_cast<double>(want[i]) - got[i];
      error += d * d;
      size += static_cast<double>(want[i]) * want[i];
    }
  }
  return OrInf(std::sqrt(error / size));
}

// Checks which copies this level built and returns their largest error.
double CheckCopies(int level,
                   const superroc::speculative::QwenDFlashWeights& source,
                   const superroc::speculative::QwenDFlashWeights& loaded) {
  double worst = 0;
  std::size_t copies = 0;
  const auto check = [&](const char* name, int from, const QwenTensorRef& q8,
                         const QwenTensorRef& copy, bool print) {
    Expect(
        copy.empty() == (level < from),
        std::string(name) + " copy presence at level " + std::to_string(level));
    if (copy.empty()) {
      return;
    }
    ++copies;
    const double error = CopyError(q8, copy);
    worst = std::max(worst, superroc::test::OrInf(error));
    if (print) {
      std::printf("level %d copy %-14s relative error %.4f\n", level, name,
                  error);
    }
  };
  check("fc", 2, source.fc_projection, loaded.fc_projection_block4, true);
  Expect(loaded.fc_projection.type == superroc::core::GgmlType::kBF16,
         "fc keeps its BF16 matrix");
  for (std::size_t i = 0; i < source.layers.size(); ++i) {
    const auto& s = source.layers[i].transformer;
    const auto& l = loaded.layers[i];
    const bool first = i == 0;
    check("ffn_gate", 1, s.ffn_gate, l.ffn_gate_block4, first);
    check("ffn_up", 1, s.ffn_up, l.ffn_up_block4, first);
    check("ffn_down", 1, s.ffn_down, l.ffn_down_block4, first);
    check("attn_k", 2, s.attn_k, l.attn_k_block4, first);
    check("attn_v", 2, s.attn_v, l.attn_v_block4, first);
    check("attn_q", 3, s.attn_q, l.attn_q_block4, first);
    check("attn_output", 3, s.attn_output, l.attn_output_block4, first);
    Expect(l.transformer.attn_k.type == superroc::core::GgmlType::kBF16 &&
               l.transformer.attn_v.type == superroc::core::GgmlType::kBF16,
           "K and V keep their BF16 matrices");
  }
  std::printf("level %d copies %zu, largest relative error %.4f\n", level,
              copies, worst);
  return worst;
}

int RunLevel(int level, const std::filesystem::path& dir) {
  const std::string value = std::to_string(level);
  setenv("SUPERROC_DFLASH_BLOCK4", value.c_str(), 1);
  const auto drafter = Open(dir / "drafter.gguf");
  const auto target = Open(dir / "target.gguf");
  std::string error;
  const auto source =
      superroc::speculative::QwenDFlashWeights::LoadFromGguf(*drafter, &error);
  Expect(source.has_value(), error);
  auto model = superroc::hip::QwenDFlashGpuModel::CreateWithSharedTarget(
      drafter, target, &error);
  Expect(model != nullptr, error);
  Result result;
  result.copy_error = CheckCopies(level, *source, model->GetWeights());

  auto executor =
      superroc::hip::QwenDFlashGpuExecutor::Create(model, kContext, &error);
  Expect(executor != nullptr, error);
  const std::size_t width = executor->GetTargetFeaturesSize();
  Random random(kSeed + 2);
  std::vector<float> features(width * kInjected);
  for (auto& f : features) {
    f = random.Unit();
  }

  std::uint64_t digest = 0xCBF29CE484222325ULL;
  const superroc::hip::DFlashTrace trace = [&](std::string_view name,
                                               std::span<const float> values) {
    digest = Fnv(digest, name.data(), name.size());
    digest = Fnv(digest, values.data(), values.size_bytes());
    if (name.ends_with("normalized") || name.ends_with(".output")) {
      result.hidden.insert(result.hidden.end(), values.begin(), values.end());
    }
  };
  Expect(executor->InjectTargetContext(features, 0, kInjected, trace),
         "inject");
  const auto drafted = executor->ForwardBlock(
      kAnchor, kInjected, kDrafts, 0.0F, {}, nullptr, nullptr, nullptr, trace);
  Expect(drafted.size() == kDrafts, "three drafts");
  result.digest =
      Fnv(digest, drafted.data(), drafted.size() * sizeof(drafted.front()));
  Expect(
      result.hidden.size() ==
          (std::size_t{kInjected} + (kLayers + 1U) * (kDrafts + 1U)) * kHidden,
      "hidden rows traced");
  for (const float v : result.hidden) {
    Expect(std::isfinite(v), "finite hidden rows");
  }

  // A prompt-sized injection whose last chunk is short keeps BF16.
  {
    constexpr std::uint32_t kPrompt = 256 + kInjected;
    std::vector<float> prompt(width * kPrompt);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      prompt[i] = features[i % features.size()];
    }
    std::uint64_t h = 0xCBF29CE484222325ULL;
    const superroc::hip::DFlashTrace prompt_trace =
        [&](std::string_view name, std::span<const float> values) {
          h = Fnv(h, name.data(), name.size());
          h = Fnv(h, values.data(), values.size_bytes());
        };
    executor->Reset();
    Expect(executor->InjectTargetContext(prompt, 0, kPrompt, prompt_trace),
           "prompt inject");
    result.prompt_digest = h;
  }

  std::vector<double> ms;
  for (int i = 0; i < kWarmups + kTimed; ++i) {
    executor->Reset();
    const auto start = std::chrono::steady_clock::now();
    Expect(executor->InjectTargetContext(features, 0, kInjected),
           "timed inject");
    const auto ids = executor->ForwardBlock(kAnchor, kInjected, kDrafts);
    const auto stop = std::chrono::steady_clock::now();
    Expect(ids.size() == kDrafts, "timed drafts");
    if (i >= kWarmups) {
      ms.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());
    }
  }
  std::sort(ms.begin(), ms.end());
  result.median_ms = ms[ms.size() / 2];
  Save(dir / ("level" + value + ".bin"), result);
  return 0;
}

std::filesystem::path WideResult(const std::filesystem::path& dir, int level,
                                 std::uint32_t rows) {
  return dir /
         ("wide" + std::to_string(level) + "-" + std::to_string(rows) + ".bin");
}

// Checks that level 2 keeps the file's own Q4_K bytes of fc, K and V.
void CheckKept(int level,
               const superroc::speculative::QwenDFlashWeights& source,
               const superroc::speculative::QwenDFlashWeights& loaded) {
  using superroc::core::GgmlType;
  std::size_t kept = 0;
  std::size_t bytes = 0;
  const auto check = [&](const char* name, const QwenTensorRef& file,
                         const QwenTensorRef& dense,
                         const QwenTensorRef& copy) {
    Expect(file.type == GgmlType::kQ4_K, "source is Q4_K");
    Expect(dense.type == GgmlType::kBF16,
           std::string(name) + " keeps its BF16 matrix");
    Expect(copy.empty() == (level < 2),
           std::string(name) + " kept matrix presence");
    if (copy.empty()) {
      return;
    }
    Expect(
        copy.type == GgmlType::kQ4_K && copy.num_elements == file.num_elements,
        std::string(name) + " is kept as Q4_K");
    std::vector<std::uint8_t> host(
        quant::QuantizedRowBytes(GgmlType::kQ4_K, copy.num_elements));
    Expect(hipMemcpy(host.data(), copy.data, host.size(),
                     hipMemcpyDeviceToHost) == hipSuccess,
           "download kept matrix");
    Expect(std::memcmp(host.data(), file.data, host.size()) == 0,
           std::string(name) + " keeps the file's bytes");
    ++kept;
    bytes += host.size();
  };
  check("fc", source.fc_projection, loaded.fc_projection,
        loaded.fc_projection_block4);
  for (std::size_t i = 0; i < source.layers.size(); ++i) {
    const auto& s = source.layers[i].transformer;
    const auto& l = loaded.layers[i];
    check("attn_k", s.attn_k, l.transformer.attn_k, l.attn_k_block4);
    check("attn_v", s.attn_v, l.transformer.attn_v, l.attn_v_block4);
    Expect(l.ffn_gate_block4.empty() && l.ffn_up_block4.empty() &&
               l.ffn_down_block4.empty(),
           "Q4_K feed-forward weights get no copy");
  }
  Expect(kept == (level < 2 ? 0U : 1U + 2U * kLayers), "kept matrices");
  std::printf("Q4_K level %d kept %zu matrices, %zu bytes\n", level, kept,
              bytes);
}

// One round of `rows` rows: that many injected, then a block of as many.
int RunWideLevel(int level, const std::filesystem::path& dir) {
  const std::string value = std::to_string(level);
  setenv("SUPERROC_DFLASH_BLOCK4", value.c_str(), 1);
  const auto drafter = Open(dir / "wide.gguf");
  const auto target = Open(dir / "wide-target.gguf");
  std::string error;
  const auto source =
      superroc::speculative::QwenDFlashWeights::LoadFromGguf(*drafter, &error);
  Expect(source.has_value(), error);
  auto model = superroc::hip::QwenDFlashGpuModel::CreateWithSharedTarget(
      drafter, target, &error);
  Expect(model != nullptr, error);
  CheckKept(level, *source, model->GetWeights());

  auto executor =
      superroc::hip::QwenDFlashGpuExecutor::Create(model, kContext, &error);
  Expect(executor != nullptr, error);
  const std::size_t width = executor->GetTargetFeaturesSize();
  Expect(width == std::size_t{kTaps} * kWideHidden, "fc width");
  Random random(kSeed + 5);
  std::vector<float> features(width * kWidePrompt);
  for (auto& f : features) {
    f = random.Unit();
  }

  std::uint64_t prompt = 0xCBF29CE484222325ULL;
  const superroc::hip::DFlashTrace prompt_trace =
      [&](std::string_view name, std::span<const float> values) {
        prompt = Fnv(prompt, name.data(), name.size());
        prompt = Fnv(prompt, values.data(), values.size_bytes());
      };
  Expect(executor->InjectTargetContext(features, 0, kWidePrompt, prompt_trace),
         "64-row inject");

  for (const std::uint32_t rows : kWideRows) {
    const std::uint32_t drafts = rows - 1U;
    const std::span<const float> input(features.data(), width * rows);
    Result result;
    result.prompt_digest = prompt;
    const superroc::hip::DFlashTrace trace =
        [&](std::string_view name, std::span<const float> values) {
          if (name.ends_with("normalized") || name.ends_with(".output")) {
            result.hidden.insert(result.hidden.end(), values.begin(),
                                 values.end());
          }
        };
    executor->Reset();
    Expect(executor->InjectTargetContext(input, 0, rows, trace), "inject");
    const auto drafted = executor->ForwardBlock(
        kAnchor, rows, drafts, 0.0F, {}, nullptr, nullptr, nullptr, trace);
    Expect(drafted.size() == drafts, "drafts");
    Expect(result.hidden.size() ==
               (std::size_t{rows} + (kLayers + 1U) * rows) * kWideHidden,
           "hidden rows traced");
    for (const float v : result.hidden) {
      Expect(std::isfinite(v), "finite hidden rows");
    }

    std::vector<double> ms;
    for (int i = 0; i < kWarmups + kTimed; ++i) {
      executor->Reset();
      const auto start = std::chrono::steady_clock::now();
      Expect(executor->InjectTargetContext(input, 0, rows), "timed inject");
      const auto ids = executor->ForwardBlock(kAnchor, rows, drafts);
      const auto stop = std::chrono::steady_clock::now();
      Expect(ids.size() == drafts, "timed drafts");
      if (i >= kWarmups) {
        ms.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
      }
    }
    std::sort(ms.begin(), ms.end());
    result.median_ms = ms[ms.size() / 2];
    Save(WideResult(dir, level, rows), result);
  }
  return 0;
}

void Spawn(const std::string& exe, int level, const std::filesystem::path& dir,
           const char* mode = "--level") {
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = fork();
  Expect(pid >= 0, "fork");
  if (pid == 0) {
    const std::string l = std::to_string(level);
    const std::string d = dir.string();
    execl(exe.c_str(), exe.c_str(), mode, l.c_str(), d.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
  int status = 0;
  Expect(waitpid(pid, &status, 0) == pid, "waitpid");
  Expect(WIFEXITED(status) && WEXITSTATUS(status) == 0,
         "level " + std::to_string(level) + " process failed");
}

// Largest relative L2 difference of one hidden row.
double LargestRowDifference(const std::vector<float>& base,
                            const std::vector<float>& other,
                            std::size_t width = kHidden) {
  Expect(base.size() == other.size(), "same hidden rows");
  double worst = 0;
  for (std::size_t at = 0; at < base.size(); at += width) {
    double diff = 0;
    double size = 0;
    for (std::size_t i = at; i < at + width; ++i) {
      const double d = static_cast<double>(other[i]) - base[i];
      diff += d * d;
      size += static_cast<double>(base[i]) * base[i];
    }
    worst = std::max(worst, OrInf(std::sqrt(diff / size)));
  }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string_view(argv[1]) == "--level") {
      return RunLevel(std::atoi(argv[2]), argv[3]);
    }
    if (argc == 4 && std::string_view(argv[1]) == "--wide") {
      return RunWideLevel(std::atoi(argv[2]), argv[3]);
    }
    const std::string exe =
        std::filesystem::read_symlink("/proc/self/exe").string();
    const auto dir = std::filesystem::temp_directory_path() /
                     ("dflash-block4-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
      std::filesystem::path dir;
      ~Cleanup() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
      }
    } cleanup{dir};
    WriteDrafter(dir / "drafter.gguf");
    WriteTarget(dir / "target.gguf");

    Spawn(exe, 0, dir);
    const Result base = Load(dir / "level0.bin");
    std::printf("level 0 digest 0x%016llx\n",
                static_cast<unsigned long long>(base.digest));
    Expect(base.digest == kLevel0Digest,
           "level 0 differs from the recorded earlier round");
    std::printf("level 0 equals the recorded earlier round\n");

    double times[4] = {base.median_ms, 0, 0, 0};
    for (int level = 1; level <= 3; ++level) {
      Spawn(exe, level, dir);
      const Result r = Load(dir / ("level" + std::to_string(level) + ".bin"));
      times[level] = r.median_ms;
      Expect(r.prompt_digest == base.prompt_digest,
             "prompt injection keeps its bytes");
      const double diff = LargestRowDifference(base.hidden, r.hidden);
      std::printf(
          "level %d against level 0: largest relative difference of the "
          "hidden rows %.4f\n",
          level, diff);
      Expect(diff > 0.0 && std::isfinite(diff), "hidden rows move");
      Expect(r.copy_error > 0.0 && r.copy_error < 0.5,
             "4-bit copies stay near the Q8_0 values");
    }
    std::printf("prompt injection equals level 0 at every level\n");
    for (int level = 0; level <= 3; ++level) {
      std::printf("level %d round median of %d: %.3f ms\n", level, kTimed,
                  times[level]);
    }

    WriteWideDrafter(dir / "wide.gguf");
    WriteWideTarget(dir / "wide-target.gguf");
    Spawn(exe, 0, dir, "--wide");
    Spawn(exe, 2, dir, "--wide");
    double worst = 0;
    for (const std::uint32_t rows : kWideRows) {
      const Result zero = Load(WideResult(dir, 0, rows));
      const Result two = Load(WideResult(dir, 2, rows));
      Expect(two.prompt_digest == zero.prompt_digest,
             "64-row injection keeps its bytes");
      const double diff =
          LargestRowDifference(zero.hidden, two.hidden, kWideHidden);
      worst = std::max(worst, superroc::test::OrInf(diff));
      std::printf(
          "Q4_K rows %u: level 2 against level 0: largest relative L2 error "
          "of the hidden rows %.3e\n",
          rows, diff);
      std::printf(
          "Q4_K rows %u: round median of %d: level 0 %.3f ms, level 2 %.3f "
          "ms\n",
          rows, kTimed, zero.median_ms, two.median_ms);
    }
    Expect(worst > 0.0 && worst < kWideLimit,
           "Q4_K hidden rows stay within 2e-3 of level 0");
    std::printf("dflash_block4_test: PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "dflash_block4_test: %s\n", e.what());
    return 1;
  }
}
