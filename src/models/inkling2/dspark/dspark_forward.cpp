#include "src/models/inkling2/dspark/dspark_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"

namespace superroc::models {
namespace {

constexpr std::uint32_t kTapMagic = 0x544B4E49U;  // 'INKT' little-endian
constexpr std::uint32_t kTapVersion = 1;

bool Fail(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
  return false;
}

unsigned WorkerCount() {
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) {
    hw = 1;
  }
  return std::min(hw, 8U);
}

template<typename Fn>
void ParallelFor(std::size_t n, Fn&& fn) {
  const unsigned workers = n >= 1024 ? WorkerCount() : 1U;
  if (workers <= 1U) {
    fn(std::size_t{0}, n);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (unsigned t = 0; t < workers; ++t) {
    const std::size_t begin = n * t / workers;
    const std::size_t end = n * (t + 1U) / workers;
    pool.emplace_back([&, begin, end] { fn(begin, end); });
  }
  for (auto& thread : pool) {
    thread.join();
  }
}

const void* RowPtr(const QwenTensorRef& weight, std::size_t k, std::size_t n) {
  const std::size_t stride = quant::EncodedSizeBytes(weight.type, k);
  return static_cast<const std::uint8_t*>(weight.data) + n * stride;
}

void Project(const QwenTensorRef& weight, std::size_t k, std::size_t n,
             const float* input, std::size_t batch, float* output,
             const float* bias) {
  ParallelFor(n, [&](std::size_t begin, std::size_t end) {
    for (std::size_t row = begin; row < end; ++row) {
      const void* packed = RowPtr(weight, k, row);
      for (std::size_t b = 0; b < batch; ++b) {
        float sum = quant::Dot(weight.type, packed,
                               std::span<const float>(input + b * k, k), k);
        if (bias != nullptr) {
          sum += bias[row];
        }
        output[b * n + row] = sum;
      }
    }
  });
}

void CopyRow(const QwenTensorRef& weight, std::size_t k, std::size_t n,
             float* dst) {
  quant::Dequantize(weight.type, RowPtr(weight, k, n), dst, k);
}

const float* F32(const QwenTensorRef& weight) {
  return static_cast<const float*>(weight.data);
}

void RmsNorm(float* row, const float* weight, std::size_t n, float eps) {
  float sum = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    sum += row[i] * row[i];
  }
  const float inv = 1.0F / std::sqrt(sum / static_cast<float>(n) + eps);
  for (std::size_t i = 0; i < n; ++i) {
    row[i] = row[i] * inv * weight[i];
  }
}

void RmsHeads(float* heads, const float* weight, std::uint32_t n_heads,
              std::uint32_t head_dim, float eps) {
  for (std::uint32_t h = 0; h < n_heads; ++h) {
    RmsNorm(heads + static_cast<std::size_t>(h) * head_dim, weight, head_dim,
            eps);
  }
}

// NEOX (llama.cpp LLM_ARCH_DFLASH / GGML_ROPE_TYPE_NEOX): pair (i, i+half).
void Rope(float* heads, std::uint32_t n_heads, std::uint32_t head_dim,
          std::uint32_t rotary_dim, std::uint32_t pos, float theta) {
  const std::uint32_t half = rotary_dim / 2U;
  for (std::uint32_t h = 0; h < n_heads; ++h) {
    float* x = heads + static_cast<std::size_t>(h) * head_dim;
    for (std::uint32_t i = 0; i < half; ++i) {
      const float exponent =
          static_cast<float>(2U * i) / static_cast<float>(rotary_dim);
      const float inv_freq = 1.0F / std::pow(theta, exponent);
      const float angle = static_cast<float>(pos) * inv_freq;
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      const float x0 = x[i];
      const float x1 = x[i + half];
      x[i] = x0 * c - x1 * s;
      x[i + half] = x0 * s + x1 * c;
    }
  }
}

// Dump: SUPERROC_INK_DSP_DUMP=<dir>. Record = int32 pos + float32[n].
struct InkDspDumpFiles {
  FILE* taps = nullptr;
  FILE* taps_idx = nullptr;
  FILE* proj = nullptr;
  FILE* proj_idx = nullptr;
  FILE* hidden = nullptr;
  FILE* hidden_idx = nullptr;
  FILE* steps = nullptr;
  FILE* steps_idx = nullptr;
  bool ready = false;
  bool failed = false;
};

InkDspDumpFiles& InkDspDump() {
  static InkDspDumpFiles files;
  return files;
}

bool InkDspDumpOpen() {
  InkDspDumpFiles& files = InkDspDump();
  if (files.ready) {
    return true;
  }
  if (files.failed) {
    return false;
  }
  const char* dir = std::getenv("SUPERROC_INK_DSP_DUMP");
  if (dir == nullptr || dir[0] == '\0') {
    files.failed = true;
    return false;
  }
  std::filesystem::create_directories(dir);
  auto openw = [&](const char* name, const char* mode) -> FILE* {
    const std::string path = std::string(dir) + "/" + name;
    FILE* file = std::fopen(path.c_str(), mode);
    if (file == nullptr) {
      std::fprintf(stderr, "SUPERROC_INK_DSP_DUMP cannot open %s\n",
                   path.c_str());
    }
    return file;
  };
  files.taps = openw("taps.bin", "wb");
  files.taps_idx = openw("taps.txt", "w");
  files.proj = openw("proj.bin", "wb");
  files.proj_idx = openw("proj.txt", "w");
  files.hidden = openw("hidden.bin", "wb");
  files.hidden_idx = openw("hidden.txt", "w");
  files.steps = openw("steps.bin", "wb");
  files.steps_idx = openw("steps.txt", "w");
  FILE* meta = openw("meta.txt", "w");
  if (files.taps == nullptr || files.taps_idx == nullptr ||
      files.proj == nullptr || files.proj_idx == nullptr ||
      files.hidden == nullptr || files.hidden_idx == nullptr ||
      files.steps == nullptr || files.steps_idx == nullptr) {
    files.failed = true;
    if (meta != nullptr) {
      std::fclose(meta);
    }
    return false;
  }
  std::fprintf(
      files.taps_idx,
      "# pos nfloat byte_offset (record = int32 pos + float32[nfloat])\n");
  std::fprintf(
      files.proj_idx,
      "# pos nfloat byte_offset (record = int32 pos + float32[nfloat])\n");
  std::fprintf(files.hidden_idx,
               "# pos0 id_last n_rows width byte_offset (record = 4*int32 + "
               "float32[n_rows*width]; rows 1..7 after output_norm)\n");
  std::fprintf(files.steps_idx,
               "# pos0 step id n_hidden n_ctx n_rank byte_offset (record = "
               "6*int32 + hidden + context + state_before + state_after)\n");
  if (meta != nullptr) {
    std::fprintf(meta, "n_embd_enc=9216\nn_embd_dec=2304\nn_embd_tgt=2304\n");
    std::fprintf(meta, "target_layer_ids=5,23,41,48\n");
    std::fprintf(meta, "dump_pos0=35,36,60,100\n");
    std::fclose(meta);
  }
  files.ready = true;
  return true;
}

void InkDspDumpRow(FILE* bin, FILE* idx, std::uint32_t pos, const float* row,
                   std::int32_t nfloat) {
  if (bin == nullptr || idx == nullptr || row == nullptr || nfloat <= 0) {
    return;
  }
  const long off = std::ftell(bin);
  const std::int32_t p = static_cast<std::int32_t>(pos);
  std::fwrite(&p, sizeof(p), 1, bin);
  std::fwrite(row, sizeof(float), static_cast<std::size_t>(nfloat), bin);
  std::fprintf(idx, "pos=%d nfloat=%d byte_offset=%ld\n", static_cast<int>(pos),
               static_cast<int>(nfloat), off);
}

bool InkDspDumpWantPos0(std::uint32_t pos0) {
  return pos0 == 35U || pos0 == 36U || pos0 == 60U || pos0 == 100U;
}

void InkDspDumpHiddenBlock(std::uint32_t pos0, std::uint32_t id_last,
                           const float* rows, std::int32_t n_rows,
                           std::int32_t width) {
  InkDspDumpFiles& files = InkDspDump();
  if (!files.ready || files.hidden == nullptr || files.hidden_idx == nullptr ||
      rows == nullptr || n_rows <= 0 || width <= 0) {
    return;
  }
  const long off = std::ftell(files.hidden);
  const std::int32_t p0 = static_cast<std::int32_t>(pos0);
  const std::int32_t last = static_cast<std::int32_t>(id_last);
  std::fwrite(&p0, sizeof(p0), 1, files.hidden);
  std::fwrite(&last, sizeof(last), 1, files.hidden);
  std::fwrite(&n_rows, sizeof(n_rows), 1, files.hidden);
  std::fwrite(&width, sizeof(width), 1, files.hidden);
  std::fwrite(
      rows, sizeof(float),
      static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(width),
      files.hidden);
  std::fprintf(files.hidden_idx,
               "pos0=%d id_last=%d n_rows=%d width=%d byte_offset=%ld\n",
               static_cast<int>(pos0), static_cast<int>(id_last),
               static_cast<int>(n_rows), static_cast<int>(width), off);
  std::fflush(files.hidden);
  std::fflush(files.hidden_idx);
}

void InkDspDumpStep(std::uint32_t pos0, std::uint32_t step, std::uint32_t id,
                    const float* hidden, std::int32_t n_hidden,
                    const float* context, std::int32_t n_ctx,
                    const float* state_before, const float* state_after,
                    std::int32_t n_rank) {
  InkDspDumpFiles& files = InkDspDump();
  if (!files.ready || files.steps == nullptr || files.steps_idx == nullptr ||
      hidden == nullptr || context == nullptr || state_before == nullptr ||
      state_after == nullptr || n_hidden <= 0 || n_ctx <= 0 || n_rank <= 0) {
    return;
  }
  const long off = std::ftell(files.steps);
  const std::int32_t p0 = static_cast<std::int32_t>(pos0);
  const std::int32_t st = static_cast<std::int32_t>(step);
  const std::int32_t tok = static_cast<std::int32_t>(id);
  std::fwrite(&p0, sizeof(p0), 1, files.steps);
  std::fwrite(&st, sizeof(st), 1, files.steps);
  std::fwrite(&tok, sizeof(tok), 1, files.steps);
  std::fwrite(&n_hidden, sizeof(n_hidden), 1, files.steps);
  std::fwrite(&n_ctx, sizeof(n_ctx), 1, files.steps);
  std::fwrite(&n_rank, sizeof(n_rank), 1, files.steps);
  std::fwrite(hidden, sizeof(float), static_cast<std::size_t>(n_hidden),
              files.steps);
  std::fwrite(context, sizeof(float), static_cast<std::size_t>(n_ctx),
              files.steps);
  std::fwrite(state_before, sizeof(float), static_cast<std::size_t>(n_rank),
              files.steps);
  std::fwrite(state_after, sizeof(float), static_cast<std::size_t>(n_rank),
              files.steps);
  std::fprintf(files.steps_idx,
               "pos0=%d step=%d id=%d n_hidden=%d n_ctx=%d n_rank=%d "
               "byte_offset=%ld\n",
               static_cast<int>(pos0), static_cast<int>(step),
               static_cast<int>(id), static_cast<int>(n_hidden),
               static_cast<int>(n_ctx), static_cast<int>(n_rank), off);
  std::fflush(files.steps);
  std::fflush(files.steps_idx);
}

void Softmax4(const float* x, float* y) {
  float m = x[0];
  for (int i = 1; i < 4; ++i) {
    m = std::max(m, x[i]);
  }
  float sum = 0.0F;
  for (int i = 0; i < 4; ++i) {
    y[i] = std::exp(x[i] - m);
    sum += y[i];
  }
  const float inv = 1.0F / sum;
  for (int i = 0; i < 4; ++i) {
    y[i] *= inv;
  }
}

void MixTaps(const float* weights, const float* taps, std::size_t hidden,
             float* mixed) {
  const float* t0 = taps;
  const float* t1 = taps + hidden;
  const float* t2 = taps + 2U * hidden;
  const float* t3 = taps + 3U * hidden;
  for (std::size_t i = 0; i < hidden; ++i) {
    mixed[i] = weights[0] * t0[i] + weights[1] * t1[i] + weights[2] * t2[i] +
               weights[3] * t3[i];
  }
}

float Silu(float g) {
  // Matches g / (1 + exp(-g)) inside the range that does not overflow.
  if (g > 80.0F) {
    return g;
  }
  if (g < -80.0F) {
    return 0.0F;
  }
  return g / (1.0F + std::exp(-g));
}

float Sigmoid(float x) {
  if (x >= 0.0F) {
    const float z = std::exp(-x);
    return 1.0F / (1.0F + z);
  }
  const float z = std::exp(x);
  return z / (1.0F + z);
}

struct ScoredId {
  float logit = -std::numeric_limits<float>::infinity();
  std::uint32_t id = 0;
};

ScoredId Better(ScoredId a, ScoredId b) {
  const bool a_ok = std::isfinite(a.logit);
  const bool b_ok = std::isfinite(b.logit);
  if (a_ok != b_ok) {
    return a_ok ? a : b;
  }
  if (!a_ok) {
    return a.id <= b.id ? a : b;
  }
  if (b.logit > a.logit || (b.logit == a.logit && b.id < a.id)) {
    return b;
  }
  return a;
}

ScoredId ArgmaxCorrected(const QwenTensorRef& output, std::size_t k,
                         std::size_t n_vocab, const float* hidden,
                         const float* correction, float softcap,
                         float* logit_out) {
  const unsigned workers = n_vocab >= 1024 ? WorkerCount() : 1U;
  std::vector<ScoredId> parts(workers);
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (unsigned t = 0; t < workers; ++t) {
    const std::size_t begin = n_vocab * t / workers;
    const std::size_t end = n_vocab * (t + 1U) / workers;
    pool.emplace_back([&, t, begin, end] {
      ScoredId best;
      best.logit = -std::numeric_limits<float>::infinity();
      best.id = static_cast<std::uint32_t>(begin);
      for (std::size_t row = begin; row < end; ++row) {
        const void* packed = RowPtr(output, k, row);
        const float raw = quant::Dot(output.type, packed,
                                     std::span<const float>(hidden, k), k) +
                          quant::Dot(output.type, packed,
                                     std::span<const float>(correction, k), k);
        const float logit = softcap * std::tanh(raw / softcap);
        if (logit_out != nullptr) {
          logit_out[row] = logit;
        }
        ScoredId cand;
        cand.logit = logit;
        cand.id = static_cast<std::uint32_t>(row);
        best = Better(best, cand);
      }
      parts[t] = best;
    });
  }
  for (auto& thread : pool) {
    thread.join();
  }
  ScoredId best = parts[0];
  for (unsigned t = 1; t < workers; ++t) {
    best = Better(best, parts[t]);
  }
  return best;
}

float Sum(const float* row, std::size_t n) {
  float sum = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    sum += row[i];
  }
  return sum;
}

}  // namespace

bool LoadInkDsparkTapFile(const std::filesystem::path& path,
                          std::uint32_t expect_hidden,
                          std::uint32_t expect_taps,
                          std::vector<InkDsparkTapRecord>* out,
                          std::string* error_msg) {
  if (out == nullptr) {
    return Fail(error_msg, "tap output is null");
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Fail(error_msg, "cannot open tap file " + path.string());
  }
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint32_t n_pos = 0;
  std::uint32_t hidden = 0;
  std::uint32_t n_taps = 0;
  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&version), sizeof(version));
  in.read(reinterpret_cast<char*>(&n_pos), sizeof(n_pos));
  in.read(reinterpret_cast<char*>(&hidden), sizeof(hidden));
  in.read(reinterpret_cast<char*>(&n_taps), sizeof(n_taps));
  if (!in || magic != kTapMagic || version != kTapVersion) {
    return Fail(error_msg, "tap file header is not INKT version 1");
  }
  if (hidden != expect_hidden || n_taps != expect_taps || n_pos == 0) {
    return Fail(error_msg, "tap file hidden, tap count, or length mismatch");
  }
  const std::size_t width = static_cast<std::size_t>(n_taps) * hidden;
  out->clear();
  out->reserve(n_pos);
  for (std::uint32_t i = 0; i < n_pos; ++i) {
    InkDsparkTapRecord rec;
    in.read(reinterpret_cast<char*>(&rec.token_id), sizeof(rec.token_id));
    rec.taps.resize(width);
    in.read(reinterpret_cast<char*>(rec.taps.data()),
            static_cast<std::streamsize>(width * sizeof(float)));
    if (!in) {
      return Fail(error_msg, "tap file truncated");
    }
    for (const float value : rec.taps) {
      if (!std::isfinite(value)) {
        return Fail(error_msg, "tap file has a non-finite value");
      }
    }
    out->push_back(std::move(rec));
  }
  return true;
}

InkDsparkSession::InkDsparkSession(const InkDsparkWeights& draft,
                                   const InkDsparkTargetHead& head)
    : draft_(draft), head_(head) {
  // The host forward below is the classic sidecar's (fuse rows, hidden_out);
  // the markov-context variant runs on the device session only.
  if (draft_.config.has_markov_context) {
    throw std::runtime_error(
        "host Ink DSpark session reads the classic sidecar only");
  }
  const auto& cfg = draft_.config;
  const std::size_t block = cfg.block_size;
  const std::size_t h = cfg.hidden;
  const std::size_t q = static_cast<std::size_t>(cfg.n_head) * cfg.head_dim;
  const std::size_t kv = static_cast<std::size_t>(cfg.n_kv) * cfg.head_dim;
  const std::size_t ring = static_cast<std::size_t>(cfg.block_size) + 1U;
  anchor_.assign(ring * h, 0.0F);
  anchor_tag_.assign(ring, std::numeric_limits<std::uint32_t>::max());
  cache_k_.resize(cfg.n_layer);
  cache_v_.resize(cfg.n_layer);
  hidden_.assign(block * h, 0.0F);
  normed_.assign(block * h, 0.0F);
  query_.assign(block * q, 0.0F);
  key_.assign(block * kv, 0.0F);
  value_.assign(block * kv, 0.0F);
  attn_.assign(block * q, 0.0F);
  proj_.assign(block * h, 0.0F);
  gate_.assign(block * cfg.n_ff, 0.0F);
  up_.assign(block * cfg.n_ff, 0.0F);
  mix_.assign(h, 0.0F);
  state_.assign(cfg.markov_rank, 0.0F);
  state_next_.assign(cfg.markov_rank, 0.0F);
  prev_embd_.assign(cfg.markov_rank, 0.0F);
  joint_.assign(2U * cfg.markov_rank + 2U * h, 0.0F);
  y_.assign(3U * cfg.markov_rank, 0.0F);
  corr_.assign(h, 0.0F);
}

bool InkDsparkSession::Inject(std::uint32_t position, const float* taps,
                              float* anchor_sum, std::string* error_msg) {
  const auto& cfg = draft_.config;
  if (taps == nullptr) {
    return Fail(error_msg, "inject taps are null");
  }
  if (position != n_pos_) {
    return Fail(error_msg, "inject position is not the next committed token");
  }
  const std::size_t h = cfg.hidden;
  const std::size_t kv = static_cast<std::size_t>(cfg.n_kv) * cfg.head_dim;
  const float* fuse = F32(draft_.fuse);
  for (std::uint32_t layer_i = 0; layer_i < cfg.n_layer; ++layer_i) {
    const InkDsparkLayer& layer = draft_.layers[layer_i];
    float w[4];
    Softmax4(fuse + static_cast<std::size_t>(layer_i) * 4U, w);
    MixTaps(w, taps, h, mix_.data());
    RmsNorm(mix_.data(), F32(layer.dflare_norm), h, cfg.rms_eps);
    Project(layer.attn_k_ctx, h, kv, mix_.data(), 1, key_.data(), nullptr);
    RmsHeads(key_.data(), F32(layer.attn_k_ctx_norm), cfg.n_kv, cfg.head_dim,
             cfg.rms_eps);
    Rope(key_.data(), cfg.n_kv, cfg.head_dim, cfg.rotary_dim, position,
         cfg.rope_theta);
    Project(layer.attn_v_ctx, h, kv, mix_.data(), 1, value_.data(), nullptr);
    auto& cache_k = cache_k_[layer_i];
    auto& cache_v = cache_v_[layer_i];
    cache_k.insert(cache_k.end(), key_.begin(), key_.begin() + kv);
    cache_v.insert(cache_v.end(), value_.begin(), value_.begin() + kv);
  }
  float w[4];
  Softmax4(fuse + 3U * 4U, w);
  MixTaps(w, taps, h, mix_.data());
  RmsNorm(mix_.data(), F32(draft_.dspark_norm), h, cfg.rms_eps);
  const std::size_t slot =
      static_cast<std::size_t>(position) % anchor_tag_.size();
  std::copy(mix_.begin(), mix_.begin() + static_cast<std::ptrdiff_t>(h),
            anchor_.begin() + static_cast<std::ptrdiff_t>(slot * h));
  anchor_tag_[slot] = position;
  if (anchor_sum != nullptr) {
    *anchor_sum = Sum(mix_.data(), h);
  }
  if (InkDspDumpOpen()) {
    const std::int32_t n_taps =
        static_cast<std::int32_t>(4U * static_cast<std::uint32_t>(h));
    InkDspDumpRow(InkDspDump().taps, InkDspDump().taps_idx, position, taps,
                  n_taps);
    InkDspDumpRow(InkDspDump().proj, InkDspDump().proj_idx, position,
                  mix_.data(), static_cast<std::int32_t>(h));
    std::fflush(InkDspDump().taps);
    std::fflush(InkDspDump().taps_idx);
    std::fflush(InkDspDump().proj);
    std::fflush(InkDspDump().proj_idx);
  }
  ++n_pos_;
  return true;
}

bool InkDsparkSession::DraftBlock(std::uint32_t pos0, std::uint32_t id_last,
                                  std::uint32_t n_new, std::uint32_t* ids,
                                  InkDsparkBlockStats* stats,
                                  std::string* error_msg, float* logits) {
  const auto& cfg = draft_.config;
  if (ids == nullptr) {
    return Fail(error_msg, "draft id output is null");
  }
  if (n_new < 1 || n_new >= cfg.block_size) {
    return Fail(error_msg, "draft length must be 1..7");
  }
  if (pos0 == 0 || pos0 != n_pos_) {
    return Fail(error_msg, "draft position is not the next token after inject");
  }
  if (id_last >= cfg.vocab_padded) {
    return Fail(error_msg, "anchor token id is outside the padded vocab");
  }
  const std::size_t slot =
      static_cast<std::size_t>(pos0 - 1U) % anchor_tag_.size();
  if (anchor_tag_[slot] != pos0 - 1U) {
    return Fail(error_msg, "anchor feature for pos0-1 is not in the ring");
  }
  const std::size_t h = cfg.hidden;
  const std::size_t qdim = static_cast<std::size_t>(cfg.n_head) * cfg.head_dim;
  const std::size_t kv = static_cast<std::size_t>(cfg.n_kv) * cfg.head_dim;
  const std::uint32_t block = cfg.block_size;
  const float scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
  const std::uint32_t gqa = cfg.n_head / cfg.n_kv;

  CopyRow(head_.token_embd, h, id_last, hidden_.data());
  RmsNorm(hidden_.data(), F32(head_.token_embd_norm), h, head_.rms_eps);
  for (std::uint32_t row = 1; row < block; ++row) {
    std::copy(F32(draft_.mask_embd), F32(draft_.mask_embd) + h,
              hidden_.begin() + static_cast<std::ptrdiff_t>(row * h));
  }

  for (std::uint32_t layer_i = 0; layer_i < cfg.n_layer; ++layer_i) {
    const InkDsparkLayer& layer = draft_.layers[layer_i];
    for (std::uint32_t row = 0; row < block; ++row) {
      std::copy(hidden_.begin() + static_cast<std::ptrdiff_t>(row * h),
                hidden_.begin() + static_cast<std::ptrdiff_t>((row + 1) * h),
                normed_.begin() + static_cast<std::ptrdiff_t>(row * h));
      RmsNorm(normed_.data() + row * h, F32(layer.attn_norm), h, cfg.rms_eps);
    }
    Project(layer.attn_q, h, qdim, normed_.data(), block, query_.data(),
            nullptr);
    Project(layer.attn_k, h, kv, normed_.data(), block, key_.data(), nullptr);
    Project(layer.attn_v, h, kv, normed_.data(), block, value_.data(), nullptr);
    if (layer_i == 0 && stats != nullptr) {
      stats->q0_sum = Sum(query_.data(), qdim);
    }
    for (std::uint32_t row = 0; row < block; ++row) {
      RmsHeads(query_.data() + row * qdim, F32(layer.attn_q_norm), cfg.n_head,
               cfg.head_dim, cfg.rms_eps);
      RmsHeads(key_.data() + row * kv, F32(layer.attn_k_norm), cfg.n_kv,
               cfg.head_dim, cfg.rms_eps);
      Rope(query_.data() + row * qdim, cfg.n_head, cfg.head_dim, cfg.rotary_dim,
           pos0 + row, cfg.rope_theta);
      Rope(key_.data() + row * kv, cfg.n_kv, cfg.head_dim, cfg.rotary_dim,
           pos0 + row, cfg.rope_theta);
    }

    const bool local = cfg.local_layer[layer_i] != 0;
    const std::uint32_t window = cfg.runtime_window;
    const std::uint32_t hist_end = pos0;
    const std::uint32_t hist_start =
        local && hist_end + 1U > window ? hist_end + 1U - window : 0U;
    const float* cache_k = cache_k_[layer_i].data();
    const float* cache_v = cache_v_[layer_i].data();
    for (std::uint32_t tok = 0; tok < block; ++tok) {
      for (std::uint32_t head = 0; head < cfg.n_head; ++head) {
        const std::uint32_t kv_head = head / gqa;
        const float* q_ptr = query_.data() + tok * qdim + head * cfg.head_dim;
        scores_.clear();
        std::vector<const float*> values;
        auto push = [&](const float* k_ptr, const float* v_ptr) {
          float dot = 0.0F;
          for (std::uint32_t d = 0; d < cfg.head_dim; ++d) {
            dot += q_ptr[d] * k_ptr[d];
          }
          scores_.push_back(dot * scale);
          values.push_back(v_ptr);
        };
        for (std::uint32_t pos = hist_start; pos < hist_end; ++pos) {
          // block_uniform: every row uses the anchor's window.
          if (local && pos0 - pos >= window) {
            continue;
          }
          const std::size_t off =
              static_cast<std::size_t>(pos) * kv +
              static_cast<std::size_t>(kv_head) * cfg.head_dim;
          push(cache_k + off, cache_v + off);
        }
        for (std::uint32_t p = 0; p < block; ++p) {
          if (local && p >= window) {
            continue;
          }
          const std::size_t off =
              static_cast<std::size_t>(p) * kv +
              static_cast<std::size_t>(kv_head) * cfg.head_dim;
          push(key_.data() + off, value_.data() + off);
        }
        float* out = attn_.data() + tok * qdim + head * cfg.head_dim;
        if (scores_.empty()) {
          std::fill(out, out + cfg.head_dim, 0.0F);
          continue;
        }
        float max_score = scores_[0];
        for (const float score : scores_) {
          max_score = std::max(max_score, score);
        }
        float denom = 0.0F;
        for (float& score : scores_) {
          score = std::exp(score - max_score);
          denom += score;
        }
        const float inv = 1.0F / (denom + 1e-9F);
        for (float& score : scores_) {
          score *= inv;
        }
        for (std::uint32_t d = 0; d < cfg.head_dim; ++d) {
          float acc = 0.0F;
          for (std::size_t s = 0; s < scores_.size(); ++s) {
            acc += scores_[s] * values[s][d];
          }
          out[d] = acc;
        }
      }
    }

    Project(layer.attn_output, qdim, h, attn_.data(), block, proj_.data(),
            nullptr);
    for (std::size_t i = 0; i < block * h; ++i) {
      hidden_[i] += proj_[i];
    }
    for (std::uint32_t row = 0; row < block; ++row) {
      std::copy(hidden_.begin() + static_cast<std::ptrdiff_t>(row * h),
                hidden_.begin() + static_cast<std::ptrdiff_t>((row + 1) * h),
                normed_.begin() + static_cast<std::ptrdiff_t>(row * h));
      RmsNorm(normed_.data() + row * h, F32(layer.ffn_norm), h, cfg.rms_eps);
    }
    Project(layer.ffn_gate, h, cfg.n_ff, normed_.data(), block, gate_.data(),
            nullptr);
    Project(layer.ffn_up, h, cfg.n_ff, normed_.data(), block, up_.data(),
            nullptr);
    const std::size_t ffn_n = block * cfg.n_ff;
    for (std::size_t i = 0; i < ffn_n; ++i) {
      gate_[i] = Silu(gate_[i]) * up_[i];
    }
    Project(layer.ffn_down, cfg.n_ff, h, gate_.data(), block, proj_.data(),
            nullptr);
    for (std::size_t i = 0; i < block * h; ++i) {
      hidden_[i] += proj_[i];
    }
  }

  for (std::uint32_t row = 0; row < block; ++row) {
    std::copy(hidden_.begin() + static_cast<std::ptrdiff_t>(row * h),
              hidden_.begin() + static_cast<std::ptrdiff_t>((row + 1) * h),
              normed_.begin() + static_cast<std::ptrdiff_t>(row * h));
    RmsNorm(normed_.data() + row * h, F32(draft_.output_norm), h, cfg.rms_eps);
  }
  if (stats != nullptr) {
    stats->hidden_row1_sum = Sum(normed_.data() + h, h);
  }
  const bool dump_block = InkDspDumpWantPos0(pos0) && InkDspDumpOpen();
  if (dump_block) {
    const std::int32_t n_rows = static_cast<std::int32_t>(block - 1U);
    InkDspDumpHiddenBlock(pos0, id_last, normed_.data() + h, n_rows,
                          static_cast<std::int32_t>(h));
  }

  const float* context = anchor_.data() + slot * h;
  std::fill(state_.begin(), state_.end(), 0.0F);
  std::uint32_t prev = id_last;
  const std::size_t rank = cfg.markov_rank;
  for (std::uint32_t link = 0; link < n_new; ++link) {
    const float* row = normed_.data() + static_cast<std::size_t>(link + 1U) * h;
    std::vector<float> state_before;
    if (dump_block) {
      state_before.assign(state_.begin(), state_.end());
    }
    CopyRow(draft_.markov_w1, rank, prev, prev_embd_.data());
    std::copy(state_.begin(), state_.end(), joint_.begin());
    std::copy(prev_embd_.begin(), prev_embd_.end(), joint_.begin() + rank);
    std::copy(row, row + h, joint_.begin() + 2U * rank);
    std::copy(context, context + h, joint_.begin() + 2U * rank + h);
    Project(draft_.joint_proj, joint_.size(), y_.size(), joint_.data(), 1,
            y_.data(), F32(draft_.joint_proj_bias));
    for (std::size_t i = 0; i < rank; ++i) {
      const float gate = Sigmoid(y_[i]);
      const float cand = std::tanh(y_[rank + i]);
      state_next_[i] = cand + gate * (state_[i] - cand);
    }
    state_.swap(state_next_);
    for (std::size_t i = 0; i < rank; ++i) {
      prev_embd_[i] = std::tanh(y_[2U * rank + i]);
    }
    Project(draft_.hidden_out, rank, h, prev_embd_.data(), 1, corr_.data(),
            F32(draft_.hidden_out_bias));
    const ScoredId picked = ArgmaxCorrected(
        head_.output, h, cfg.vocab_unpadded, row, corr_.data(), cfg.softcap,
        logits == nullptr
            ? nullptr
            : logits + static_cast<std::size_t>(link) * cfg.vocab_unpadded);
    if (!std::isfinite(picked.logit) || picked.id >= cfg.vocab_unpadded) {
      return Fail(error_msg, "draft logit is not finite");
    }
    ids[link] = picked.id;
    if (dump_block) {
      InkDspDumpStep(pos0, link, picked.id, row, static_cast<std::int32_t>(h),
                     context, static_cast<std::int32_t>(h), state_before.data(),
                     state_.data(), static_cast<std::int32_t>(rank));
    }
    if (link == 0 && stats != nullptr) {
      stats->first_logit = picked.logit;
      stats->first_id = picked.id;
    }
    prev = picked.id;
  }
  return true;
}

}  // namespace superroc::models
