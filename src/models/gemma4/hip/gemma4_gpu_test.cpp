// gemma4_gpu_test -- the gemma4 GPU engine against the CPU reference.
//
// Usage:
//   gemma4_gpu_test --load FILE [FILE ...]
//       loads each file (bind, upload, warm-up, state), prints the device
//       bytes and frees it.
//   gemma4_gpu_test FILE --block-gate BLOCKS.bin [--floor FLOOR.bin]
//                   [--blocks "0 5 29"]
//       per-block isolation: each listed block runs alone on the GPU for every
//       row of the CPU reference's export (gemma4_reference_test
//       --export-blocks, or a tail export with --export-rows-from), fed the
//       CPU block input of that row and the CPU's K/V history at absolute
//       positions (the export's row offset + row); every traced tensor is
//       compared with the CPU's (worst
//       row's relative error; NaN fails; expert ids must be equal; a tensor
//       the CPU traces and the GPU does not fails, except full-block K).
//       With --floor (an export of other numerics run on the same block
//       inputs, gemma4_reference_test --replay-inputs) the bar per tensor is
//       max(1e-4, 0.5 x the floor's error against BLOCKS.bin) and expert ids
//       may differ in at most half as many places as the floor's.
//       Three stages are also run alone on the twin's own inputs (attention
//       from its roped Q over its history; routing from its router logits;
//       routed experts from their input with the twin's ids and weights)
//       against the plain 1e-4 bar, with ids equal.
//       --inject NAME runs the engine with a deliberate defect (gate
//       calibration: expert-scale-twice, v-norm-skipped, rope-factors-ignored,
//       window-off-by-one, layer-output-scale-missing, ffn-norm-swapped,
//       expert-weight-swap).
//   gemma4_gpu_test FILE --teacher R1.bin[,R2.bin...] [--max-context N]
//       decode steps over each record's prompt and continuation ids (a
//       reference record: magic, vocab, prompt length, continuation length,
//       ids, then one logits row per id), KL(record || GPU) per row and
//       top-1 agreement, aggregated over the records; fails above --max-kl
//       or below --min-top1 (the CPU float-vs-twin floor, CONTRACT 9.1).
//   gemma4_gpu_test FILE --ppl IDS.bin [--ctx 4096] [--chunks 1]
//                   [--score-from S] [--ppl-rows N]
//       perplexity in the CPU reference's scoring, once with the prompt pass
//       over the first half and once with decode steps only, plus the
//       prompt-pass and decode rates.
//   gemma4_gpu_test FILE --prompt-vs-step IDS.bin --lens "64 1024 2049"
//       per length, the last row's logits of the prompt pass against the
//       same ids through decode steps (KL, relative error, top-1).
//   gemma4_gpu_test FILE --score-paths IDS.bin [--every 28]
//                   [--paths "1 8 48 8-5 p0 p64"] [--copy 84] [--no-bos]
//                   [--out FILE]
//       one text scored along every path a session can take: decode steps,
//       check passes of several lengths (also with refused rows behind each),
//       and prompt passes that end at every 28th place, whole and in chunks.
//       Prints each path's loss and its largest distance from the steps.
//   gemma4_gpu_test FILE --pass-ends IDS.bin [--lens "1 2 17 63 64 65"]
//       the last row computed at the end of a pass of each length, behind a
//       pass over the rows before: its logits and the whole state must be
//       those of one pass over all ids, bit for bit. Exit 1 otherwise.
//   gemma4_gpu_test FILE --split-check IDS.bin --cut K
//                   [--cuts "K1 K2 ..."]
//       one Prefill over all ids against Prefill(0..cut) + Prefill(cut..end)
//       per cut; the final logits comparison reports bit-identical yes or no,
//       and with the prompt capture on also every block and stage. Exit 1
//       on any difference. --plant-split-diff flips one bit of the split
//       pass's first logit (a test of the check itself: must exit 1).
//   gemma4_gpu_test FILE --state IDS.bin [--starts "300 1100 2100"]
//       snapshot, restore (cold and over a warm session) and rollback must
//       replay bit-identical logits; refusals fail closed.
//   gemma4_gpu_test FILE --snapshot-copy
//       StateCopy: CopyTo matches the vector snapshot, restore from
//       FromBytes and from the live copy match the vector restore, a
//       foreign geometry is refused, and a planted missing last ring run
//       fails.
//   gemma4_gpu_test FILE --verify-check IDS.bin [--starts "300 1100 2100"]
//       Verify of N = 1..5 rows against N single decode steps: rows
//       bit-identical, argmax equal, rollback + re-verify equal.
//   gemma4_gpu_test FILE --state-checks IDS.bin
//       state and bound checks: Generate refuses a 32-bit-wrapped count,
//       VerifyHidden is null after Reset / a failed Verify / RestoreSnapshot,
//       a snapshot with forged header geometry is refused, and a crafted
//       misaligned quantized row is refused at bind. Exit 0 when all pass.
//   gemma4_gpu_test FILE --dump-hidden IDS1[,IDS2...] OUT.f32 [--rows 1024]
//       final-norm hidden rows of decode steps over the ids (head study).
//   gemma4_gpu_test FILE --bench IDS.bin [--contexts "512 4096 32768"]
//                   [--steps 64]
//       prompt-pass and greedy decode rates per context; the first
//       context's device-argmax tokens must equal the host-argmax path's.
//       GEMMA4_STAGE_TIMES=1 prints that generate's last step, summed over
//       the blocks.
//   gemma4_gpu_test FILE --draft-bench IDS.bin --drafter FILE
//                   [--depths "1 2 3 4"] [--contexts "512 4096"]
//                   [--steps 128]
//       first the view check (one depth-4 chain from the live session view
//       must equal the chain from a view rebuilt by hand out of a
//       snapshot); then per context and depth, from one snapshot of the
//       warmed start state: whether the drafted tokens equal the plain
//       Generate tokens, the acceptance, tokens per cycle, and the decode
//       rate with and without the drafter. The head is the same built-in
//       row list as --draft-prompts.
//   gemma4_gpu_test FILE --draft-prompts P1[,P2...] --drafter FILE
//                   [--depths "1 2 3 4"] [--tokens 200]
//                   [--shortlist FILE|full]
//       the same comparison per prompt record (the --teacher format; its
//       prompt ids prefill the session) and depth. The head scores the
//       built-in row list unless --shortlist is "full" or a file of int32
//       ids (comma-separated list: one pass each). A pass prints the draft
//       step time next to the acceptance. --draft-fallback off keeps that
//       head for the whole request (measurement only; the default counts
//       misses and may score the full head).
//   gemma4_gpu_test FILE --draft-ids F1.ids[,F2.ids...] --drafter FILE
//                   [--depths "1 2 3 4"] [--tokens 200] [--shortlist FILE|full]
//                   [--draft-fallback off]
//       the same comparison per raw prompt-ids file (int32 LE ids, used as
//       the prefill ids) and depth.
//   gemma4_gpu_test FILE --draft-modes IDS.bin --drafter FILE [--tokens 64]
//       drafted tokens against plain, with the built-in list held in list
//       mode and again held in full-head mode.
//   gemma4_gpu_test FILE --chat TEXT --max-new N [--tokenizer-from FILE]
//       one user turn, generation prompt on and thinking off. Greedy
//       decoding stops on the tokenizer's stop tokens or after N kept
//       tokens. The tokenizer is FILE, or the model file when omitted.
//   IDS.bin of --split-check, --state, --verify-check and --state-checks may
//   also be a text file (.md, .txt): its first 3000 tokens are used.
//   gemma4_gpu_test --gemv-check
//       synthetic rows, no weight file: shared-slot Q/K/V against one GEMV
//       per matrix, the dense feed-forward's two entries against each
//       other, and the F32 router GEMV against the T = 1 router product.
//
// Exit 0 on success, 1 on a failure or a gate miss, 77 without arguments.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/gemma4/hip/gemma4_engine.hpp"
#include "src/models/gemma4/hip/gemma4_head_rows.inc"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "src/models/gemma4/hip/gemma4_mtp.hpp"
#include "src/models/gemma4/hip/gemma4_npu.hpp"
#include "src/models/gemma4/hip/gemma4_router.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/mtp/kat_mtp_pmin.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/npu/level_blocks.hpp"
#include "src/npu/level_stream.hpp"
#include "src/npu/npu_gemm.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/weight_rows.hpp"
#include "tests/testing/arguments.hpp"
#include "tests/testing/kept_row.hpp"
#include "tests/testing/or_inf.hpp"

namespace g4 = superroc::models::gemma4::gpu;

namespace {

constexpr double kBlockTolerance = 1e-4;

/// --inject NAME: a deliberate defect (gate calibration, CONTRACT 9.1).
g4::EngineInject g_inject = g4::EngineInject::kNone;
// --ring-poison: PoisonRingForTest before the split check's snapshot
// restore, so rows the snapshot does not carry are NaN instead of
// stale-but-plausible memory.
bool g_ring_poison = false;

/// --draft-fallback off disables the miss window (measurement only).
bool g_draft_fallback = true;

bool ParseInject(std::string_view name) {
  static const std::pair<const char*, g4::EngineInject> kNames[] = {
      {"none", g4::EngineInject::kNone},
      {"expert-scale-twice", g4::EngineInject::kExpertScaleTwice},
      {"v-norm-skipped", g4::EngineInject::kVNormSkipped},
      {"rope-factors-ignored", g4::EngineInject::kRopeFactorsIgnored},
      {"window-off-by-one", g4::EngineInject::kWindowOffByOne},
      {"layer-output-scale-missing",
       g4::EngineInject::kLayerOutputScaleMissing},
      {"ffn-norm-swapped", g4::EngineInject::kFfnNormSwapped},
      {"expert-weight-swap", g4::EngineInject::kExpertWeightSwap},
      {"expert-eighth-wrong", g4::EngineInject::kExpertEighthWrong},
      {"expert-one-id-wrong", g4::EngineInject::kExpertOneIdWrong},
  };
  for (const auto& [n, v] : kNames) {
    if (name == n) {
      g_inject = v;
      return true;
    }
  }
  return false;
}

using File = std::unique_ptr<FILE, int (*)(FILE*)>;

File Open(const std::string& path, const char* mode) {
  return File(std::fopen(path.c_str(), mode), &std::fclose);
}

bool Get32(FILE* f, std::uint32_t* v) {
  return std::fread(v, sizeof(*v), 1, f) == 1;
}

/// The ids of a self-check: a file of raw ids (int32 LE), or the first 3000
/// tokens of a text file (.md, .txt) in the vocabulary of the model.
std::vector<std::int32_t> CheckIds(const std::string& model,
                                   const std::string& path) {
  std::vector<std::int32_t> ids;
  File f = Open(path, "rb");
  if (!f) {
    return ids;
  }
  if (!path.ends_with(".md") && !path.ends_with(".txt")) {
    std::int32_t v = 0;
    while (std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
    return ids;
  }
  std::string text;
  char part[4096];
  for (std::size_t n; (n = std::fread(part, 1, sizeof(part), f.get())) > 0;) {
    text.append(part, n);
  }
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(
      model, &error, superroc::core::GgufReader::FileRole::kMetadata);
  const auto tokenizer =
      reader ? superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader,
                                                                     &error)
             : nullptr;
  if (tokenizer == nullptr) {
    std::printf("no tokenizer in %s: %s\n", model.c_str(), error.c_str());
    return ids;
  }
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = true;
  options.add_eos = false;
  const auto encoded = tokenizer->Encode(text, options);
  ids.assign(encoded.begin(), encoded.begin() + std::min<std::ptrdiff_t>(
                                                    std::ssize(encoded), 3000));
  return ids;
}

int Load(int argc, char** argv) {
  int bad = 0;
  for (int i = 2; i < argc; ++i) {
    std::string error;
    g4::EngineOptions opt;
    opt.max_context = 8192;
    auto engine = g4::Engine::Load(argv[i], opt, &error);
    if (!engine) {
      std::printf("LOAD_FAIL %s: %s\n", argv[i], error.c_str());
      ++bad;
      continue;
    }
    std::printf("LOAD_OK %s: weights %zu B, state %zu B (context %u)\n",
                argv[i], engine->WeightBytes(), engine->StateBytes(),
                opt.max_context);
  }
  std::printf("RESULT load %d/%d\n", argc - 2 - bad, argc - 2);
  return bad == 0 ? 0 : 1;
}

struct Tensor {
  std::uint32_t width{0};
  std::uint32_t rows{0};
  std::vector<float> data;
};

constexpr std::uint32_t kExportMagic = 0x4B423447U;
constexpr std::uint32_t kExportMagicOffset = 0x4F423447U;
/// The sliding ring rows (the engine's kRingRows): a query at absolute
/// position p reads ring slots (t % kSlidingRingRows) for its keys t.
constexpr std::uint32_t kSlidingRingRows = 3072;

struct BlockExport {
  std::uint32_t rows{0};    // exported rows [offset, offset + rows)
  std::uint32_t offset{0};  // row offset N (0: the legacy full-prompt layout)
  std::uint32_t hidden{0};
  std::vector<float> input;  // [rows][hidden]
  std::vector<float> k;      // history from hist_start ([rows] when offset 0)
  std::vector<float> v;
  std::uint32_t hist_start{0};
  std::map<std::string, Tensor> tensors;
};

bool ReadTensors(FILE* f, std::map<std::string, Tensor>* out) {
  std::uint32_t count = 0;
  if (!Get32(f, &count)) {
    return false;
  }
  for (std::uint32_t i = 0; i < count; ++i) {
    std::uint32_t len = 0;
    if (!Get32(f, &len)) {
      return false;
    }
    std::string name(len, '\0');
    Tensor t;
    if (std::fread(name.data(), 1, len, f) != len || !Get32(f, &t.width) ||
        !Get32(f, &t.rows)) {
      return false;
    }
    t.data.resize(static_cast<std::size_t>(t.width) * t.rows);
    if (std::fread(t.data.data(), sizeof(float), t.data.size(), f) !=
        t.data.size()) {
      return false;
    }
    (*out)[name] = std::move(t);
  }
  return true;
}

/// Every block of an --export-blocks file: the legacy layout (offset 0,
/// histories of `rows` rows) and the tail layout (offset N, sliding history
/// from N - window, full V-hat history from 0).
bool ReadExport(const std::string& path,
                const superroc::models::gemma4::Config& cfg,
                std::vector<BlockExport>* ex, std::uint32_t* rows_out,
                std::uint32_t* offset_out) {
  File f = Open(path, "rb");
  std::uint32_t magic = 0, nb = 0, rows = 0, hidden = 0, offset = 0;
  if (!f || !Get32(f.get(), &magic) ||
      (magic != kExportMagic && magic != kExportMagicOffset) ||
      !Get32(f.get(), &nb) || !Get32(f.get(), &rows) ||
      !Get32(f.get(), &hidden)) {
    return false;
  }
  if (magic == kExportMagicOffset && !Get32(f.get(), &offset)) {
    return false;
  }
  ex->assign(nb, {});
  for (std::uint32_t b = 0; b < nb; ++b) {
    BlockExport& e = (*ex)[b];
    e.rows = rows;
    e.offset = offset;
    e.hidden = hidden;
    const std::size_t kw =
        static_cast<std::size_t>(cfg.HeadCountKv(b)) * cfg.HeadDim(b);
    const std::uint32_t hstart =
        cfg.IsFull(b)
            ? 0
            : (offset > cfg.sliding_window ? offset - cfg.sliding_window : 0);
    e.hist_start = hstart;
    const std::size_t hcount = static_cast<std::size_t>(offset) + rows - hstart;
    e.input.resize(static_cast<std::size_t>(rows) * hidden);
    e.k.resize(hcount * kw);
    e.v.resize(hcount * kw);
    if (std::fread(e.input.data(), sizeof(float), e.input.size(), f.get()) !=
            e.input.size() ||
        std::fread(e.k.data(), sizeof(float), e.k.size(), f.get()) !=
            e.k.size() ||
        std::fread(e.v.data(), sizeof(float), e.v.size(), f.get()) !=
            e.v.size() ||
        !ReadTensors(f.get(), &e.tensors)) {
      return false;
    }
  }
  *rows_out = rows;
  *offset_out = offset;
  return true;
}

/// Worst row's relative error of `x` against `ref` (both rows x width);
/// infinity on a non-finite row.
// Bars of the experts stage (CONTRACT 9.1.5).
constexpr double kExpertsMedianBar = 1e-6;
constexpr double kExpertsWorstBar = 1e-2;
constexpr double kExpertsOverShare = 0.05;
constexpr std::size_t kExpertsMaxCodes = 2;
constexpr double kExpertsZeroCodeBar = 1e-5;
// Rows above this error are classified by their codes (reported); rows at
// or below it pass both conditions by construction.
constexpr double kExpertsClassifyFloor = 1e-6;

double WorstRowRel(const std::vector<float>& x, const Tensor& ref,
                   const std::vector<bool>* skip = nullptr) {
  double row_worst = 0.0;
  for (std::uint32_t r = 0; r < ref.rows; ++r) {
    if (skip != nullptr && r < skip->size() && (*skip)[r]) {
      continue;
    }
    double sq_c = 0.0, sq_d = 0.0;
    for (std::uint32_t i = 0; i < ref.width; ++i) {
      const std::size_t at = static_cast<std::size_t>(r) * ref.width + i;
      const double a = ref.data[at];
      const double g = x[at];
      sq_c += a * a;
      sq_d += (g - a) * (g - a);
    }
    const double rel = std::sqrt(sq_d / std::max(sq_c, 1e-30));
    if (!std::isfinite(rel)) {
      return INFINITY;
    }
    // A NaN difference must fail the gate, not read as zero.
    row_worst = std::max(row_worst, superroc::test::OrInf(rel));
  }
  return row_worst;
}

std::size_t IdsDiffer(const std::vector<float>& x, const Tensor& ref) {
  std::size_t diff = 0;
  for (std::size_t i = 0; i < ref.data.size(); ++i) {
    diff += ref.data[i] != x[i] ? 1U : 0U;
  }
  return diff;
}

// The twin's exact GELU (the export used the exact tanh form): gelu(g) * u.
float GeluExactCpu(float g, float u) {
  constexpr float kC = 0.79788456080286535587989211986876F;
  constexpr float kA = 0.044715F;
  const float t = std::tanh(kC * g * (1.0F + kA * g * g));
  return 0.5F * g * (1.0F + t) * u;
}

// The single-token Q8_1 rule (the signed value of largest magnitude, first
// on ties, sets d = max / 127 in f32; q = round(v / d)), values as d * q.
void Q8CodesCpu(const float* v, int n, std::int8_t* q, float* d) {
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0.0F;
    float mx = 0.0F;
    for (int j = 0; j < 32; ++j) {
      const float a = std::fabs(v[b * 32 + j]);
      if (a > amax) {
        amax = a;
        mx = v[b * 32 + j];
      }
    }
    const float dd = mx / 127.0F;
    const float id = dd != 0.0F ? 1.0F / dd : 0.0F;
    d[b] = dd;
    for (int j = 0; j < 32; ++j) {
      q[b * 32 + j] = static_cast<std::int8_t>(std::round(v[b * 32 + j] * id));
    }
  }
}

/// One weight row of stacked expert matrix `t` (expert `e`, row `row`).
void DequantExpertRow(const superroc::models::gemma4::TensorRef& t,
                      std::uint64_t expert, std::uint64_t row, float* out) {
  using superroc::core::GgmlType;
  namespace quant = superroc::quant;
  const std::size_t k = static_cast<std::size_t>(t.cols);
  const std::uint8_t* src = t.Expert(expert) + row * t.RowBytes();
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        out[i] = quant::Fp16ToFloat(h);
      }
      break;
    case GgmlType::kQ8_0:
      quant::DequantizeQ8_0(src, out, k);
      break;
    case GgmlType::kQ8_0_ROCMFPX:
      quant::DequantizeQ8_0_ROCMFPX(src, out, k);
      break;
    case GgmlType::kQ6_K:
      quant::DequantizeQ6_K(src, out, k);
      break;
    case GgmlType::kQ4_0_ROCMFP4:
      quant::DequantizeROCMFP4_Dual(src, out, k);
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      quant::DequantizeROCMFP4_Fast(src, out, k);
      break;
    default:
      std::fill_n(out, k, 0.0F);
      break;
  }
}

// The explained-outlier test of the experts stage (CONTRACT 9.1.5): the
// twin's GELU-output h of row `row` recomputed on the CPU from the twin's
// gate/up weights against the GPU's h (RunExperts re-run, the expert slot
// peeked), compared as Q8_1 codes. `differ` = codes that differ, `max_step`
// = the largest code difference; `trusted` is false when the GPU's h is not
// close to the twin's (a wrong expert, wrong weights): such a row is not
// explained.
struct RowCodes {
  bool ok{false};
  bool trusted{false};
  std::size_t differ{0};
  int max_step{0};
};

RowCodes ExpertsRowCodes(std::uint32_t b, g4::Engine* engine,
                         const superroc::models::gemma4::Weights* weights,
                         const Tensor& xin, const Tensor& xids,
                         const Tensor& xw, std::uint32_t row, std::size_t used,
                         std::string* error) {
  RowCodes rc;
  const auto& c = engine->config();
  const std::size_t H = c.hidden_size;
  const std::size_t EF = c.expert_feed_forward_length;
  const std::size_t E = c.expert_count;
  const int K = static_cast<int>(used);
  const int nn = K * static_cast<int>(EF);
  if (weights == nullptr || b >= weights->layers.size() || nn <= 0 ||
      (nn % 32) != 0) {
    return rc;
  }
  const auto& gu = weights->layers[b].ffn_gate_up_exps;
  if (gu.cols != H || gu.rows != 2 * EF) {
    return rc;
  }
  const float* xr = xin.data.data() + static_cast<std::size_t>(row) * H;
  const float* wr = xw.data.data() + static_cast<std::size_t>(row) * used;
  std::vector<std::int32_t> eids(K, 0);
  for (int s = 0; s < K; ++s) {
    eids[s] = static_cast<std::int32_t>(
        xids.data[static_cast<std::size_t>(row) * used + s]);
    if (eids[s] < 0 || static_cast<std::size_t>(eids[s]) >= E) {
      return rc;
    }
  }
  std::vector<float> xq(xr, xr + H);
  {
    std::vector<std::int8_t> q(H, 0);
    std::vector<float> d(H / 32, 0.0F);
    Q8CodesCpu(xr, static_cast<int>(H - H % 32), q.data(), d.data());
    for (std::size_t i = 0; i + 32 <= H; i += 32) {
      for (std::size_t j = 0; j < 32; ++j) {
        xq[i + j] = static_cast<float>(q[i + j]) * d[(i + j) / 32];
      }
    }
  }
  std::vector<float> twin_h(static_cast<std::size_t>(nn));
  std::vector<float> grow(H), urow(H);
  for (int s = 0; s < K; ++s) {
    const auto e = static_cast<std::uint64_t>(eids[s]);
    for (std::size_t j = 0; j < EF; ++j) {
      DequantExpertRow(gu, e, j, grow.data());
      DequantExpertRow(gu, e, EF + j, urow.data());
      double g = 0.0, u = 0.0;
      for (std::size_t i = 0; i < H; ++i) {
        g += static_cast<double>(grow[i] * xq[i]);
        u += static_cast<double>(urow[i] * xq[i]);
      }
      twin_h[static_cast<std::size_t>(s) * EF + j] =
          GeluExactCpu(static_cast<float>(g), static_cast<float>(u));
    }
  }
  double hmax = 0.0;
  for (const float v : twin_h) {
    hmax = std::max(hmax, static_cast<double>(std::fabs(v)));
  }
  std::vector<float> tmp(H);
  if (!engine->RunExperts(b, xr, eids.data(), wr, tmp.data(), error)) {
    return rc;
  }
  std::vector<float> peek(static_cast<std::size_t>(nn));
  std::vector<float> gpu_h;
  double best_diff = 0.0;
  for (int s = 0; s < 8; ++s) {
    if (superroc_fp4_moe_hs_peek_set(s, peek.data(), nn) != 0) {
      continue;
    }
    double d = 0.0;
    for (int i = 0; i < nn; ++i) {
      // A NaN difference must fail the gate, not read as zero.
      d = std::max(d, superroc::test::OrInf(
                          static_cast<double>(std::fabs(peek[i] - twin_h[i]))));
    }
    if (gpu_h.empty() || d < best_diff) {
      best_diff = d;
      gpu_h = peek;
    }
  }
  rc.ok = true;
  if (gpu_h.empty()) {
    return rc;
  }
  rc.trusted = best_diff <= 1e-3 * std::max(hmax, 1e-30);
  std::vector<std::int8_t> qt(static_cast<std::size_t>(nn));
  std::vector<std::int8_t> qg(static_cast<std::size_t>(nn));
  std::vector<float> dt(static_cast<std::size_t>(nn / 32));
  std::vector<float> dg(static_cast<std::size_t>(nn / 32));
  Q8CodesCpu(twin_h.data(), nn, qt.data(), dt.data());
  Q8CodesCpu(gpu_h.data(), nn, qg.data(), dg.data());
  for (int i = 0; i < nn; ++i) {
    const int step = std::abs(static_cast<int>(qg[i]) - qt[i]);
    rc.differ += step != 0 ? 1U : 0U;
    rc.max_step = std::max(rc.max_step, step);
  }
  return rc;
}

// The cause probe (SX b): the twin's GELU-output h of the worst experts-stage
// row recomputed on the CPU from the twin's gate/up weights (the export has
// no ffn_moe_gelu trace) against the GPU's h re-run through RunExperts and
// peeked from the expert slot, Q8_1 code by code, plus the worst row error of
// a single one-code flip through the down projection. Diagnostic only: never
// touches the gate verdict.
void ExpertsCauseProbe(std::uint32_t b, g4::Engine* engine,
                       const superroc::models::gemma4::Weights* weights,
                       const Tensor& xin, const Tensor& xids, const Tensor& xw,
                       const Tensor& want, std::uint32_t wrow, std::size_t used,
                       std::string* error) {
  const auto& c = engine->config();
  const std::size_t H = c.hidden_size;
  const std::size_t EF = c.expert_feed_forward_length;
  const std::size_t E = c.expert_count;
  const int K = static_cast<int>(used);
  const int nn = K * static_cast<int>(EF);
  if (weights == nullptr || b >= weights->layers.size() || nn <= 0 ||
      (nn % 32) != 0) {
    std::printf("STAGE %u experts cause: skipped (no weights)\n", b);
    return;
  }
  const auto& gu = weights->layers[b].ffn_gate_up_exps;
  const auto& dm = weights->layers[b].ffn_down_exps;
  if (gu.cols != H || gu.rows != 2 * EF || dm.cols != EF || dm.rows != H) {
    std::printf("STAGE %u experts cause: skipped (shape)\n", b);
    return;
  }
  const float* xr = xin.data.data() + static_cast<std::size_t>(wrow) * H;
  const float* wr = xw.data.data() + static_cast<std::size_t>(wrow) * used;
  std::vector<std::int32_t> eids(K, 0);
  for (int s = 0; s < K; ++s) {
    const float f = xids.data[static_cast<std::size_t>(wrow) * used + s];
    eids[s] = static_cast<std::int32_t>(f);
    if (eids[s] < 0 || static_cast<std::size_t>(eids[s]) >= E) {
      std::printf("STAGE %u experts cause: skipped (id)\n", b);
      return;
    }
  }
  // The twin's expert input is Q8_1 (activations experts q81 in the twin).
  std::vector<float> xq(xr, xr + H);
  {
    std::vector<std::int8_t> q(H, 0);
    std::vector<float> d(H / 32, 0.0F);
    Q8CodesCpu(xr, static_cast<int>(H - H % 32), q.data(), d.data());
    for (std::size_t i = 0; i + 32 <= H; i += 32) {
      for (std::size_t j = 0; j < 32; ++j) {
        xq[i + j] = static_cast<float>(q[i + j]) * d[(i + j) / 32];
      }
    }
  }
  // The twin's h: gate/up dots in the reference order (each product rounded
  // to f32, accumulated in double), exact GELU, times up.
  std::vector<float> twin_h(static_cast<std::size_t>(nn));
  std::vector<float> grow(H), urow(H);
  for (int s = 0; s < K; ++s) {
    const auto e = static_cast<std::uint64_t>(eids[s]);
    for (std::size_t j = 0; j < EF; ++j) {
      DequantExpertRow(gu, e, j, grow.data());
      DequantExpertRow(gu, e, EF + j, urow.data());
      double g = 0.0, u = 0.0;
      for (std::size_t i = 0; i < H; ++i) {
        g += static_cast<double>(grow[i] * xq[i]);
        u += static_cast<double>(urow[i] * xq[i]);
      }
      twin_h[static_cast<std::size_t>(s) * EF + j] =
          GeluExactCpu(static_cast<float>(g), static_cast<float>(u));
    }
  }
  // The GPU's h: re-run the worst row, peek the expert slot of every set,
  // keep the set closest to the twin's h.
  std::vector<float> gpu_h(static_cast<std::size_t>(nn), 0.0F);
  int best_set = -1;
  double best_diff = 0.0;
  double hmax = 0.0;
  for (const float v : twin_h) {
    hmax = std::max(hmax, static_cast<double>(std::fabs(v)));
  }
  if (hmax > 0.0) {
    std::vector<float> tmp(H);
    if (!engine->RunExperts(b, xr, eids.data(), wr, tmp.data(), error)) {
      std::printf("STAGE %u experts cause: rerun: %s\n", b, error->c_str());
      return;
    }
    std::vector<float> peek(static_cast<std::size_t>(nn));
    for (int s = 0; s < 8; ++s) {
      if (superroc_fp4_moe_hs_peek_set(s, peek.data(), nn) != 0) {
        continue;
      }
      double d = 0.0;
      for (int i = 0; i < nn; ++i) {
        // A NaN difference must fail the gate, not read as zero.
        d = std::max(d, superroc::test::OrInf(static_cast<double>(
                            std::fabs(peek[i] - twin_h[i]))));
      }
      if (best_set < 0 || d < best_diff) {
        best_set = s;
        best_diff = d;
        gpu_h = peek;
      }
    }
  }
  const bool trusted =
      best_set >= 0 && best_diff <= 1e-3 * std::max(hmax, 1e-30);
  if (best_set < 0) {
    std::printf("STAGE %u experts cause: h dump unavailable\n", b);
  } else {
    std::printf("STAGE %u experts h gpu-twin maxdiff %.3e (set %d)%s\n", b,
                best_diff, best_set, trusted ? "" : " UNTRUSTED");
  }
  std::vector<std::int8_t> qt(static_cast<std::size_t>(nn));
  std::vector<float> dt(static_cast<std::size_t>(nn / 32));
  Q8CodesCpu(twin_h.data(), nn, qt.data(), dt.data());
  std::size_t near = 0;
  for (int i = 0; i < nn; ++i) {
    if (dt[i / 32] == 0.0F) {
      continue;
    }
    const double t = static_cast<double>(twin_h[i]) / dt[i / 32];
    const double f = t - std::floor(t);
    near += std::fabs(f - 0.5) < 0.005 ? 1U : 0U;
  }
  if (trusted) {
    std::vector<std::int8_t> qg(static_cast<std::size_t>(nn));
    std::vector<float> dg(static_cast<std::size_t>(nn / 32));
    Q8CodesCpu(gpu_h.data(), nn, qg.data(), dg.data());
    std::size_t differ = 0;
    for (int i = 0; i < nn; ++i) {
      differ += qg[i] != qt[i] ? 1U : 0U;
    }
    std::printf(
        "STAGE %u experts h Q8 codes differ %zu of %d "
        "(near-boundary %zu)\n",
        b, differ, nn, near);
  } else {
    std::printf(
        "STAGE %u experts h Q8 codes differ n/a of %d "
        "(near-boundary %zu)\n",
        b, nn, near);
  }
  // One one-code flip through the down projection: the worst row rel error
  // over every h element and both flip directions.
  const float* want_row =
      want.data.data() + static_cast<std::size_t>(wrow) * want.width;
  double sq_c = 0.0;
  for (std::uint32_t i = 0; i < want.width; ++i) {
    sq_c += static_cast<double>(want_row[i]) * want_row[i];
  }
  std::vector<std::vector<float>> down(K, std::vector<float>(H * EF));
  for (int s = 0; s < K; ++s) {
    const auto e = static_cast<std::uint64_t>(eids[s]);
    for (std::size_t r = 0; r < H; ++r) {
      DequantExpertRow(dm, e, r, down[s].data() + r * EF);
    }
  }
  double flip_worst = 0.0;
  for (int s = 0; s < K; ++s) {
    const double w = static_cast<double>(wr[s]);
    for (std::size_t j = 0; j < EF; ++j) {
      const int p = s * static_cast<int>(EF) + static_cast<int>(j);
      const int q0 = qt[p];
      for (int dir = -1; dir <= 1; dir += 2) {
        int q1 = q0 + dir;
        q1 = std::min(127, std::max(-128, q1));
        const double step = static_cast<double>(q1 - q0) * dt[p / 32] * w;
        if (step == 0.0) {
          continue;
        }
        double sq_d = 0.0;
        for (std::size_t i = 0; i < H; ++i) {
          const double dy = step * down[s][i * EF + j];
          sq_d += dy * dy;
        }
        // A NaN difference must fail the gate, not read as zero.
        flip_worst = std::max(
            flip_worst,
            superroc::test::OrInf(std::sqrt(sq_d / std::max(sq_c, 1e-30))));
      }
    }
  }
  std::printf("STAGE %u experts one-flip max row rel %.3e\n", b, flip_worst);
}

int BlockGate(const std::string& model, const std::string& path,
              const std::string& floor_path,
              const std::vector<std::uint32_t>& blocks) {
  std::string error;
  std::vector<BlockExport> ex;
  std::vector<BlockExport> fl;
  std::uint32_t rows = 0;
  std::uint32_t offset = 0;
  std::uint32_t floor_rows = 0;
  std::uint32_t floor_offset = 0;
  std::unique_ptr<g4::Engine> engine;
  {
    // The prompt length sizes the engine; read the header first (a tail
    // export carries the row offset behind the hidden size).
    File f = Open(path, "rb");
    std::uint32_t hdr[4] = {};
    if (!f || std::fread(hdr, sizeof(std::uint32_t), 4, f.get()) != 4 ||
        (hdr[0] != kExportMagic && hdr[0] != kExportMagicOffset)) {
      std::printf("RESULT block gate: cannot read %s\n", path.c_str());
      return 1;
    }
    if (hdr[0] == kExportMagicOffset &&
        std::fread(&offset, sizeof(offset), 1, f.get()) != 1) {
      std::printf("RESULT block gate: cannot read %s\n", path.c_str());
      return 1;
    }
    g4::EngineOptions opt;
    opt.max_context = std::max<std::uint32_t>(offset + hdr[2], 1024);
    opt.inject = g_inject;
    engine = g4::Engine::Load(model, opt, &error);
    if (!engine) {
      std::printf("RESULT block gate: load: %s\n", error.c_str());
      return 1;
    }
  }
  const auto& c = engine->config();
  const auto kv_dims = [&](std::uint32_t b) {
    return static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
  };
  if (!ReadExport(path, c, &ex, &rows, &offset) || ex.size() != c.block_count) {
    std::printf("RESULT block gate: cannot read %s\n", path.c_str());
    return 1;
  }
  const bool with_floor = !floor_path.empty();
  if (with_floor &&
      (!ReadExport(floor_path, c, &fl, &floor_rows, &floor_offset) ||
       floor_rows != rows || floor_offset != offset ||
       fl.size() != ex.size())) {
    std::printf("RESULT block gate: cannot read the floor %s\n",
                floor_path.c_str());
    return 1;
  }
  // The history behind the gate rows: full blocks hold rows [0, P) at plane
  // rows [0, P); sliding blocks hold the ring rows covering [H0, P) placed
  // at ring slots (t % kSlidingRingRows), zeros elsewhere. A zero offset
  // keeps the legacy direct load. Refuses to run when the needed slots wrap
  // the ring instead of failing silently on a shifted history.
  std::vector<float> pad_k, pad_v;
  const auto load_history = [&](std::uint32_t b) -> bool {
    if (c.IsFull(b)) {
      return engine->LoadKvHistory(b, offset + rows, ex[b].k.data(),
                                   ex[b].v.data(), &error);
    }
    if (offset == 0) {
      return engine->LoadKvHistory(b, rows, ex[b].k.data(), ex[b].v.data(),
                                   &error);
    }
    const std::size_t kw = kv_dims(b);
    const std::uint32_t h0 = ex[b].hist_start;
    const std::uint32_t total = offset + rows;
    if (kw == 0 ||
        ex[b].k.size() != (static_cast<std::size_t>(total) - h0) * kw ||
        ex[b].v.size() != ex[b].k.size()) {
      error = "history shape";
      return false;
    }
    if ((h0 % kSlidingRingRows) + (total - h0) > kSlidingRingRows ||
        (offset % kSlidingRingRows) + rows > kSlidingRingRows) {
      error = "history wraps the ring";
      return false;
    }
    const std::uint32_t upto = (h0 % kSlidingRingRows) + (total - h0);
    pad_k.assign(static_cast<std::size_t>(upto) * kw, 0.0F);
    pad_v.assign(static_cast<std::size_t>(upto) * kw, 0.0F);
    std::copy(
        ex[b].k.begin(), ex[b].k.end(),
        pad_k.begin() + static_cast<std::size_t>(h0 % kSlidingRingRows) * kw);
    std::copy(
        ex[b].v.begin(), ex[b].v.end(),
        pad_v.begin() + static_cast<std::size_t>(h0 % kSlidingRingRows) * kw);
    return engine->LoadKvHistory(b, upto, pad_k.data(), pad_v.data(), &error);
  };
  // The cause probe's twin h needs the gate/up/down weights: bind the model
  // file (payloads stay mapped; diagnostic only, never the verdict).
  std::unique_ptr<superroc::core::GgufReader> probe_reader;
  std::optional<superroc::models::gemma4::Weights> probe_weights;
  {
    std::string werror;
    probe_reader = superroc::core::GgufReader::OpenFile(model, &werror);
    if (probe_reader) {
      auto cfg =
          superroc::models::gemma4::Config::FromGguf(*probe_reader, &werror);
      if (cfg) {
        auto bound = superroc::models::gemma4::Weights::Bind(*probe_reader,
                                                             *cfg, &werror);
        if (bound) {
          probe_weights = std::move(*bound);
        }
      }
    }
    if (!probe_weights) {
      std::printf("STAGE experts cause: weights unavailable (%s)\n",
                  werror.c_str());
    }
  }
  const std::uint32_t nb = static_cast<std::uint32_t>(ex.size());
  int failed = 0;
  for (const std::uint32_t b : blocks) {
    if (b >= nb) {
      std::printf("BLOCK %u: not in the export: FAIL\n", b);
      ++failed;
      continue;
    }
    // The CPU's K/V history of this block; each GPU row then overwrites
    // only its own position, so row r attends over CPU rows 0 .. r-1
    // (absolute positions offset + r on a tail export).
    if (!load_history(b)) {
      std::printf("BLOCK %u: history: %s: FAIL\n", b, error.c_str());
      ++failed;
      continue;
    }
    // GPU traced tensors of this block, row by row.
    std::map<std::string, std::vector<float>> gpu;
    engine->SetTrace([&](std::int32_t blk, const char* name, const float* d,
                         std::size_t width, std::size_t) {
      if (blk == static_cast<std::int32_t>(b)) {
        auto& v = gpu[name];
        v.insert(v.end(), d, d + width);
      }
    });
    std::vector<float> out(ex[b].hidden);
    bool bad = false;
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (!engine->RunBlock(
              b, offset + r,
              ex[b].input.data() + static_cast<std::size_t>(r) * ex[b].hidden,
              out.data(), &error)) {
        std::printf("BLOCK %u: row %u: %s\n", b, r, error.c_str());
        bad = true;
        break;
      }
    }
    engine->SetTrace(nullptr);
    // Names the GPU does not trace by design: full blocks keep no K plane.
    const bool full = c.IsFull(b);
    // Ratio = GPU error / bar; the bar is 1e-4, or with a floor
    // max(1e-4, 0.5 x the floor's error against the twin) per tensor.
    double worst = 0.0;
    std::string worst_name;
    std::size_t compared = 0;
    // Rows whose routed expert ids differ between the GPU and the twin (a
    // near-tie the ids rule allows) are judged by that rule alone: the
    // tensors computed from the routed experts are not compared on them.
    std::vector<bool> flipped(rows, false);
    std::size_t flipped_rows = 0;
    {
      const auto ci = ex[b].tensors.find("ffn_moe_ids");
      const auto gi = gpu.find("ffn_moe_ids");
      if (ci != ex[b].tensors.end() && gi != gpu.end() &&
          gi->second.size() == ci->second.data.size() && ci->second.rows > 0) {
        const std::uint32_t w = ci->second.width;
        for (std::uint32_t r = 0; r < ci->second.rows && r < rows; ++r) {
          for (std::uint32_t i = 0; i < w; ++i) {
            const std::size_t at = static_cast<std::size_t>(r) * w + i;
            if (ci->second.data[at] != gi->second[at]) {
              flipped[r] = true;
            }
          }
          flipped_rows += flipped[r] ? 1U : 0U;
        }
      }
    }
    const auto after_routing = [](const std::string& n) {
      return n == "ffn_moe_out" || n == "ffn_moe" || n == "ffn_moe_combined" ||
             n == "ffn_post_norm" || n == "l_out";
    };
    for (const auto& [name, cpu] : ex[b].tensors) {
      const auto it = gpu.find(name);
      if (it == gpu.end()) {
        if (full && name == "Kcur_pos") {
          continue;
        }
        std::printf("BLOCK %u %-24s missing on the GPU side\n", b,
                    name.c_str());
        bad = true;
        continue;
      }
      if (it->second.size() != cpu.data.size()) {
        std::printf("BLOCK %u %-24s size %zu vs %zu\n", b, name.c_str(),
                    it->second.size(), cpu.data.size());
        bad = true;
        continue;
      }
      const Tensor* fref = nullptr;
      if (with_floor) {
        const auto ft = fl[b].tensors.find(name);
        if (ft == fl[b].tensors.end() ||
            ft->second.data.size() != cpu.data.size()) {
          std::printf("BLOCK %u %-24s missing in the floor\n", b, name.c_str());
          bad = true;
          continue;
        }
        fref = &ft->second;
      }
      ++compared;
      if (name == "ffn_moe_ids") {
        const std::size_t diff = IdsDiffer(it->second, cpu);
        const std::size_t floor_diff =
            fref != nullptr ? IdsDiffer(fref->data, cpu) : 0;
        const std::size_t allowed = floor_diff / 2;
        std::printf(
            "BLOCK %u %-24s %zu of %zu ids differ (floor %zu, "
            "allowed %zu)\n",
            b, name.c_str(), diff, cpu.data.size(), floor_diff, allowed);
        bad = bad || diff > allowed;
        continue;
      }
      const std::vector<bool>* skip = after_routing(name) ? &flipped : nullptr;
      const double err = WorstRowRel(it->second, cpu, skip);
      const double floor_err =
          fref != nullptr ? WorstRowRel(fref->data, cpu, skip) : 0.0;
      const double bar = std::max(kBlockTolerance, 0.5 * floor_err);
      const double ratio = err / bar;
      std::printf(
          "BLOCK %u %-24s worst row rel %.3e floor %.3e bar %.3e "
          "ratio %.3g\n",
          b, name.c_str(), err, floor_err, bar, ratio);
      if (!(ratio <= worst)) {
        worst = ratio;
        worst_name = name;
      }
    }
    if (flipped_rows > 0) {
      std::printf(
          "BLOCK %u rows with a routed-id near-tie (excluded from the "
          "routed-expert tensors): %zu\n",
          b, flipped_rows);
    }
    if (compared == 0) {
      bad = true;
    }
    // Stage isolation: attention and routing fed the twin's own inputs
    // (roped Q over the twin's history; the twin's router logits), so the
    // plain 1e-4 bar holds there (CONTRACT 9.1).
    const auto stage = [&](const char* what, const char* in_name,
                           const char* out_name, auto run) {
      const auto in_it = ex[b].tensors.find(in_name);
      const auto out_it = ex[b].tensors.find(out_name);
      if (in_it == ex[b].tensors.end() || out_it == ex[b].tensors.end()) {
        std::printf("STAGE %u %-10s twin tensors missing\n", b, what);
        bad = true;
        return;
      }
      const Tensor& in = in_it->second;
      const Tensor& want = out_it->second;
      std::vector<float> got(want.data.size());
      for (std::uint32_t r = 0; r < want.rows; ++r) {
        if (!run(r, in.data.data() + static_cast<std::size_t>(r) * in.width,
                 got.data() + static_cast<std::size_t>(r) * want.width)) {
          std::printf("STAGE %u %-10s row %u: %s\n", b, what, r, error.c_str());
          bad = true;
          return;
        }
      }
      const double err = WorstRowRel(got, want);
      const double ratio = err / kBlockTolerance;
      std::printf("STAGE %u %-10s worst row rel %.3e bar %.0e ratio %.3g\n", b,
                  what, err, kBlockTolerance, ratio);
      if (!(ratio <= worst)) {
        worst = ratio;
        worst_name = std::string("stage ") + what;
      }
    };
    if (!load_history(b)) {
      std::printf("STAGE %u history: %s\n", b, error.c_str());
      bad = true;
    } else {
      stage("attention", "Qcur_pos", "kqv_out",
            [&](std::uint32_t r, const float* q, float* out) {
              return engine->RunAttention(b, offset + r, q, out, &error);
            });
    }
    const std::size_t used = c.expert_used_count;
    std::size_t id_diff = 0;
    const auto ids_it = ex[b].tensors.find("ffn_moe_ids");
    stage("route", "ffn_moe_logits", "ffn_moe_weights_norm",
          [&](std::uint32_t r, const float* logits, float* w) {
            std::vector<std::int32_t> ids(used);
            if (!engine->RunRoute(b, logits, ids.data(), w, &error)) {
              return false;
            }
            if (ids_it != ex[b].tensors.end()) {
              for (std::size_t s = 0; s < used; ++s) {
                id_diff += ids_it->second.data[r * used + s] !=
                                   static_cast<float>(ids[s])
                               ? 1U
                               : 0U;
              }
            }
            return true;
          });
    std::printf("STAGE %u route ids  %zu differ\n", b, id_diff);
    bad = bad || id_diff != 0;
    {
      // Routed experts alone on the twin's own inputs (its ffn_norm_2 row
      // with its ids and weights), judged on EVERY row including the
      // near-tie rows the full-tensor comparison skips, at the plain bar.
      const auto in_it = ex[b].tensors.find("ffn_norm_2");
      const auto eids_it = ex[b].tensors.find("ffn_moe_ids");
      const auto weights_it = ex[b].tensors.find("ffn_moe_weights_norm");
      const auto out_it = ex[b].tensors.find("ffn_moe_out");
      if (in_it == ex[b].tensors.end() || eids_it == ex[b].tensors.end() ||
          weights_it == ex[b].tensors.end() || out_it == ex[b].tensors.end()) {
        std::printf("STAGE %u experts    twin tensors missing\n", b);
        bad = true;
      } else {
        const Tensor& xin = in_it->second;
        const Tensor& xids = eids_it->second;
        const Tensor& xw = weights_it->second;
        const Tensor& want = out_it->second;
        std::vector<float> got(want.data.size());
        std::vector<std::int32_t> eids(used);
        bool row_bad = false;
        for (std::uint32_t r = 0; r < want.rows; ++r) {
          const std::size_t xb = static_cast<std::size_t>(r) * xin.width;
          const std::size_t wb = static_cast<std::size_t>(r) * xw.width;
          const std::size_t gb = static_cast<std::size_t>(r) * want.width;
          const std::size_t ib = static_cast<std::size_t>(r) * used;
          const float* xr = xin.data.data() + xb;
          const float* wr = xw.data.data() + wb;
          float* gr = got.data() + gb;
          for (std::size_t s = 0; s < used; ++s) {
            eids[s] = static_cast<std::int32_t>(xids.data[ib + s]);
          }
          if (!engine->RunExperts(b, xr, eids.data(), wr, gr, &error)) {
            std::printf("STAGE %u experts    row %u: %s\n", b, r,
                        error.c_str());
            bad = true;
            row_bad = true;
            break;
          }
        }
        if (!row_bad) {
          std::vector<double> rels(want.rows, 0.0);
          std::uint32_t wrow = 0;
          double wrel = 0.0;
          for (std::uint32_t r = 0; r < want.rows; ++r) {
            const auto rw = static_cast<std::size_t>(r) * want.width;
            double sq_c = 0.0, sq_d = 0.0;
            for (std::uint32_t i = 0; i < want.width; ++i) {
              const std::size_t at = rw + i;
              const double a = want.data[at];
              const double g = got[at];
              sq_c += a * a;
              sq_d += (g - a) * (g - a);
            }
            const double rel = std::sqrt(sq_d / std::max(sq_c, 1e-30));
            rels[r] = rel;
            if (!std::isfinite(rel)) {
              if (wrel != INFINITY) {
                wrow = r;
                wrel = INFINITY;
              }
              continue;
            }
            if (!(rel <= wrel)) {
              wrel = rel;
              wrow = r;
            }
          }
          const double err = wrel;
          std::vector<double> sorted = rels;
          std::sort(sorted.begin(), sorted.end());
          const std::size_t n = sorted.size();
          const double median =
              n == 0 ? 0.0
                     : (n % 2 == 1 ? sorted[n / 2]
                                   : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]));
          const auto at_q = [&](double q) {
            if (n == 0) {
              return 0.0;
            }
            std::size_t i = static_cast<std::size_t>(std::ceil(q * n)) - 1;
            return sorted[std::min(i, n - 1)];
          };
          std::size_t over = 0;
          for (const double v : sorted) {
            over += v > kBlockTolerance ? 1U : 0U;
          }
          std::printf(
              "STAGE %u experts rows %zu median %.3e p90 %.3e "
              "p99 %.3e max %.3e over1e-4 %zu\n",
              b, n, median, at_q(0.90), at_q(0.99), sorted.back(), over);
          // The twin rounds the GELU output to 8 bits before the down
          // projection; a value on a rounding boundary can land one step
          // apart on the GPU, which moves that row by up to ~4e-3 (measured
          // per flip). So the stage is judged on three bars (CONTRACT
          // 9.1.5): median row <= 1e-6, rows above 1e-4 <= 5 %, worst row
          // <= 1e-2; the ratio is the largest of the three quotients.
          const double ratio = std::max(
              {median / kExpertsMedianBar, err / kExpertsWorstBar,
               static_cast<double>(over) /
                   std::max(1.0, kExpertsOverShare * static_cast<double>(n))});
          std::printf("STAGE %u experts worst row rel %.3e ratio %.3g\n", b,
                      err, ratio);
          std::printf("STAGE %u experts worst row %u\n", b, wrow);
          if (!(ratio <= worst)) {
            worst = ratio;
            worst_name = "stage experts";
          }
          // Explained outliers (CONTRACT 9.1.5): rows above 1e-5 are
          // classified by their GELU-output codes; a row above 1e-4 must
          // carry 1 .. kExpertsMaxCodes codes each one step apart, and a row
          // with no differing code must stay within kExpertsZeroCodeBar.
          std::size_t checked = 0, unexplained = 0, max_codes = 0;
          double zero_max = 0.0;
          std::uint32_t first_bad = 0;
          for (std::uint32_t r = 0; r < want.rows; ++r) {
            if (!(rels[r] > kExpertsClassifyFloor)) {
              continue;
            }
            ++checked;
            const RowCodes rc = ExpertsRowCodes(
                b, engine.get(), probe_weights ? &*probe_weights : nullptr, xin,
                xids, xw, r, used, &error);
            bool explained = rc.ok && rc.trusted;
            if (explained && rc.differ == 0) {
              zero_max = std::max(zero_max, rels[r]);
              explained = rels[r] <= kExpertsZeroCodeBar;
            } else if (explained) {
              max_codes = std::max(max_codes, rc.differ);
              explained = rc.max_step == 1 && rc.differ <= kExpertsMaxCodes;
            }
            if (!explained) {
              if (unexplained == 0) {
                first_bad = r;
              }
              ++unexplained;
            }
          }
          std::printf(
              "STAGE %u experts outliers checked %zu (rows above %.0e) "
              "unexplained %zu max codes per row %zu (allowed %zu) "
              "zero-code rows max %.3e (bar %.0e)\n",
              b, checked, kExpertsClassifyFloor, unexplained, max_codes,
              kExpertsMaxCodes, zero_max, kExpertsZeroCodeBar);
          if (unexplained > 0) {
            std::printf("STAGE %u experts first unexplained row %u rel %.3e\n",
                        b, first_bad, rels[first_bad]);
            // A NaN difference must fail the gate, not read as zero.
            worst = std::max(worst, superroc::test::OrInf(1e9));
            worst_name = "stage experts (unexplained outlier)";
          }
          ExpertsCauseProbe(b, engine.get(),
                            probe_weights ? &*probe_weights : nullptr, xin,
                            xids, xw, want, wrow, used, &error);
        }
      }
    }
    const bool ok = !bad && worst <= 1.0;
    failed += ok ? 0 : 1;
    std::printf("BLOCK %u: worst %s ratio %.3g %s\n", b, worst_name.c_str(),
                worst, ok ? "PASS" : "FAIL");
  }
  std::printf("RESULT block gate: %zu blocks, %d failed (bar %s)\n",
              blocks.size(), failed,
              with_floor ? "max(1e-4, 0.5 x floor)" : "1e-4");
  return failed == 0 ? 0 : 1;
}

double LogSumExp(const float* x, std::size_t n) {
  double mx = x[0];
  for (std::size_t i = 1; i < n; ++i) {
    mx = std::max(mx, static_cast<double>(x[i]));
  }
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    s += std::exp(static_cast<double>(x[i]) - mx);
  }
  return mx + std::log(s);
}

std::size_t Argmax(const float* x, std::size_t n) {
  std::size_t b = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > x[b]) {
      b = i;
    }
  }
  return b;
}

int Teacher(const std::string& model, const std::vector<std::string>& paths,
            std::uint32_t max_context, double max_kl, double min_top1) {
  std::string error;
  std::unique_ptr<g4::Engine> engine;
  double kl_all = 0.0;
  std::size_t top1_all = 0, rows_all = 0;
  for (const auto& path : paths) {
    File f = Open(path, "rb");
    std::int32_t hdr[4] = {};
    if (!f || std::fread(hdr, 4, 4, f.get()) != 4 || hdr[0] != 0x47344c47) {
      std::printf("RESULT teacher: cannot read %s\n", path.c_str());
      return 1;
    }
    const std::size_t V = static_cast<std::size_t>(hdr[1]);
    const std::size_t n = static_cast<std::size_t>(hdr[2]) + hdr[3];
    std::vector<std::int32_t> ids(n);
    std::vector<float> rows(n * V);
    if (std::fread(ids.data(), 4, n, f.get()) != n ||
        std::fread(rows.data(), 4, rows.size(), f.get()) != rows.size()) {
      std::printf("RESULT teacher: short record %s\n", path.c_str());
      return 1;
    }
    if (!engine) {
      g4::EngineOptions opt;
      opt.max_context = std::max<std::uint32_t>(max_context, 1024);
      opt.inject = g_inject;
      engine = g4::Engine::Load(model, opt, &error);
      if (!engine) {
        std::printf("RESULT teacher: load: %s\n", error.c_str());
        return 1;
      }
    }
    if (n > max_context) {
      std::printf("RESULT teacher: %s has %zu rows, over --max-context\n",
                  path.c_str(), n);
      return 1;
    }
    engine->Reset();
    std::vector<float> logits(V);
    double kl_sum = 0.0, kl_max = 0.0;
    std::size_t top1 = 0;
    for (std::size_t r = 0; r < n; ++r) {
      if (!engine->DecodeStep(ids[r], logits.data(), &error)) {
        std::printf("RESULT teacher: step %zu: %s\n", r, error.c_str());
        return 1;
      }
      const float* ref = rows.data() + r * V;
      const double lp = LogSumExp(ref, V), lq = LogSumExp(logits.data(), V);
      double kl = 0.0;
      for (std::size_t i = 0; i < V; ++i) {
        const double a = ref[i] - lp;
        kl += std::exp(a) * (a - (logits[i] - lq));
      }
      // A NaN difference must fail the gate, not read as zero.
      kl = std::max(kl, superroc::test::OrInf(0.0));
      kl_sum += kl;
      // A NaN difference must fail the gate, not read as zero.
      kl_max = std::max(kl_max, superroc::test::OrInf(kl));
      top1 += Argmax(ref, V) == Argmax(logits.data(), V) ? 1U : 0U;
    }
    std::printf(
        "PROMPT %s: rows %zu, top1 %zu/%zu, mean KL %.3e, max KL "
        "%.3e\n",
        path.c_str(), n, top1, n, kl_sum / static_cast<double>(n), kl_max);
    kl_all += kl_sum;
    top1_all += top1;
    rows_all += n;
  }
  const double mean_kl = kl_all / static_cast<double>(rows_all);
  const double top1_rate =
      static_cast<double>(top1_all) / static_cast<double>(rows_all);
  const bool pass = mean_kl <= max_kl && top1_rate >= min_top1;
  std::printf(
      "RESULT teacher: %zu records, rows %zu, top1 %zu/%zu (%.4f), mean KL "
      "%.4e (bars, aggregate: mean KL <= %.4g, top1 >= %.4f): %s\n",
      paths.size(), rows_all, top1_all, rows_all, top1_rate, mean_kl, max_kl,
      min_top1, pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}

/// Perplexity in the CPU reference's scoring (--ppl there): per chunk of
/// `ctx` ids (first replaced by BOS 2), rows ctx/2 .. ctx-2 scored on the
/// next id. Mode "prompt": the prompt pass over rows 0 .. ctx/2 (its last
/// row scored), then decode steps; mode "steps": decode steps only. Prints
/// both, their difference, and the prompt-pass and decode rates.
// --ppl-buckets B: score every row from --score-from S (default ctx/2) in
// the prompt-pass mode only and print the mean loss per bucket of B rows
// (absolute positions), to locate where a long window's loss changes.
std::uint32_t g_ppl_buckets = 0;
// --ppl-dump-rows "r1 r2 ...": at those rows print the top 5 predicted ids
// with probabilities and the true next id's probability and rank.
std::vector<std::uint32_t> g_ppl_dump_rows;
std::uint32_t g_ppl_score_from = 0;
// --ppl-rows N: score with check passes of N rows (1..16) instead of single
// steps. Their rows are the steps' bit for bit, in a third of the time.
std::uint32_t g_ppl_rows = 1;

int Perplexity(const std::string& model, const std::string& ids_path,
               std::uint32_t ctx, std::uint32_t chunks) {
  std::vector<std::int32_t> ids;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  if (ctx < 4 || ids.size() < static_cast<std::size_t>(ctx) * chunks) {
    std::printf("RESULT ppl: %zu ids, need %u x %u\n", ids.size(), ctx, chunks);
    return 1;
  }
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(ctx, 1024);
  opt.inject = g_inject;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT ppl: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  const std::uint32_t first = g_ppl_score_from > 0 && g_ppl_score_from < ctx - 1
                                  ? g_ppl_score_from
                                  : ctx / 2;
  const std::uint32_t buckets = g_ppl_buckets;
  std::vector<double> bucket_nll;
  std::vector<std::size_t> bucket_n;
  if (buckets > 0) {
    bucket_nll.assign(ctx / buckets + 1, 0.0);
    bucket_n.assign(ctx / buckets + 1, 0);
  }
  std::vector<float> logits(V);
  std::vector<float> many;
  std::int32_t picks[16] = {};
  double nll[2] = {0.0, 0.0};
  std::size_t hits[2] = {0, 0};
  std::size_t scored = 0;
  double prompt_s = 0.0, step_s = 0.0;
  std::size_t prompt_tokens = 0, steps = 0;
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };
  const auto add = [&](int mode, const std::vector<std::int32_t>& chunk,
                       std::uint32_t row) {
    const double lse = LogSumExp(logits.data(), V);
    const double loss = lse - static_cast<double>(logits[chunk[row + 1]]);
    if (mode == 0 && std::find(g_ppl_dump_rows.begin(), g_ppl_dump_rows.end(),
                               row) != g_ppl_dump_rows.end()) {
      std::vector<std::size_t> order(V);
      for (std::size_t i = 0; i < V; ++i) {
        order[i] = i;
      }
      std::partial_sort(
          order.begin(), order.begin() + 5, order.end(),
          [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
      const float want = logits[chunk[row + 1]];
      std::size_t rank = 0;
      for (std::size_t i = 0; i < V; ++i) {
        rank += logits[i] > want ? 1U : 0U;
      }
      std::printf("PPL-DUMP row %u true %d p %.3e rank %zu top5", row,
                  chunk[row + 1], std::exp(static_cast<double>(want) - lse),
                  rank);
      for (int i = 0; i < 5; ++i) {
        std::printf(" %zu:%.3e", order[i],
                    std::exp(static_cast<double>(logits[order[i]]) - lse));
      }
      std::printf("\n");
    }
    nll[mode] += loss;
    if (buckets > 0 && mode == 0) {
      bucket_nll[row / buckets] += loss;
      ++bucket_n[row / buckets];
    }
    hits[mode] +=
        Argmax(logits.data(), V) == static_cast<std::size_t>(chunk[row + 1])
            ? 1U
            : 0U;
  };
  for (std::uint32_t c = 0; c < chunks; ++c) {
    std::vector<std::int32_t> chunk(ids.begin() + c * ctx,
                                    ids.begin() + (c + 1) * ctx);
    chunk[0] = 2;
    for (int mode = 0; mode < (buckets > 0 ? 1 : 2); ++mode) {
      engine->Reset();
      std::uint32_t row = 0;
      if (mode == 0) {
        const auto t0 = now();
        if (!engine->Prefill(chunk.data(), first + 1, logits.data(), &error)) {
          std::printf("RESULT ppl: prompt pass: %s\n", error.c_str());
          return 1;
        }
        prompt_s += secs(t0, now());
        prompt_tokens += first + 1;
        add(0, chunk, first);
        row = first + 1;
      }
      for (; row + 1 < ctx; ++row) {
        const auto t0 = now();
        if (g_ppl_rows > 1 && row >= first) {
          const std::uint32_t n = std::min(g_ppl_rows, ctx - 1 - row);
          many.resize(static_cast<std::size_t>(n) * V);
          if (!engine->Verify(chunk.data() + row, n, picks, many.data(),
                              &error)) {
            std::printf("RESULT ppl: check pass at %u: %s\n", row,
                        error.c_str());
            return 1;
          }
          step_s += mode == 0 ? secs(t0, now()) : 0.0;
          steps += mode == 0 ? n : 0;
          for (std::uint32_t i = 0; i < n; ++i) {
            std::copy_n(many.data() + static_cast<std::size_t>(i) * V, V,
                        logits.data());
            add(mode, chunk, row + i);
          }
          row += n - 1;
          continue;
        }
        if (!engine->DecodeStep(chunk[row], logits.data(), &error)) {
          std::printf("RESULT ppl: step %u: %s\n", row, error.c_str());
          return 1;
        }
        if (mode == 0) {
          step_s += secs(t0, now());
          ++steps;
        }
        if (row >= first) {
          add(mode, chunk, row);
        }
      }
    }
    scored += ctx - 1 - first;
  }
  if (buckets > 0) {
    for (std::size_t b = 0; b < bucket_n.size(); ++b) {
      if (bucket_n[b] == 0) {
        continue;
      }
      std::printf(
          "PPL-BUCKET rows %zu..%zu: scored %zu, mean loss %.4f, ppl %.4f\n",
          b * buckets, (b + 1) * buckets - 1, bucket_n[b],
          bucket_nll[b] / static_cast<double>(bucket_n[b]),
          std::exp(bucket_nll[b] / static_cast<double>(bucket_n[b])));
    }
    nll[1] = nll[0];
    hits[1] = hits[0];
  }
  const double p0 = std::exp(nll[0] / static_cast<double>(scored));
  const double p1 = std::exp(nll[1] / static_cast<double>(scored));
  std::printf(
      "RESULT ppl ctx %u chunks %u: scored %zu; prompt pass + steps ppl "
      "%.4f (argmax hits %zu); steps only ppl %.4f (argmax hits %zu); "
      "prompt vs steps %+.3f %%\n",
      ctx, chunks, scored, p0, hits[0], p1, hits[1], 100.0 * (p0 / p1 - 1.0));
  std::printf(
      "RESULT speed: prompt pass %zu tokens in %.3f s = %.1f tok/s; decode "
      "%zu steps in %.3f s = %.2f tok/s (host logits copy included)\n",
      prompt_tokens, prompt_s, prompt_tokens / prompt_s, steps, step_s,
      steps / step_s);
  return 0;
}

/// Split prefill check (diagnostic only): one Prefill over all ids against
/// Prefill(0..cut) + Prefill(cut..end) per cut, both with the engine trace
/// on. Every traced tensor is compared over the rows at and after cut; the
/// final logits are compared for bit-identical yes or no. With the prompt
/// capture on, the capture files of the one-pass and the split pass are also
/// compared per block and stage for bit-identical yes or no. Exit 1 when any
/// final-logit bit or any capture stage differs, else 0.
int SplitCheck(const std::string& model, const std::string& ids_path,
               const std::vector<std::uint32_t>& cuts, bool plant_diff) {
  std::vector<std::int32_t> ids = CheckIds(model, ids_path);
  const std::size_t n = ids.size();
  if (n < 2 || cuts.empty()) {
    std::printf("RESULT split-check: %zu ids, %zu cuts (need ids and cuts)\n",
                n, cuts.size());
    return 1;
  }
  for (const auto cut : cuts) {
    if (cut == 0 || cut >= n) {
      std::printf("RESULT split-check: %zu ids, cut %u (need 0 < cut < n)\n", n,
                  cut);
      return 1;
    }
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context =
      std::max<std::uint32_t>(static_cast<std::uint32_t>(n), 1024);
  opt.inject = g_inject;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT split-check: load: %s\n", error.c_str());
    return 1;
  }
  const char* orig_dir = ::getenv("SUPERROC_G4_PROMPT_CAPTURE");
  const std::string base_dir = (orig_dir != nullptr) ? orig_dir : "";
  const bool capture_on = !base_dir.empty();
  const char* orig_from = ::getenv("SUPERROC_G4_PROMPT_CAPTURE_FROM");
  const std::string orig_from_str = (orig_from != nullptr) ? orig_from : "";
  const bool have_orig_from = orig_from != nullptr;
  const std::size_t v = engine->config().vocab_size;
  const std::uint32_t blocks = engine->config().block_count;
  const std::size_t hidden = engine->config().hidden_size;
  const std::uint32_t heads = engine->config().num_heads;
  int rc = 0;
  for (const auto cut : cuts) {
    std::string one_dir;
    std::string split_dir;
    bool capture_this_cut = false;
    if (capture_on) {
      one_dir = base_dir + "/one_" + std::to_string(cut);
      split_dir = base_dir + "/split_" + std::to_string(cut);
      std::error_code ec;
      std::filesystem::remove_all(one_dir, ec);
      std::filesystem::remove_all(split_dir, ec);
      std::filesystem::create_directories(one_dir, ec);
      if (!ec) {
        std::filesystem::create_directories(split_dir, ec);
      }
      if (!ec) {
        capture_this_cut = true;
        ::setenv("SUPERROC_G4_PROMPT_CAPTURE_FROM", std::to_string(cut).c_str(),
                 1);
      } else {
        std::printf("SPLIT_CHECK cut %u: capture mkdir failed, per-block off\n",
                    cut);
      }
    }
    std::vector<float> logits_one(v), logits_split(v);
    std::map<std::string, std::vector<float>> trace_one, trace_split;
    std::map<std::string, std::size_t> width_one, width_split;
    auto collector = [](std::map<std::string, std::vector<float>>* out,
                        std::map<std::string, std::size_t>* widths) {
      return [out, widths](std::int32_t blk, const char* name, const float* d,
                           std::size_t w, std::size_t r) {
        const std::string key =
            std::to_string(blk) + ":" + (name != nullptr ? name : "?");
        auto& vec = (*out)[key];
        vec.insert(vec.end(), d, d + w * r);
        if (!widths->count(key)) {
          (*widths)[key] = w;
        }
      };
    };
    if (capture_this_cut) {
      ::setenv("SUPERROC_G4_PROMPT_CAPTURE", one_dir.c_str(), 1);
    }
    engine->Reset();
    engine->SetTrace(collector(&trace_one, &width_one));
    if (!engine->Prefill(ids.data(), n, logits_one.data(), &error)) {
      engine->SetTrace(nullptr);
      std::printf("RESULT split-check: one-pass prefill: %s\n", error.c_str());
      rc = 1;
      break;
    }
    engine->SetTrace(nullptr);
    engine->Reset();
    if (!engine->Prefill(ids.data(), cut, nullptr, &error)) {
      std::printf("RESULT split-check: head prefill(0..%u): %s\n", cut,
                  error.c_str());
      rc = 1;
      break;
    }
    // Snapshot at the cut: the round trip below restores into a fresh
    // session and prefills the tail from the restored state, which reads
    // ring rows the snapshot does not carry (16-aligned tiles start up to
    // 15 rows below the restored window start).
    std::vector<std::uint8_t> snap_head;
    if (!engine->SaveSnapshot(snap_head, &error)) {
      std::printf("RESULT split-check: snapshot save at cut %u: %s\n", cut,
                  error.c_str());
      rc = 1;
      break;
    }
    if (capture_this_cut) {
      ::setenv("SUPERROC_G4_PROMPT_CAPTURE", split_dir.c_str(), 1);
    }
    engine->SetTrace(collector(&trace_split, &width_split));
    if (!engine->Prefill(ids.data() + cut, n - cut, logits_split.data(),
                         &error)) {
      engine->SetTrace(nullptr);
      std::printf("RESULT split-check: tail prefill(%u..%zu): %s\n", cut, n,
                  error.c_str());
      rc = 1;
      break;
    }
    engine->SetTrace(nullptr);
    std::size_t traced_tensors = 0;
    double worst_rel = 0.0;
    std::string worst_key;
    bool first_reported = false;
    std::string first_key;
    double first_rel = 0.0;
    for (const auto& [key, one] : trace_one) {
      const auto it = trace_split.find(key);
      if (it == trace_split.end()) {
        std::printf("SPLIT_CHECK cut %u %s: missing in the split pass\n", cut,
                    key.c_str());
        continue;
      }
      const std::size_t w = width_one[key];
      if (w == 0 || w != width_split[key]) {
        std::printf("SPLIT_CHECK cut %u %s: width %zu vs %zu\n", cut,
                    key.c_str(), w, width_split[key]);
        continue;
      }
      const std::size_t rows_one = one.size() / w;
      const std::size_t rows_split = it->second.size() / w;
      if (rows_one != n || rows_split != n - cut) {
        std::printf("SPLIT_CHECK cut %u %s: rows %zu vs %zu (n %zu)\n", cut,
                    key.c_str(), rows_one, rows_split, n);
        continue;
      }
      ++traced_tensors;
      double sq_c = 0.0, sq_d = 0.0;
      for (std::size_t i = 0; i < it->second.size(); ++i) {
        const double a = one[static_cast<std::size_t>(cut) * w + i];
        const double b = it->second[i];
        sq_c += a * a;
        const double d = b - a;
        sq_d += d * d;
      }
      const double rel = std::sqrt(sq_d / std::max(sq_c, 1e-30));
      std::printf("SPLIT_CHECK cut %u %s: max rel %.3e over %zu rows\n", cut,
                  key.c_str(), rel, rows_split);
      // A NaN difference must fail the gate, not read as zero.
      if (superroc::test::OrInf(rel) > worst_rel) {
        worst_rel = superroc::test::OrInf(rel);
        worst_key = key;
      }
      if (!first_reported && rel > 0.0) {
        first_reported = true;
        first_key = key;
        first_rel = rel;
      }
    }
    for (const auto& kv : trace_split) {
      if (!trace_one.count(kv.first)) {
        std::printf("SPLIT_CHECK cut %u %s: missing in the one-pass\n", cut,
                    kv.first.c_str());
      }
    }
    if (plant_diff && v > 0) {
      // Test of this check itself: one flipped low bit in the split pass's
      // first logit, before the comparison, must be reported as a
      // difference by the comparison below.
      std::uint32_t bits = 0;
      std::memcpy(&bits, &logits_split[0], sizeof(bits));
      bits ^= 1U;
      std::memcpy(&logits_split[0], &bits, sizeof(bits));
    }
    double sq_c = 0.0, sq_d = 0.0;
    std::size_t first_idx = v;
    for (std::size_t i = 0; i < v; ++i) {
      const double a = logits_one[i];
      const double b = logits_split[i];
      sq_c += a * a;
      const double d = b - a;
      sq_d += d * d;
      if (first_idx == v &&
          std::memcmp(&logits_one[i], &logits_split[i], sizeof(float)) != 0) {
        first_idx = i;
      }
    }
    const double logits_rel = std::sqrt(sq_d / std::max(sq_c, 1e-30));
    std::printf("SPLIT_CHECK cut %u: traced tensors %zu\n", cut,
                traced_tensors);
    if (traced_tensors == 0) {
      std::printf(
          "SPLIT_CHECK cut %u: no traced tensors in either pass (the "
          "prefill path is untraced)\n",
          cut);
    } else if (!worst_key.empty()) {
      std::printf("SPLIT_CHECK cut %u: worst %s rel %.3e\n", cut,
                  worst_key.c_str(), worst_rel);
    }
    if (first_reported) {
      std::printf("SPLIT_CHECK cut %u: first differs %s rel %.3e\n", cut,
                  first_key.c_str(), first_rel);
    }
    const bool logits_identical = first_idx >= v;
    std::printf("SPLIT_CHECK cut %u: final logits rel %.3e top1 %s\n", cut,
                logits_rel,
                Argmax(logits_one.data(), v) == Argmax(logits_split.data(), v)
                    ? "same"
                    : "DIFFERS");
    if (logits_identical) {
      std::printf("SPLIT_CHECK cut %u: final logits bit-identical yes\n", cut);
    } else {
      std::printf(
          "SPLIT_CHECK cut %u: final logits bit-identical no, first index %zu "
          "%.8g vs %.8g\n",
          cut, first_idx, logits_one[first_idx], logits_split[first_idx]);
      rc = 1;
    }
    if (!capture_this_cut) {
      std::printf("SPLIT_CHECK cut %u: capture off, per-block skipped\n", cut);
    } else {
      auto read_floats = [](const std::string& path,
                            std::vector<float>* out) -> bool {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
          return false;
        }
        if (std::fseek(f, 0, SEEK_END) != 0) {
          std::fclose(f);
          return false;
        }
        const long end = std::ftell(f);
        if (end < 0) {
          std::fclose(f);
          return false;
        }
        std::rewind(f);
        out->resize(static_cast<std::size_t>(end) / sizeof(float));
        const std::size_t got =
            std::fread(out->data(), sizeof(float), out->size(), f);
        std::fclose(f);
        return got == out->size();
      };
      const char* stages[3] = {"pattn", "pattn_out", "pf"};
      std::size_t stage_total = 0;
      std::size_t stage_identical = 0;
      std::string first_stage_key;
      double first_stage_rel = 0.0;
      double first_stage_max = 0.0;
      for (std::uint32_t il = 0; il < blocks; ++il) {
        const std::size_t qw =
            static_cast<std::size_t>(heads) * engine->config().HeadDim(il);
        for (int s = 0; s < 3; ++s) {
          const char* st = stages[s];
          const std::size_t w =
              (s == 0) ? qw : static_cast<std::size_t>(hidden);
          const std::string one_path =
              one_dir + "/b" + std::to_string(il) + "-" + st + ".f32";
          const std::string split_path =
              split_dir + "/b" + std::to_string(il) + "-" + st + ".f32";
          ++stage_total;
          std::vector<float> a;
          std::vector<float> b;
          const bool ok_a = read_floats(one_path, &a);
          const bool ok_b = read_floats(split_path, &b);
          if (!ok_a || !ok_b) {
            std::printf(
                "SPLIT_CHECK cut %u block %u stage %s: bit-identical no "
                "(missing %s%s%s)\n",
                cut, il, st, ok_a ? "" : "one", (!ok_a && !ok_b) ? "+" : "",
                ok_b ? "" : "split");
            continue;
          }
          if (a.size() != b.size()) {
            std::printf(
                "SPLIT_CHECK cut %u block %u stage %s: bit-identical no "
                "(size %zu vs %zu)\n",
                cut, il, st, a.size(), b.size());
            continue;
          }
          double c2 = 0.0, d2 = 0.0, mx = 0.0;
          bool same = true;
          for (std::size_t i = 0; i < a.size(); ++i) {
            const double av = a[i];
            const double bv = b[i];
            c2 += av * av;
            const double dd = bv - av;
            if (dd != 0.0) {
              same = false;
            }
            d2 += dd * dd;
            const double ad = dd < 0 ? -dd : dd;
            if (ad > mx) {
              mx = ad;
            }
          }
          const double rel = std::sqrt(d2 / std::max(c2, 1e-30));
          const std::size_t rows = (w == 0) ? 0 : a.size() / w;
          if (same) {
            ++stage_identical;
          } else if (first_stage_key.empty()) {
            first_stage_key = "block " + std::to_string(il) + " stage " + st;
            first_stage_rel = rel;
            first_stage_max = mx;
          }
          std::printf(
              "SPLIT_CHECK cut %u block %u stage %s: bit-identical %s rel "
              "%.3e max %.3e rows %zu\n",
              cut, il, st, same ? "yes" : "no", rel, mx, rows);
        }
      }
      const bool all_same = stage_identical == stage_total && stage_total > 0;
      if (!all_same) {
        rc = 1;
      }
      std::printf(
          "SPLIT_CHECK cut %u: capture blocks %u stages 3 bit-identical %s "
          "(%zu/%zu)\n",
          cut, blocks, all_same ? "yes" : "no", stage_identical, stage_total);
      if (!all_same && !first_stage_key.empty()) {
        std::printf(
            "SPLIT_CHECK cut %u: first capture diff %s rel %.3e max "
            "%.3e\n",
            cut, first_stage_key.c_str(), first_stage_rel, first_stage_max);
      }
    }
    // The snapshot tail: restore at the cut (with the poison hook when
    // --ring-poison) and prefill the rest with the capture off, so the
    // one-pass files stay untouched. Rows below the restored window start
    // are not uploaded; the tail logits must not depend on them.
    engine->Reset();
    if (g_ring_poison) {
      engine->PoisonRingForTest();
    }
    if (capture_on) {
      ::setenv("SUPERROC_G4_PROMPT_CAPTURE", "", 1);
    }
    const bool snap_restored =
        engine->RestoreSnapshot(snap_head, &error) && engine->Position() == cut;
    std::vector<float> logits_snap(v);
    const bool snap_tail =
        snap_restored &&
        engine->Prefill(ids.data() + cut, n - cut, logits_snap.data(), &error);
    if (capture_on) {
      ::setenv("SUPERROC_G4_PROMPT_CAPTURE", base_dir.c_str(), 1);
    }
    const bool snap_same =
        snap_tail && std::memcmp(logits_snap.data(), logits_one.data(),
                                 v * sizeof(float)) == 0;
    std::printf(
        "SPLIT_SNAPSHOT cut %u poison %s: restore %s, tail "
        "logits bit-identical %s\n",
        cut, g_ring_poison ? "on" : "off", snap_restored ? "ok" : "no",
        snap_same ? "yes" : "no");
    if (!snap_restored && !error.empty()) {
      std::printf("RESULT split-check: snapshot restore at cut %u: %s\n", cut,
                  error.c_str());
      rc = 1;
    }
    if (!snap_tail && snap_restored && !error.empty()) {
      std::printf("RESULT split-check: snapshot tail at cut %u: %s\n", cut,
                  error.c_str());
      rc = 1;
    }
    if (!snap_same) {
      rc = 1;
    }
    std::printf("RESULT split-check: cut %u over %zu ids done\n", cut, n);
  }
  if (capture_on) {
    ::setenv("SUPERROC_G4_PROMPT_CAPTURE", base_dir.c_str(), 1);
    if (have_orig_from) {
      ::setenv("SUPERROC_G4_PROMPT_CAPTURE_FROM", orig_from_str.c_str(), 1);
    } else {
      ::unsetenv("SUPERROC_G4_PROMPT_CAPTURE_FROM");
    }
  } else if (have_orig_from) {
    ::setenv("SUPERROC_G4_PROMPT_CAPTURE_FROM", orig_from_str.c_str(), 1);
  }
  std::printf("RESULT split-check: %zu cuts over %zu ids done\n", cuts.size(),
              n);
  return rc;
}

/// --snapshot-cont IDS.bin --snapshot-ps P...: continuation proof for a
/// snapshot restore. Prefills ids[0..P) on one engine, saves, restores the
/// snapshot into a fresh engine, prefills ids[P..n) there, and compares the
/// continuation's final logits bytewise with the same ids run cold (one
/// pass over all n ids on a freshly loaded engine). P % 16 != 0 is required
/// so the 16-aligned key tiles can start below the restored window start.
/// Exit 0 when every P is bit-identical.
int SnapshotCont(const std::string& model, const std::string& ids_path,
                 const std::vector<std::uint32_t>& ps) {
  std::vector<std::int32_t> ids;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  const std::size_t n = ids.size();
  if (n < 2 || ps.empty()) {
    std::printf("RESULT snapshot-cont: %zu ids, %zu Ps (need ids and P)\n", n,
                ps.size());
    return 1;
  }
  for (const auto p : ps) {
    if (p == 0 || p >= n || p % 16 == 0) {
      std::printf("RESULT snapshot-cont: P %u (need 0 < P < n, P %% 16 != 0)\n",
                  p);
      return 1;
    }
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context =
      std::max<std::uint32_t>(static_cast<std::uint32_t>(n), 1024);
  std::size_t v = 0;
  int rc = 0;
  for (const auto p : ps) {
    auto engine = g4::Engine::Load(model, opt, &error);
    if (!engine) {
      std::printf("RESULT snapshot-cont: load: %s\n", error.c_str());
      return 1;
    }
    v = engine->config().vocab_size;
    engine->Reset();
    if (!engine->Prefill(ids.data(), p, nullptr, &error)) {
      std::printf("RESULT snapshot-cont: head prefill(0..%u): %s\n", p,
                  error.c_str());
      return 1;
    }
    std::vector<std::uint8_t> snap;
    if (!engine->SaveSnapshot(snap, &error)) {
      std::printf("RESULT snapshot-cont: save at P %u: %s\n", p, error.c_str());
      return 1;
    }
    // The restore must land in a fresh engine: release this one first, so
    // the two never share the device state.
    engine.reset();
    auto fresh = g4::Engine::Load(model, opt, &error);
    if (!fresh) {
      std::printf("RESULT snapshot-cont: fresh load: %s\n", error.c_str());
      return 1;
    }
    const bool restored =
        fresh->RestoreSnapshot(snap, &error) && fresh->Position() == p;
    std::vector<float> logits_res(v);
    const bool tail = restored && fresh->Prefill(ids.data() + p, n - p,
                                                 logits_res.data(), &error);
    // The cold run: the same ids, one pass, a freshly loaded engine.
    fresh.reset();
    auto cold = g4::Engine::Load(model, opt, &error);
    if (!cold) {
      std::printf("RESULT snapshot-cont: cold load: %s\n", error.c_str());
      return 1;
    }
    cold->Reset();
    std::vector<float> logits_cold(v);
    const bool full = cold->Prefill(ids.data(), n, logits_cold.data(), &error);
    const bool same = tail && full &&
                      std::memcmp(logits_res.data(), logits_cold.data(),
                                  v * sizeof(float)) == 0;
    std::printf(
        "SNAPSHOT_CONT P %u n %zu: restore %s, continuation logits "
        "bit-identical %s\n",
        p, n, restored ? "ok" : "no", same ? "yes" : "no");
    if (!restored && !error.empty()) {
      std::printf("RESULT snapshot-cont: restore at P %u: %s\n", p,
                  error.c_str());
    }
    if (!tail && restored && !error.empty()) {
      std::printf("RESULT snapshot-cont: continuation at P %u: %s\n", p,
                  error.c_str());
    }
    if (!full && !error.empty()) {
      std::printf("RESULT snapshot-cont: cold prefill: %s\n", error.c_str());
    }
    if (!restored || !tail || !full || !same) {
      rc = 1;
    }
  }
  std::printf("RESULT snapshot-cont: %zu Ps over %zu ids done\n", ps.size(), n);
  return rc;
}

/// --snapshot-behind IDS.bin --snapshot-ps P...: the state as it was at P,
/// saved behind a prompt pass that ran on to the end of the ids. Its rows are
/// those of the same state rolled back to P, byte for byte. Its logits, and
/// those of a prompt continued from it, are compared with cold runs: the same
/// top token and a small distance, since other passes may round differently.
/// Each P lies in the last prompt chunk.
int SnapshotBehind(const std::string& model, const std::string& ids_path,
                   const std::vector<std::uint32_t>& ps) {
  std::vector<std::int32_t> ids;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  const auto n = static_cast<std::uint32_t>(ids.size());
  if (n < 2) {
    std::printf("RESULT snapshot-behind: %u ids are too few\n", n);
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(n + 1, 4096);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT snapshot-behind: load: %s\n", error.c_str());
    return 1;
  }
  const std::uint32_t pass = engine->PassRows();
  const std::uint32_t begin = (n - 1) / pass * pass;
  if (ps.empty() || std::ranges::any_of(ps, [&](std::uint32_t p) {
        return p <= begin || p >= n;
      })) {
    std::printf("RESULT snapshot-behind: %u ids, need every P in (%u, %u)\n", n,
                begin, n);
    return 1;
  }
  const std::size_t vocab = engine->config().vocab_size;
  const auto run = [&](std::uint32_t from, std::uint32_t to,
                       std::vector<float>& logits) {
    logits.resize(vocab);
    return engine->Prefill(ids.data() + from, to - from, logits.data(), &error);
  };
  // The largest distance of two rows of logits, and whether both name the same
  // token first.
  const auto apart = [&](const std::vector<float>& a,
                         const std::vector<float>& b) {
    double most = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
      most = std::max(most, superroc::test::OrInf(
                                std::abs(static_cast<double>(a[i]) - b[i])));
    }
    return Argmax(a.data(), vocab) == Argmax(b.data(), vocab) ? most : 1e9;
  };
  int failed = 0;
  std::vector<float> cold_end;
  std::vector<float> cold_p;
  std::vector<float> continued;
  for (const auto p : ps) {
    std::vector<float> logits(vocab);
    std::vector<std::uint8_t> behind;
    std::vector<std::uint8_t> rolled;
    engine->Reset();
    bool ok = run(0, n, cold_end) &&
              engine->SaveSnapshotBehind(p, behind, logits, &error) &&
              engine->Position() == n && engine->Rollback(n - p) &&
              engine->SaveSnapshot(rolled, &error);
    // Once the state has moved the rows are no longer the chunk's.
    std::vector<std::uint8_t> late;
    const bool refused = ok && !engine->SaveSnapshotBehind(p, late, logits);
    ok = ok && engine->RestoreSnapshot(behind, &error) &&
         engine->Position() == p && run(p, n, continued);
    engine->Reset();
    ok = ok && run(0, p, cold_p);
    if (!ok) {
      std::printf("RESULT snapshot-behind: P %u: %s\n", p, error.c_str());
      return 1;
    }
    const double at_p = apart(logits, cold_p);
    const double at_end = apart(continued, cold_end);
    const bool good = behind == rolled && refused && at_p < 0.5 && at_end < 0.5;
    failed += good ? 0 : 1;
    std::printf(
        "SNAPSHOT_BEHIND P %u of %u: rows %s, refused later %s, logits at P "
        "%.4g from a cold run, at the end %.4g: %s\n",
        p, n, behind == rolled ? "equal" : "DIFFER", refused ? "yes" : "NO",
        at_p, at_end, good ? "ok" : "FAIL");
  }
  // The rings hold 3,072 rows: a full chunk and the window of 1,024 before it.
  // That window begins on a multiple of 16, so a chunk that does not can have
  // overwritten the first rows of a P near its begin.
  const auto holds = [&](std::uint32_t begin_row, std::uint32_t end_row,
                         std::uint32_t p) {
    return engine->PromptChunkHolds(begin_row, end_row, p);
  };
  const bool limits = engine->config().sliding_window != 1024 ||
                      (holds(2048, 4096, 2049) && holds(2048, 4096, 4096) &&
                       !holds(2048, 4096, 2048) && !holds(2048, 4096, 4097) &&
                       !holds(2050, 4098, 2062) && holds(2050, 4098, 2063));
  std::printf("RESULT snapshot-behind: %zu Ps, %d failed, limits %s\n",
              ps.size(), failed, limits ? "ok" : "FAIL");
  return failed == 0 && limits ? 0 : 1;
}

/// --snapshot-copy: the device StateCopy against the vector snapshot.
int SnapshotCopyCheck(const std::string& model) {
  const std::vector<std::uint32_t> ps = {1, 15, 16, 1023, 1024, 1025, 3089};
  const std::uint32_t n = 3090;
  std::vector<std::int32_t> ids(n);
  ids[0] = 2;
  for (std::uint32_t i = 1; i < n; ++i) {
    ids[i] = static_cast<std::int32_t>(10 + (i % 200));
  }
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = 4096;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT snapshot-copy: load: %s\n", error.c_str());
    return 1;
  }
  const auto& cfg = engine->config();
  const std::size_t vocab = cfg.vocab_size;
  const std::size_t head_bytes =
      sizeof(std::uint32_t) * 6 +
      (1 + 2 * sizeof(std::uint32_t)) * cfg.block_count;
  int failed = 0;
  engine->Reset();
  std::uint32_t at = 0;
  g4::StateCopy live_last;
  std::vector<std::uint8_t> vec_last;
  for (const auto p : ps) {
    if (!engine->Prefill(ids.data() + at, p - at, nullptr, &error) ||
        engine->Position() != p) {
      std::printf("RESULT snapshot-copy: prefill to %u: %s\n", p,
                  error.c_str());
      return 1;
    }
    at = p;
    std::vector<std::uint8_t> vec;
    g4::StateCopy live;
    if (!engine->SaveSnapshot(vec, &error) ||
        !engine->SaveSnapshot(live, &error)) {
      std::printf("RESULT snapshot-copy: save at P %u: %s\n", p, error.c_str());
      return 1;
    }
    std::vector<std::uint8_t> copied(live.size());
    const bool bytes_ok = live.CopyTo(copied, &error) && copied == vec &&
                          live.size() == vec.size();
    std::vector<float> logits_vec(vocab), logits_from(vocab),
        logits_live(vocab);
    const bool vec_ok = engine->RestoreSnapshot(vec, &error) &&
                        engine->Position() == p &&
                        engine->DecodeStep(ids[p], logits_vec.data(), &error);
    g4::StateCopy from_bytes;
    const bool from_ok =
        g4::StateCopy::FromBytes(vec, head_bytes, &from_bytes, &error) &&
        engine->RestoreSnapshot(from_bytes, &error) &&
        engine->Position() == p &&
        engine->DecodeStep(ids[p], logits_from.data(), &error);
    const bool live_ok = engine->RestoreSnapshot(live, &error) &&
                         engine->Position() == p &&
                         engine->DecodeStep(ids[p], logits_live.data(), &error);
    const bool logits_ok = vec_ok && from_ok && live_ok &&
                           std::memcmp(logits_vec.data(), logits_from.data(),
                                       vocab * sizeof(float)) == 0 &&
                           std::memcmp(logits_vec.data(), logits_live.data(),
                                       vocab * sizeof(float)) == 0;
    const bool good = bytes_ok && logits_ok;
    failed += good ? 0 : 1;
    std::printf("SNAPSHOT_COPY P %u: bytes %s, restore logits %s: %s\n", p,
                bytes_ok ? "equal" : "DIFFER",
                logits_ok ? "bit-identical" : "DIFFER", good ? "ok" : "FAIL");
    if (!good && !error.empty()) {
      std::printf("RESULT snapshot-copy: P %u: %s\n", p, error.c_str());
    }
    // Prefill consumed nothing past p; DecodeStep moved the session. Restore
    // the saved state so the next P continues from p.
    if (!engine->RestoreSnapshot(vec, &error) || engine->Position() != p) {
      std::printf("RESULT snapshot-copy: rewind to %u: %s\n", p, error.c_str());
      return 1;
    }
    if (p == ps.back()) {
      live_last = std::move(live);
      vec_last = std::move(vec);
    }
  }
  // Behind a prompt chunk: CopyTo of SaveSnapshotBehind matches the vector.
  {
    engine->Reset();
    std::vector<float> behind_logits(vocab);
    std::vector<std::uint8_t> behind_vec;
    g4::StateCopy behind_live;
    const bool behind_ok =
        engine->Prefill(ids.data(), 2048, nullptr, &error) &&
        engine->SaveSnapshotBehind(1025, behind_vec, behind_logits, &error) &&
        engine->SaveSnapshotBehind(1025, behind_live, behind_logits, &error);
    std::vector<std::uint8_t> behind_copied(behind_live.size());
    const bool behind_bytes = behind_ok &&
                              behind_live.CopyTo(behind_copied, &error) &&
                              behind_copied == behind_vec;
    failed += behind_bytes ? 0 : 1;
    std::printf("SNAPSHOT_COPY behind P 1025: bytes %s: %s\n",
                behind_bytes ? "equal" : "DIFFER",
                behind_bytes ? "ok" : "FAIL");
  }
  // A StateCopy of another model geometry is refused with today's text.
  {
    g4::StateCopy foreign;
    const bool loaded =
        g4::StateCopy::FromBytes(vec_last, head_bytes, &foreign, &error);
    if (loaded && foreign.head.size() > 16) {
      foreign.head[16] ^= 0xFF;  // window word
    }
    std::string why;
    const bool refused =
        loaded && !engine->RestoreSnapshot(foreign, &why) &&
        why.find("snapshot of another model geometry") != std::string::npos;
    failed += refused ? 0 : 1;
    std::printf("SNAPSHOT_COPY foreign geometry refused %s (%s): %s\n",
                refused ? "yes" : "NO", why.c_str(), refused ? "ok" : "FAIL");
  }
  // Planted error: the last ring run left out of the packed rows.
  {
    const std::uint32_t P = ps.back();
    const std::uint32_t raw =
        P + 1 > cfg.sliding_window ? P + 1 - cfg.sliding_window : 0;
    const std::uint32_t first = raw & ~std::uint32_t{15};
    std::uint32_t last_sliding = cfg.block_count;
    for (std::uint32_t b = 0; b < cfg.block_count; ++b) {
      if (cfg.IsSliding(b)) {
        last_sliding = b;
      }
    }
    const std::size_t row =
        last_sliding < cfg.block_count
            ? 2ULL * cfg.HeadCountKv(last_sliding) * cfg.HeadDim(last_sliding)
            : 0;
    const std::uint32_t count = P - first;
    const std::uint32_t ring_rows = 3072;
    const std::uint32_t last_row =
        count == 0 ? 0 : (first + count - 1) % ring_rows;
    const std::uint32_t run =
        count == 0 ? 0
                   : (last_row + 1 == ring_rows ||
                              (first % ring_rows) + count <= ring_rows
                          ? count
                          : last_row + 1);
    const std::size_t drop = static_cast<std::size_t>(run) * row;
    std::vector<std::uint8_t> planted = vec_last;
    bool cut = drop > 0 && planted.size() > head_bytes + drop;
    if (cut) {
      // Drop the last ring run from the last sliding V plane: it sits just
      // before the full-block planes.
      std::size_t sliding_bytes = 0;
      for (std::uint32_t b = 0; b < cfg.block_count; ++b) {
        if (cfg.IsSliding(b)) {
          const std::size_t r = 2ULL * cfg.HeadCountKv(b) * cfg.HeadDim(b);
          sliding_bytes += 2 * r * (P - first);
        }
      }
      const std::size_t v_end = head_bytes + sliding_bytes;
      planted.erase(planted.begin() + static_cast<std::ptrdiff_t>(v_end - drop),
                    planted.begin() + static_cast<std::ptrdiff_t>(v_end));
    }
    g4::StateCopy bad;
    std::string why;
    const bool refused =
        cut && (!g4::StateCopy::FromBytes(planted, head_bytes, &bad, &why) ||
                !engine->RestoreSnapshot(bad, &why));
    failed += refused ? 0 : 1;
    std::printf("SNAPSHOT_COPY planted last ring run left out refused %s: %s\n",
                refused ? "yes" : "NO", refused ? "ok" : "FAIL");
  }
  std::printf("RESULT snapshot-copy: %zu Ps, %d failed\n", ps.size(), failed);
  return failed == 0 ? 0 : 1;
}

/// --pass-ends IDS.bin [--lens N...]: the last row of the ids, computed at the
/// end of a pass of N rows behind a pass over the rows before them. Its logits
/// and every key and value the state holds are those of one pass over all ids,
/// bit for bit: a row does not depend on where its pass began.
int PassEnds(const std::string& model, const std::string& ids_path,
             const std::vector<std::uint32_t>& lens) {
  std::vector<std::int32_t> ids;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  const auto n = static_cast<std::uint32_t>(ids.size());
  if (n < 2 || lens.empty() ||
      std::ranges::any_of(
          lens, [&](std::uint32_t l) { return l == 0 || l >= n; })) {
    std::printf("RESULT pass-ends: %u ids, need every length in (0, %u)\n", n,
                n);
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(n + 1, 1024);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT pass-ends: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t vocab = engine->config().vocab_size;
  std::vector<float> want(vocab);
  std::vector<std::uint8_t> want_state;
  if (!engine->Prefill(ids.data(), n, want.data(), &error) ||
      !engine->SaveSnapshot(want_state, &error)) {
    std::printf("RESULT pass-ends: one pass: %s\n", error.c_str());
    return 1;
  }
  int failed = 0;
  for (const auto l : lens) {
    std::vector<float> got(vocab);
    std::vector<std::uint8_t> state;
    engine->Reset();
    if (!engine->Prefill(ids.data(), n - l, nullptr, &error) ||
        !engine->Prefill(ids.data() + (n - l), l, got.data(), &error) ||
        !engine->SaveSnapshot(state, &error)) {
      std::printf("RESULT pass-ends: %u rows: %s\n", l, error.c_str());
      return 1;
    }
    double most = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
      most = std::max(most, superroc::test::OrInf(std::abs(
                                static_cast<double>(got[i]) - want[i])));
    }
    const bool logits =
        std::memcmp(got.data(), want.data(), vocab * sizeof(float)) == 0;
    failed += logits && state == want_state ? 0 : 1;
    std::printf(
        "PASS_ENDS last pass %u of %u rows: logits %s (largest distance %.4g), "
        "state %s\n",
        l, n, logits ? "equal" : "DIFFER", most,
        state == want_state ? "equal" : "DIFFERS");
  }
  std::printf("RESULT pass-ends: %zu lengths, %d failed\n", lens.size(),
              failed);
  return failed == 0 ? 0 : 1;
}

/// Prompt pass against decode steps on the same ids: for each length L,
/// the last row's logits of Prefill(L) and of L decode steps, KL and top-1.
int PromptVsStep(const std::string& model, const std::string& ids_path,
                 const std::vector<std::uint32_t>& lens) {
  std::vector<std::int32_t> ids;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  std::uint32_t longest = 0;
  for (const auto l : lens) {
    longest = std::max(longest, l);
  }
  if (lens.empty() || ids.size() < longest || longest < 2) {
    std::printf("RESULT prompt-vs-step: %zu ids, need %u\n", ids.size(),
                longest);
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(longest, 1024);
  opt.inject = g_inject;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT prompt-vs-step: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  std::vector<float> a(V), b(V);
  for (const auto len : lens) {
    engine->Reset();
    if (!engine->Prefill(ids.data(), len, a.data(), &error)) {
      std::printf("RESULT prompt-vs-step: prompt pass: %s\n", error.c_str());
      return 1;
    }
    engine->Reset();
    for (std::uint32_t r = 0; r < len; ++r) {
      if (!engine->DecodeStep(ids[r], b.data(), &error)) {
        std::printf("RESULT prompt-vs-step: step: %s\n", error.c_str());
        return 1;
      }
    }
    const double la = LogSumExp(a.data(), V), lb = LogSumExp(b.data(), V);
    double kl = 0.0, sq = 0.0, sd = 0.0;
    for (std::size_t i = 0; i < V; ++i) {
      const double pa = a[i] - la;
      kl += std::exp(pa) * (pa - (b[i] - lb));
      sq += static_cast<double>(b[i]) * b[i];
      sd += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    }
    std::printf(
        "PVS len %u: KL(prompt || steps) %.3e, logits rel %.3e, top1 "
        "%s\n",
        len, std::max(kl, 0.0), std::sqrt(sd / std::max(sq, 1e-30)),
        Argmax(a.data(), V) == Argmax(b.data(), V) ? "same" : "DIFFERS");
  }
  return 0;
}

/// One text along every path a session can take (--score-paths). The steps are
/// the reference; a path's row says how far its log probability of the text's
/// next token is from theirs, on average and at the worst place.
int ScorePaths(const std::string& model, const std::string& ids_path,
               std::uint32_t every, std::uint32_t copy, bool bos,
               const std::string& which, const std::string& out) {
  std::vector<std::int32_t> ids = CheckIds(model, ids_path);
  if (!bos && !ids.empty()) {
    ids.erase(ids.begin());
  }
  if (ids.size() < 8 || every == 0) {
    std::printf("RESULT score-paths: %zu ids\n", ids.size());
    return 1;
  }
  std::string error;
  g4::EngineOptions opt;
  const std::uint32_t N = static_cast<std::uint32_t>(ids.size());
  opt.max_context = std::max<std::uint32_t>(N + 64, 1024);
  opt.inject = g_inject;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT score-paths: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  struct Place {
    double lp{0.0};
    std::size_t best{0};
    double best_lp{0.0};
    bool set{false};
  };
  using Path = std::vector<Place>;  // [q] = what stands in front of token q
  const auto read = [&](const float* row, std::uint32_t q, Path* path) {
    const double lse = LogSumExp(row, V);
    const std::size_t b = Argmax(row, V);
    (*path)[q] = {static_cast<double>(row[ids[q]]) - lse, b,
                  static_cast<double>(row[b]) - lse, true};
  };
  std::vector<float> logits(V), many(V * g4::Engine::kVerifyRows);
  const auto fail = [&](const char* what) {
    std::printf("RESULT score-paths: %s: %s\n", what, error.c_str());
    return 1;
  };
  Path steps(N);
  engine->Reset();
  for (std::uint32_t r = 0; r + 1 < N; r += g4::Engine::kStepRows) {
    // Check passes of up to kStepRows rows are steps bit for bit.
    const std::uint32_t n = std::min(g4::Engine::kStepRows, N - 1 - r);
    std::int32_t picks[g4::Engine::kStepRows];
    if (!engine->Verify(ids.data() + r, n, picks, many.data(), &error)) {
      return fail("step");
    }
    for (std::uint32_t i = 0; i < n; ++i) {
      read(many.data() + i * V, r + i + 1, &steps);
    }
  }
  const auto report = [&](const std::string& name, const Path& path) {
    double sum = 0.0, base = 0.0, diff = 0.0, worst = 0.0;
    std::size_t n = 0, other = 0;
    std::uint32_t at = 0;
    for (std::uint32_t q = 1; q < N; ++q) {
      if (!path[q].set) {
        continue;
      }
      const double d = path[q].lp - steps[q].lp;
      sum += path[q].lp;
      base += steps[q].lp;
      diff += std::abs(d);
      other += path[q].best != steps[q].best ? 1U : 0U;
      if (!(std::abs(d) <= worst)) {
        worst = std::abs(d);
        at = q;
      }
      ++n;
    }
    std::printf(
        "PATH %-14s places %4zu loss %.4f (steps there %.4f) | from the steps: "
        "mean %.4f, worst %.3f at %u, other best word at %zu\n",
        name.c_str(), n, -sum / static_cast<double>(n),
        -base / static_cast<double>(n), diff / static_cast<double>(n), worst,
        at, other);
    std::fflush(stdout);
  };
  report("steps", steps);
  if (copy > 0) {
    std::printf("COPIES of %u tokens, sum of each:", copy);
    for (std::uint32_t from = bos ? 1 : 0; from + copy <= N; from += copy) {
      double sum = 0.0;
      for (std::uint32_t q = from; q < from + copy; ++q) {
        sum += steps[q].lp;
      }
      std::printf(" %.0f", sum);
    }
    std::printf("\nIDS");
    for (std::uint32_t q = 0; q < std::min(copy + 1, N); ++q) {
      std::printf(" %d", ids[q]);
    }
    std::printf("\n");
  }
  std::vector<std::pair<std::string, Path>> kept;
  // A check pass of `rows`, `refused` of them wrong words behind the right
  // ones, which are rolled back.
  std::istringstream names(which);
  std::vector<std::uint32_t> widths;
  for (std::string word; names >> word;) {
    if (word[0] == 'p') {
      widths.push_back(static_cast<std::uint32_t>(std::stoul(word.substr(1))));
      continue;
    }
    const auto dash = word.find('-');
    const auto rows = static_cast<std::uint32_t>(std::stoul(word));
    const auto refused =
        dash == std::string::npos
            ? 0U
            : static_cast<std::uint32_t>(std::stoul(word.substr(dash + 1)));
    if (rows == 0 || rows > g4::Engine::kVerifyRows || refused >= rows) {
      std::printf("RESULT score-paths: no path %s\n", word.c_str());
      return 1;
    }
    Path path(N);
    engine->Reset();
    if (!engine->DecodeStep(ids[0], logits.data(), &error)) {
      return fail("first step");
    }
    std::vector<std::int32_t> in(rows), picks(rows);
    for (std::uint32_t r = 1; r + 1 < N;) {
      const std::uint32_t good = std::min(rows - refused, N - 1 - r);
      const std::uint32_t n = std::min(good + refused, N + 63 - r);
      for (std::uint32_t i = 0; i < n; ++i) {
        in[i] = i < good ? ids[r + i] : ids[(r + i * 7) % N];
      }
      if (!engine->Verify(in.data(), n, picks.data(), many.data(), &error) ||
          (n > good && !engine->Rollback(n - good))) {
        return fail("check pass");
      }
      for (std::uint32_t i = 0; i < good; ++i) {
        read(many.data() + i * V, r + i + 1, &path);
      }
      r += good;
    }
    const std::string name =
        "check " + std::to_string(rows) +
        (refused > 0 ? "-" + std::to_string(refused) : std::string());
    report(name, path);
    kept.emplace_back(name, std::move(path));
  }
  for (const std::uint32_t width : widths) {
    Path path(N);
    for (std::uint32_t q = every; q < N; q += every) {
      engine->Reset();
      for (std::uint32_t r = 0; r < q;) {
        const std::uint32_t n = width == 0 ? q : std::min(width, q - r);
        if (!engine->Prefill(ids.data() + r, n, logits.data(), &error)) {
          return fail("prompt pass");
        }
        r += n;
      }
      read(logits.data(), q, &path);
    }
    const std::string name =
        width == 0 ? "prompt whole" : "prompt by " + std::to_string(width);
    report(name, path);
    kept.emplace_back(name, std::move(path));
  }
  if (!out.empty()) {
    // One line per token: its id, then every path's log probability of it.
    File f = Open(out, "w");
    if (!f) {
      return fail("output file");
    }
    std::fprintf(f.get(), "id steps");
    for (const auto& [name, path] : kept) {
      std::string word = name;
      std::replace(word.begin(), word.end(), ' ', '_');
      std::fprintf(f.get(), " %s", word.c_str());
    }
    for (std::uint32_t q = 0; q < N; ++q) {
      std::fprintf(f.get(), "\n%d %.5f", ids[q], steps[q].lp);
      for (const auto& [name, path] : kept) {
        std::fprintf(f.get(), path[q].set ? " %.5f" : " nan", path[q].lp);
      }
    }
    std::fprintf(f.get(), "\n");
  }
  std::printf("PLACE    id |    steps (best)");
  for (const auto& [name, path] : kept) {
    std::printf(" | %s", name.c_str());
  }
  std::printf("\n");
  for (std::uint32_t q = every; q < N; q += every) {
    std::printf("%5u %6d | %7.3f (%zu %.2f)", q, ids[q], steps[q].lp,
                steps[q].best, steps[q].best_lp);
    for (const auto& [name, path] : kept) {
      std::printf(" | %7.3f%s", path[q].lp,
                  path[q].best == steps[q].best ? " " : "*");
    }
    std::printf("\n");
  }
  std::printf("RESULT score-paths: done\n");
  return 0;
}

/// Session state (A6, CONTRACT section 3): for each start position P0,
/// P0 decode steps, a snapshot, N more steps (reference logits); then a
/// rollback of N/2 and the same tokens again, and a restore of the snapshot
/// into a reset session and the same N tokens again: every logits row must
/// be bit-identical. Also checks the refusals (rollback > 2048 or past the
/// start; a truncated or foreign snapshot).
int State(const std::string& model, const std::string& ids_path,
          const std::vector<std::uint32_t>& starts) {
  constexpr std::uint32_t kN = 24;
  std::vector<std::int32_t> ids = CheckIds(model, ids_path);
  std::uint32_t longest = 0;
  for (const auto p : starts) {
    longest = std::max(longest, p + kN);
  }
  if (starts.empty() || ids.size() < longest) {
    std::printf("RESULT state: %zu ids, need %u\n", ids.size(), longest);
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(longest, 1024);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT state: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  int failed = 0;
  const auto steps = [&](std::uint32_t from, std::uint32_t to,
                         std::vector<float>* out) {
    std::vector<float> row(V);
    for (std::uint32_t r = from; r < to; ++r) {
      if (!engine->DecodeStep(ids[r], row.data(), &error)) {
        return false;
      }
      if (out != nullptr) {
        out->insert(out->end(), row.begin(), row.end());
      }
    }
    return true;
  };
  const auto same = [&](const std::vector<float>& a, const float* b,
                        std::size_t n) {
    return a.size() >= n && std::memcmp(a.data(), b, n * sizeof(float)) == 0;
  };
  for (const auto p0 : starts) {
    std::vector<float> ref, again, restored;
    std::vector<std::uint8_t> snap;
    engine->Reset();
    bool ok = steps(0, p0, nullptr) && engine->SaveSnapshot(snap, &error) &&
              steps(p0, p0 + kN, &ref);
    if (!ok) {
      std::printf("STATE P0 %u: run: %s: FAIL\n", p0, error.c_str());
      ++failed;
      continue;
    }
    // Rollback of the last N/2 positions, then the same tokens.
    const bool rb = engine->Rollback(kN / 2) &&
                    engine->Position() == p0 + kN / 2 &&
                    steps(p0 + kN / 2, p0 + kN, &again);
    const bool rb_same =
        rb && same(again, ref.data() + (kN / 2) * V, (kN / 2) * V);
    // Restore into a reset session, then the same N tokens.
    engine->Reset();
    const bool rs = engine->RestoreSnapshot(snap, &error) &&
                    engine->Position() == p0 && steps(p0, p0 + kN, &restored);
    const bool rs_same = rs && same(restored, ref.data(), kN * V);
    // Restore over a session at another position (warm session).
    engine->Reset();
    const bool warm =
        steps(0, 7, nullptr) && engine->RestoreSnapshot(snap, &error);
    std::vector<float> warm_rows;
    const bool warm_same = warm && steps(p0, p0 + 4, &warm_rows) &&
                           same(warm_rows, ref.data(), 4 * V);
    std::printf(
        "STATE P0 %u: snapshot %zu B; rollback %u then replay %s; "
        "restore then replay %s; restore over a warm session %s\n",
        p0, snap.size(), kN / 2, rb_same ? "bit-identical" : "DIFFERS",
        rs_same ? "bit-identical" : "DIFFERS",
        warm_same ? "bit-identical" : "DIFFERS");
    failed += (rb_same && rs_same && warm_same) ? 0 : 1;
    // Refusals: they must fail and leave a usable session.
    std::vector<std::uint8_t> cut(snap.begin(), snap.end() - 2);
    std::vector<std::uint8_t> foreign = snap;
    foreign[0] ^= 0xFF;
    engine->Reset();
    const bool refusals =
        !engine->Rollback(1) && !engine->RestoreSnapshot(cut, nullptr) &&
        !engine->RestoreSnapshot(foreign, nullptr) && steps(0, 3, nullptr) &&
        !engine->Rollback(2049) && !engine->Rollback(4);
    std::printf(
        "STATE P0 %u: refusals (rollback past start or > 2048, "
        "truncated or foreign snapshot) %s\n",
        p0, refusals ? "ok" : "WRONG");
    failed += refusals ? 0 : 1;
  }
  std::printf("RESULT state: %zu start positions, %d failed\n", starts.size(),
              failed);
  return failed == 0 ? 0 : 1;
}

/// Speed: for each context C, the prompt pass over C ids (ids repeated when
/// the file is shorter) and the same length again in the same process (the
/// warm pass; the engine loads with warm_up off so the first one is cold),
/// then greedy decoding (Generate: device argmax, no host copy per step)
/// timed over `steps` tokens after 4 warm-up steps. The first context's
/// tokens are also produced through DecodeStep with host argmax: the two
/// token lists must be equal (replies unchanged).
int Bench(const std::string& model, const std::string& ids_path,
          const std::vector<std::uint32_t>& contexts, std::uint32_t steps) {
  std::vector<std::int32_t> base;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      base.push_back(v);
    }
  }
  std::uint32_t longest = 0;
  for (const auto c : contexts) {
    longest = std::max(longest, c);
  }
  if (base.size() < 2 || contexts.empty() || steps == 0) {
    std::printf("RESULT bench: arguments\n");
    return 1;
  }
  std::vector<std::int32_t> ids;
  while (ids.size() < longest) {
    ids.insert(ids.end(), base.begin(), base.end());
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = longest + steps + 8;
  opt.warm_up = false;  // the first context's pass is meant to be cold
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT bench: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };
  int failed = 0;
  for (std::size_t ci = 0; ci < contexts.size(); ++ci) {
    const std::uint32_t ctx = contexts[ci];
    engine->Reset();
    std::vector<float> logits(V);
    const auto t0 = now();
    if (!engine->Prefill(ids.data(), ctx, logits.data(), &error)) {
      std::printf("RESULT bench: prompt pass %u: %s\n", ctx, error.c_str());
      return 1;
    }
    const double prompt_s = secs(t0, now());
    // The same length again in this process (the warm pass): Reset first,
    // since a second pass at Position() would lengthen the history and
    // change the numbers. The decode below runs from this pass's state.
    engine->Reset();
    const auto tw = now();
    if (!engine->Prefill(ids.data(), ctx, logits.data(), &error)) {
      std::printf("RESULT bench: prompt warm %u: %s\n", ctx, error.c_str());
      return 1;
    }
    const double prompt_warm_s = secs(tw, now());
    const auto first = static_cast<std::int32_t>(Argmax(logits.data(), V));
    std::vector<std::int32_t> warm(4), out(steps);
    if (!engine->Generate(first, 4, warm.data(), &error)) {
      std::printf("RESULT bench: generate: %s\n", error.c_str());
      return 1;
    }
    const auto t1 = now();
    if (!engine->Generate(warm.back(), steps, out.data(), &error)) {
      std::printf("RESULT bench: generate: %s\n", error.c_str());
      return 1;
    }
    const double dec_s = secs(t1, now());
    std::printf(
        "BENCH ctx %u: prompt pass %.3f s = %.1f tok/s; decode %u "
        "tokens %.3f s = %.2f tok/s\n",
        ctx, prompt_s, ctx / prompt_s, steps, dec_s, steps / dec_s);
    std::printf("BENCH ctx %u: prompt warm %.3f s = %.1f tok/s\n", ctx,
                prompt_warm_s, ctx / prompt_warm_s);
    if (ci == 0) {
      // The same tokens through DecodeStep with host argmax.
      engine->Reset();
      if (!engine->Prefill(ids.data(), ctx, logits.data(), &error)) {
        return 1;
      }
      std::int32_t tok = first;
      std::vector<std::int32_t> host_path;
      for (std::uint32_t i = 0; i < 4 + steps; ++i) {
        if (!engine->DecodeStep(tok, logits.data(), &error)) {
          std::printf("RESULT bench: step: %s\n", error.c_str());
          return 1;
        }
        tok = static_cast<std::int32_t>(Argmax(logits.data(), V));
        host_path.push_back(tok);
      }
      std::vector<std::int32_t> dev_path(warm);
      dev_path.insert(dev_path.end(), out.begin(), out.end());
      const bool equal = dev_path == host_path;
      std::string toks;
      for (const auto t : dev_path) {
        toks += std::to_string(t) + ' ';
      }
      std::printf("BENCH ctx %u: tokens %s\n", ctx, toks.c_str());
      std::printf(
          "BENCH ctx %u: device-argmax tokens vs host-argmax tokens "
          "(%zu): %s\n",
          ctx, dev_path.size(), equal ? "equal" : "DIFFER");
      failed += equal ? 0 : 1;
    }
  }
  std::printf("RESULT bench: %s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

/// The prompt ids of one reference record (the --teacher format: magic,
/// vocab, prompt length, continuation length, then the prompt and
/// continuation ids): the first prompt-length ids.
bool ReadPromptIds(const std::string& path, std::vector<std::int32_t>* ids) {
  File f = Open(path, "rb");
  std::int32_t hdr[4] = {};
  if (!f || std::fread(hdr, 4, 4, f.get()) != 4 || hdr[0] != 0x47344c47 ||
      hdr[2] <= 0) {
    return false;
  }
  ids->resize(static_cast<std::size_t>(hdr[2]));
  return std::fread(ids->data(), 4, ids->size(), f.get()) == ids->size();
}

/// One depth-4 chain from the live session view (Engine::DrafterView)
/// against the same chain from a view built by hand here out of a
/// snapshot of the same history: the snapshot's rows of the last sliding
/// block laid back into a ring (position t in row t % ring rows, the
/// slots the snapshot does not carry stay zero and are outside the
/// drafter's mask) and of the last full block into a plane, with the
/// geometry taken from the config. The history is `n` ids: n - 1 decode
/// steps and a 1-row verify, whose hidden row and argmax feed both
/// chains at position n. The k_norm and embedding fields are the live
/// view's: what is checked is the state layout. Leaves Position() at n.
bool DraftViewCheck(g4::Engine& engine, g4::MtpGpu& drafter,
                    const std::vector<std::int32_t>& ids, std::uint32_t n) {
  std::string error;
  const auto fail = [&](const std::string& why) {
    std::printf("DRAFT-VIEW: %s\n", why.c_str());
    return false;
  };
  const auto& c = engine.config();
  if (n < 2 || ids.size() < n) {
    return fail("history too short");
  }
  engine.Reset();
  for (std::uint32_t r = 0; r + 1 < n; ++r) {
    if (!engine.DecodeStep(ids[r], nullptr, &error)) {
      return fail(error);
    }
  }
  std::int32_t id_last = 0;
  if (!engine.Verify(ids.data() + (n - 1), 1, &id_last, nullptr, &error)) {
    return fail(error);
  }
  const float* h = engine.VerifyHidden(0);
  g4::MtpTargetView live;
  std::vector<std::uint8_t> snap;
  if (h == nullptr || !engine.DrafterView(&live) ||
      !engine.SaveSnapshot(snap, &error)) {
    return fail(error.empty() ? "no live view" : error);
  }
  std::uint32_t swa = c.block_count;
  std::uint32_t full = c.block_count;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsFull(b)) {
      full = b;
    } else {
      swa = b;
    }
  }
  // The snapshot (SaveSnapshot): six u32 words (magic, layout, P, ring
  // rows, window, block count), then the block pattern bytes, the per-layer
  // KV heads and head dims, then per sliding block its K rows then V rows
  // of positions first .. P - 1, then per full block its V-hat rows
  // 0 .. P - 1, F16 as stored. Only P, the ring rows and the window are
  // read here; the block count sizes the header skip.
  std::uint32_t fixed[6] = {};
  if (swa == c.block_count || full == c.block_count ||
      snap.size() < sizeof(fixed)) {
    return fail("snapshot or blocks missing");
  }
  std::memcpy(fixed, snap.data(), sizeof(fixed));
  const std::uint32_t p = fixed[2];
  const std::uint32_t ring_rows = fixed[3];
  const std::uint32_t window = fixed[4];
  const std::size_t header_bytes =
      sizeof(fixed) + (1 + 2 * sizeof(std::uint32_t)) * fixed[5];
  if (snap.size() < header_bytes) {
    return fail("snapshot or blocks missing");
  }
  // Layout 3: the sliding rows start at the window start floored to 16,
  // matching SaveSnapshot's SnapshotFirst.
  const std::uint32_t first =
      (p + 1 > window ? p + 1 - window : 0) & ~std::uint32_t{15};
  const std::uint8_t* swa_k = nullptr;
  const std::uint8_t* swa_v = nullptr;
  const std::uint8_t* vhat = nullptr;
  const std::uint8_t* cur = snap.data() + header_bytes;
  for (const bool full_pass : {false, true}) {
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      if (c.IsFull(b) != full_pass) {
        continue;
      }
      const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
      if (full_pass) {
        if (b == full) {
          vhat = cur;
        }
        cur += row * p;
      } else {
        if (b == swa) {
          swa_k = cur;
          swa_v = cur + row * (p - first);
        }
        cur += 2 * row * (p - first);
      }
    }
  }
  if (p != n || cur != snap.data() + snap.size() || swa_k == nullptr ||
      vhat == nullptr) {
    return fail("snapshot layout disagrees with the config");
  }
  const std::size_t swa_row =
      static_cast<std::size_t>(c.HeadCountKv(swa)) * c.HeadDim(swa);
  const std::size_t full_row =
      static_cast<std::size_t>(c.HeadCountKv(full)) * c.HeadDim(full);
  std::vector<std::uint16_t> ring_k(
      static_cast<std::size_t>(ring_rows) * swa_row, 0);
  std::vector<std::uint16_t> ring_v(ring_k.size(), 0);
  for (std::uint32_t t = first; t < p; ++t) {
    const std::size_t slot = static_cast<std::size_t>(t % ring_rows) * swa_row;
    const std::size_t src = static_cast<std::size_t>(t - first) * swa_row * 2;
    std::memcpy(&ring_k[slot], swa_k + src, swa_row * 2);
    std::memcpy(&ring_v[slot], swa_v + src, swa_row * 2);
  }
  void* dk = nullptr;
  void* dv = nullptr;
  void* dp = nullptr;
  const std::size_t ring_bytes = ring_k.size() * sizeof(std::uint16_t);
  const std::size_t plane_bytes = static_cast<std::size_t>(p) * full_row * 2;
  bool ok =
      hipMalloc(&dk, ring_bytes) == hipSuccess &&
      hipMalloc(&dv, ring_bytes) == hipSuccess &&
      hipMalloc(&dp, plane_bytes) == hipSuccess &&
      hipMemcpy(dk, ring_k.data(), ring_bytes, hipMemcpyHostToDevice) ==
          hipSuccess &&
      hipMemcpy(dv, ring_v.data(), ring_bytes, hipMemcpyHostToDevice) ==
          hipSuccess &&
      hipMemcpy(dp, vhat, plane_bytes, hipMemcpyHostToDevice) == hipSuccess;
  g4::MtpTargetView hand = live;
  hand.swa = g4::Gemma4RingView{static_cast<std::uint16_t*>(dk),
                                static_cast<std::uint16_t*>(dv),
                                ring_rows,
                                c.HeadCountKv(swa),
                                c.HeadDim(swa),
                                window};
  hand.full = g4::Gemma4FullPlaneView{static_cast<std::uint16_t*>(dp), p,
                                      c.HeadCountKv(full), c.HeadDim(full)};
  std::int32_t a[4] = {};
  std::int32_t b[4] = {};
  // The drafter here runs on this check's own stream, not the engine's:
  // the FP4 slot sets attach 1:1 to streams and an unattached stream is
  // refused in-launch, so attach (growing one set) and warm it first,
  // and detach before the stream is destroyed. The engine's stream is
  // already synchronized (the verify and the snapshot), so reading the
  // session state from this stream is safe.
  hipStream_t stream = nullptr;
  ok = ok && hipStreamCreate(&stream) == hipSuccess &&
       superroc_fp4_slot_stream_attach_grow(stream, "DraftViewCheck", 1024) >=
           0 &&
       superroc::hip::WarmupRocmFp4Slots(8192, stream);
  float probability[4] = {};
  std::vector<float> logits(drafter.LogitCount());
  ok = ok && drafter.Draft(live, id_last, h, p, 4, a, stream, &error) &&
       drafter.Draft(hand, id_last, h, p, 4, b, stream, &error, probability) &&
       hipMemcpy(logits.data(), drafter.Logits(), logits.size() * sizeof(float),
                 hipMemcpyDeviceToHost) == hipSuccess;
  // A chain that ends with the first unsure proposal: a limit just above each
  // probability in turn gives the same tokens up to the first one under it, and
  // no step behind that.
  bool stops = true;
  std::uint32_t lengths[4] = {};
  for (int k = 0; ok && k < 4; ++k) {
    const float limit = std::nextafter(probability[k], 2.0F);
    std::uint32_t want = 1;
    while (want < 4 && !(probability[want - 1] < limit)) {
      ++want;
    }
    std::int32_t t[4] = {-1, -1, -1, -1};
    float q[4] = {};
    const std::uint64_t before = drafter.StepTimeCount();
    ok = drafter.Draft(hand, id_last, h, p, 4, t, stream, &error, q, limit,
                       &lengths[k]);
    stops = stops && lengths[k] == want &&
            drafter.StepTimeCount() - before == want &&
            std::memcmp(t, b, want * sizeof(t[0])) == 0 &&
            std::memcmp(q, probability, want * sizeof(q[0])) == 0 &&
            (want == 4 || t[want] == -1);
  }
  // One look after the first step only: the chain is cut there or whole.
  for (const float limit : {0.5F * probability[0], 2.0F}) {
    std::int32_t t[4] = {-1, -1, -1, -1};
    float q[4] = {};
    std::uint32_t steps = 0;
    ok = ok && drafter.Draft(hand, id_last, h, p, 4, t, stream, &error, q,
                             limit, &steps, 1);
    stops = stops && steps == (limit > 1.0F ? 1U : 4U) &&
            std::memcmp(t, b, steps * sizeof(t[0])) == 0;
  }
  if (stream != nullptr) {
    (void)superroc_fp4_slot_stream_detach(stream);
    (void)hipStreamDestroy(stream);
  }
  (void)hipFree(dk);
  (void)hipFree(dv);
  (void)hipFree(dp);
  if (!ok) {
    return fail(error.empty() ? "device copies" : error);
  }
  const bool equal = std::memcmp(a, b, sizeof(a)) == 0;
  std::printf(
      "DRAFT-VIEW pos %u depth 4: live %d %d %d %d, hand-built %d %d %d "
      "%d: %s\n",
      p, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
      equal ? "equal" : "DIFFER");
  // The confidence the draft gate reads: the last step's against its logits.
  const float expected = superroc::hip::MtpTop1Probability(logits);
  const bool confident = probability[0] > 0.0F && probability[0] <= 1.0F &&
                         std::fabs(probability[3] - expected) <= 1e-3F;
  std::printf(
      "DRAFT-PROBABILITY %.4f %.4f %.4f %.4f, last on the host %.4f: "
      "%s\n",
      probability[0], probability[1], probability[2], probability[3], expected,
      confident ? "equal" : "DIFFER");
  std::printf("DRAFT-STOP chains of %u %u %u %u steps: %s\n", lengths[0],
              lengths[1], lengths[2], lengths[3], stops ? "right" : "WRONG");
  return equal && confident && stops;
}

/// `spec` empty: the built-in head rows. "full": every vocabulary row.
/// Otherwise a comma-separated list of "full" and int32 id files. Ids are
/// sorted so a tied logit keeps the lower id, the same rule as the full head.
bool HeadLists(const std::string& spec,
               std::vector<std::vector<std::int32_t>>* out) {
  out->clear();
  auto add_builtin = [&] {
    std::vector<std::int32_t> ids(kDraftHeadRows,
                                  kDraftHeadRows + kDraftHeadRowsCount);
    std::sort(ids.begin(), ids.end());
    out->push_back(std::move(ids));
  };
  auto add_file = [&](const std::string& path) {
    File f = Open(path, "rb");
    std::vector<std::int32_t> ids;
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
    if (!f || ids.empty()) {
      return false;
    }
    std::sort(ids.begin(), ids.end());
    out->push_back(std::move(ids));
    return true;
  };
  if (spec.empty()) {
    add_builtin();
    return true;
  }
  std::size_t start = 0;
  while (start <= spec.size()) {
    const std::size_t comma = spec.find(',', start);
    const std::string tok = spec.substr(
        start, comma == std::string::npos ? std::string::npos : comma - start);
    if (tok == "full") {
      out->emplace_back();
    } else if (!tok.empty() && !add_file(tok)) {
      return false;
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  return !out->empty();
}

bool ArmHead(g4::MtpGpu& drafter, const std::vector<std::int32_t>& ids,
             std::string* error) {
  if (!drafter.SetShortlist(ids, error)) {
    return false;
  }
  if (ids.empty()) {
    std::printf("draft head rows all\n");
  } else {
    std::printf("draft head rows %zu\n", ids.size());
  }
  std::fflush(stdout);
  return true;
}

double Harmonic(const std::vector<double>& rates) {
  double inv = 0.0;
  for (const double r : rates) {
    inv += 1.0 / r;
  }
  return static_cast<double>(rates.size()) / inv;
}

/// From the snapshot `snap` of a warmed start state (whose next input
/// token is `start`): one timed plain Generate of `steps` tokens and, per
/// depth, one timed GenerateDrafted, each from the restored snapshot.
/// The drafted path runs once untimed first, so its lazy buffers are not
/// in any timing (both heads, when the miss window can switch). Each
/// drafted request starts with ResetDraftMode. Prints one line per run
/// under `label`; returns how many depths produced tokens different from
/// the plain run's, or -1 on an error (already printed). `depth_rate`,
/// when set, receives tok/s. With `force_modes`, two further untimed
/// requests hold list mode and full-head mode and compare again.
int DraftCompare(g4::Engine& engine, g4::MtpGpu& drafter,
                 const std::vector<std::uint8_t>& snap, std::int32_t start,
                 std::uint32_t steps, const std::vector<std::uint32_t>& depths,
                 const std::string& label,
                 std::map<std::uint32_t, double>* depth_rate,
                 bool force_modes = false) {
  std::string error;
  const auto fail = [&]() {
    std::printf("RESULT %s: %s\n", label.c_str(), error.c_str());
    return -1;
  };
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };
  const std::uint32_t warm_n = std::min<std::uint32_t>(steps, 8);
  drafter.ResetDraftMode();
  std::vector<std::int32_t> warm_out(warm_n);
  if (!engine.RestoreSnapshot(snap, &error) ||
      !engine.GenerateDrafted(drafter, start, warm_n, depths.front(),
                              warm_out.data(), nullptr, &error)) {
    return fail();
  }
  if (drafter.DraftFallbackEnabled() && drafter.ShortlistActive()) {
    g4::DraftModeState forced = drafter.SaveDraftMode();
    forced.mode = g4::kDraftModeFull;
    drafter.RestoreDraftMode(forced);
    std::vector<std::int32_t> warm_full(warm_n);
    if (!engine.RestoreSnapshot(snap, &error) ||
        !engine.GenerateDrafted(drafter, start, warm_n, depths.front(),
                                warm_full.data(), nullptr, &error)) {
      return fail();
    }
  }
  if (!engine.RestoreSnapshot(snap, &error)) {
    return fail();
  }
  std::vector<std::int32_t> plain(steps), out(steps);
  const auto t0 = now();
  if (!engine.Generate(start, steps, plain.data(), &error)) {
    return fail();
  }
  const double plain_s = secs(t0, now());
  std::printf("%s: plain %.2f tok/s\n", label.c_str(), steps / plain_s);
  int differ = 0;
  for (const auto depth : depths) {
    if (!engine.RestoreSnapshot(snap, &error)) {
      return fail();
    }
    g4::DraftStats stats;
    drafter.ResetDraftMode();
    drafter.ResetStepTime();
    const auto t1 = now();
    if (!engine.GenerateDrafted(drafter, start, steps, depth, out.data(),
                                &stats, &error)) {
      return fail();
    }
    const double s = secs(t1, now());
    const bool equal = out == plain;
    const double acceptance = stats.drafted == 0
                                  ? 0.0
                                  : static_cast<double>(stats.accepted) /
                                        static_cast<double>(stats.drafted);
    const double per_cycle =
        stats.cycles == 0
            ? 0.0
            : static_cast<double>(steps) / static_cast<double>(stats.cycles);
    const double step_ms =
        drafter.StepTimeCount() == 0
            ? 0.0
            : drafter.StepTimeMs() /
                  static_cast<double>(drafter.StepTimeCount());
    const double rate = steps / s;
    std::printf(
        "%s depth %u: %.2f tok/s, tokens equal %s, acceptance %llu/%llu "
        "= %.3f, tokens/cycle %.2f, cycles %llu, draft step %.3f ms\n",
        label.c_str(), depth, rate, equal ? "yes" : "NO",
        static_cast<unsigned long long>(stats.accepted),
        static_cast<unsigned long long>(stats.drafted), acceptance, per_cycle,
        static_cast<unsigned long long>(stats.cycles), step_ms);
    std::fflush(stdout);
    if (depth_rate != nullptr) {
      (*depth_rate)[depth] = rate;
    }
    differ += equal ? 0 : 1;
  }
  if (!force_modes || !drafter.ShortlistActive()) {
    return differ;
  }
  // Hold each head for a whole request. Enough ids past the armed list (or
  // a repeated id the list cannot contain twice) flip the window to the
  // full head; the fallback is then switched off so the request stays there.
  const std::uint32_t depth = depths.front();
  const auto hold = [&](bool full, const char* name) {
    if (!engine.RestoreSnapshot(snap, &error)) {
      return false;
    }
    drafter.SetDraftFallback(true);
    drafter.ResetDraftMode();
    if (full) {
      const std::vector<std::int32_t> absent(g4::kDraftMissLimit, -1);
      drafter.ObserveEmitted(absent.data(), g4::kDraftMissLimit);
      if (drafter.SaveDraftMode().mode != g4::kDraftModeFull) {
        error = "the misses did not score the full head";
        return false;
      }
    }
    drafter.SetDraftFallback(false);
    if (!engine.GenerateDrafted(drafter, start, steps, depth, out.data(),
                                nullptr, &error)) {
      return false;
    }
    const bool same = out == plain;
    const char* mode =
        drafter.SaveDraftMode().mode == g4::kDraftModeFull ? "full" : "list";
    std::printf("%s force %s: tokens equal %s, mode %s\n", label.c_str(), name,
                same ? "yes" : "NO", mode);
    std::fflush(stdout);
    differ += same && (full ? mode[0] == 'f' : mode[0] == 'l') ? 0 : 1;
    return true;
  };
  if (!hold(false, "list") || !hold(true, "full")) {
    return fail();
  }
  drafter.SetDraftFallback(g_draft_fallback);
  return differ;
}

/// Per verify pass size N = 1..5 from the snapshot state: one Verify with
/// cost collection on (per-class hipEvent spans and byte counts, distinct
/// routed experts from the rows' ids) and N single DecodeSteps timed as
/// the per-row reference, each rolled back. Prints one VERIFY-REPORT line
/// per N (a class time of -1.000 ms was not measured: the per-row path).
/// Returns 0 on success, 1 on an error (already printed).
int VerifyReport(g4::Engine& engine, const std::vector<std::uint8_t>& snap,
                 const std::vector<std::int32_t>& ids, std::uint32_t ctx) {
  std::string error;
  const auto fail = [&]() {
    engine.SetVerifyStats(false);
    std::printf("RESULT verify-report: %s\n", error.c_str());
    return 1;
  };
  const auto now = [] { return std::chrono::steady_clock::now(); };
  if (!engine.RestoreSnapshot(snap, &error)) {
    return fail();
  }
  engine.SetVerifyStats(true);
  for (std::uint32_t n = 1; n <= 5; ++n) {
    std::int32_t rows_in[5] = {0};
    std::int32_t am[5] = {0};
    for (std::uint32_t i = 0; i < n; ++i) {
      rows_in[i] = ids[i % ids.size()];
    }
    if (!engine.Verify(rows_in, n, am, nullptr, &error) ||
        !engine.Rollback(n)) {
      return fail();
    }
    g4::VerifyStats st;
    if (!engine.LastVerifyStats(&st)) {
      error = "no verify stats";
      return fail();
    }
    const auto t0 = now();
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!engine.DecodeStep(rows_in[i], nullptr, &error)) {
        return fail();
      }
    }
    const double steps_ms =
        std::chrono::duration<double, std::milli>(now() - t0).count();
    if (!engine.Rollback(n)) {
      error = "rollback";
      return fail();
    }
    const auto gb = [](std::uint64_t bytes) {
      return static_cast<double>(bytes) / 1.0e9;
    };
    const auto gbps = [&](std::uint64_t bytes, float ms) {
      return ms > 0.0F ? gb(bytes) / (static_cast<double>(ms) / 1000.0) : 0.0;
    };
    std::printf(
        "VERIFY-REPORT ctx %u N %u: verify %.3f ms, steps %.3f ms, shared "
        "%.3f ms %.4f GB %.1f GB/s, experts %.3f ms %.4f GB %.1f GB/s "
        "distinct %u, head %.3f ms %.4f GB %.1f GB/s, kv %.3f ms %.4f GB "
        "%.1f GB/s\n",
        ctx, n, static_cast<double>(st.total_ms), steps_ms,
        static_cast<double>(st.shared_ms), gb(st.shared_bytes),
        gbps(st.shared_bytes, st.shared_ms), static_cast<double>(st.experts_ms),
        gb(st.experts_bytes), gbps(st.experts_bytes, st.experts_ms),
        st.distinct_experts, static_cast<double>(st.head_ms), gb(st.head_bytes),
        gbps(st.head_bytes, st.head_ms), static_cast<double>(st.kv_ms),
        gb(st.kv_bytes), gbps(st.kv_bytes, st.kv_ms));
  }
  engine.SetVerifyStats(false);
  if (!engine.RestoreSnapshot(snap, &error)) {
    return fail();
  }
  return 0;
}

/// Drafted against plain decoding per context, on ids repeated to the
/// context length like --bench: the view check, then per context the
/// prompt pass and 4 warm-up steps, a snapshot of that start state, and
/// DraftCompare over `steps` tokens.
int DraftBench(const std::string& model, const std::string& ids_path,
               const std::string& drafter_path,
               const std::vector<std::uint32_t>& contexts,
               const std::vector<std::uint32_t>& depths, std::uint32_t steps,
               const std::string& head_spec) {
  if (drafter_path.empty()) {
    std::printf("RESULT draft-bench: --drafter FILE is required\n");
    return 1;
  }
  std::vector<std::vector<std::int32_t>> heads;
  if (!HeadLists(head_spec, &heads)) {
    std::printf("RESULT draft-bench: shortlist\n");
    return 1;
  }
  std::vector<std::int32_t> base;
  {
    File f = Open(ids_path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      base.push_back(v);
    }
  }
  std::uint32_t longest = 0;
  for (const auto c : contexts) {
    longest = std::max(longest, c);
  }
  if (base.size() < 2 || longest < 2 || contexts.empty() || depths.empty() ||
      steps == 0) {
    std::printf("RESULT draft-bench: arguments\n");
    return 1;
  }
  std::vector<std::int32_t> ids;
  while (ids.size() < longest) {
    ids.insert(ids.end(), base.begin(), base.end());
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = longest + steps + 8;
  auto engine = g4::Engine::Load(model, opt, &error);
  std::unique_ptr<g4::MtpGpu> drafter;
  if (engine) {
    drafter = g4::MtpGpu::Load(drafter_path, opt.max_context, &error);
  }
  if (!engine || !drafter) {
    std::printf("RESULT draft-bench: load: %s\n", error.c_str());
    return 1;
  }
  drafter->SetDraftFallback(g_draft_fallback);
  if (!ArmHead(*drafter, heads.front(), &error)) {
    std::printf("RESULT draft-bench: %s\n", error.c_str());
    return 1;
  }
  int failed = 0;
  const std::uint32_t vn =
      std::min<std::uint32_t>(128, static_cast<std::uint32_t>(ids.size()));
  failed += DraftViewCheck(*engine, *drafter, ids, vn) ? 0 : 1;
  const std::size_t V = engine->config().vocab_size;
  std::vector<float> logits(V);
  for (const auto ctx : contexts) {
    engine->Reset();
    if (!engine->Prefill(ids.data(), ctx, logits.data(), &error)) {
      std::printf("RESULT draft-bench: prompt pass %u: %s\n", ctx,
                  error.c_str());
      return 1;
    }
    const auto first = static_cast<std::int32_t>(Argmax(logits.data(), V));
    std::vector<std::int32_t> warm(4);
    std::vector<std::uint8_t> snap;
    if (!engine->Generate(first, 4, warm.data(), &error) ||
        !engine->SaveSnapshot(snap, &error)) {
      std::printf("RESULT draft-bench: warm-up: %s\n", error.c_str());
      return 1;
    }
    const int r =
        DraftCompare(*engine, *drafter, snap, warm.back(), steps, depths,
                     "DRAFT-BENCH ctx " + std::to_string(ctx), nullptr);
    if (r < 0) {
      return 1;
    }
    failed += r;
    if (VerifyReport(*engine, snap, ids, ctx) != 0) {
      return 1;
    }
  }
  std::printf("RESULT draft-bench: %s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

/// The prompt ids of one raw ids file (int32 LE, the whole file).
bool ReadRawIds(const std::string& path, std::vector<std::int32_t>* ids) {
  File f = Open(path, "rb");
  if (!f) {
    return false;
  }
  std::int32_t v = 0;
  while (std::fread(&v, sizeof(v), 1, f.get()) == 1) {
    ids->push_back(v);
  }
  return !ids->empty();
}

double Median(std::vector<double> rates) {
  if (rates.empty()) {
    return 0.0;
  }
  std::sort(rates.begin(), rates.end());
  const std::size_t n = rates.size();
  if (n % 2 == 1) {
    return rates[n / 2];
  }
  return 0.5 * (rates[n / 2 - 1] + rates[n / 2]);
}

/// Drafted against plain decoding per prompt: `raw_ids` reads each file as
/// bare int32 prompt ids (--draft-ids), else as a --teacher record
/// (--draft-prompts). Same view check, warm-up, snapshot and DraftCompare.
int DraftPrompts(const std::string& model,
                 const std::vector<std::string>& paths,
                 const std::string& drafter_path,
                 const std::vector<std::uint32_t>& depths, std::uint32_t tokens,
                 const std::string& head_spec, bool raw_ids) {
  if (drafter_path.empty()) {
    std::printf("RESULT draft-prompts: --drafter FILE is required\n");
    return 1;
  }
  std::vector<std::vector<std::int32_t>> heads;
  if (!HeadLists(head_spec, &heads)) {
    std::printf("RESULT draft-prompts: shortlist\n");
    return 1;
  }
  std::vector<std::vector<std::int32_t>> prompts(paths.size());
  std::uint32_t longest = 0;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    const bool read = raw_ids ? ReadRawIds(paths[i], &prompts[i])
                              : ReadPromptIds(paths[i], &prompts[i]);
    if (!read || prompts[i].size() < 2) {
      std::printf("RESULT draft-prompts: cannot read %s\n", paths[i].c_str());
      return 1;
    }
    longest = std::max(longest, static_cast<std::uint32_t>(prompts[i].size()));
  }
  if (paths.empty() || depths.empty() || tokens == 0) {
    std::printf("RESULT draft-prompts: arguments\n");
    return 1;
  }
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = longest + tokens + 8;
  auto engine = g4::Engine::Load(model, opt, &error);
  std::unique_ptr<g4::MtpGpu> drafter;
  if (engine) {
    drafter = g4::MtpGpu::Load(drafter_path, opt.max_context, &error);
  }
  if (!engine || !drafter) {
    std::printf("RESULT draft-prompts: load: %s\n", error.c_str());
    return 1;
  }
  drafter->SetDraftFallback(g_draft_fallback);
  if (!ArmHead(*drafter, heads.front(), &error)) {
    std::printf("RESULT draft-prompts: %s\n", error.c_str());
    return 1;
  }
  int failed = 0;
  const std::uint32_t vn = std::min<std::uint32_t>(
      128, static_cast<std::uint32_t>(prompts[0].size()));
  failed += DraftViewCheck(*engine, *drafter, prompts[0], vn) ? 0 : 1;
  const std::size_t V = engine->config().vocab_size;
  std::vector<float> logits(V);
  for (std::size_t h = 0; h < heads.size(); ++h) {
    if (h > 0 && !ArmHead(*drafter, heads[h], &error)) {
      std::printf("RESULT draft-prompts: %s\n", error.c_str());
      return 1;
    }
    std::vector<double> depth3;
    for (std::size_t i = 0; i < paths.size(); ++i) {
      engine->Reset();
      if (!engine->Prefill(prompts[i].data(), prompts[i].size(), logits.data(),
                           &error)) {
        std::printf("RESULT draft-prompts: prompt pass %s: %s\n",
                    paths[i].c_str(), error.c_str());
        return 1;
      }
      const auto first = static_cast<std::int32_t>(Argmax(logits.data(), V));
      std::vector<std::int32_t> warm(4);
      std::vector<std::uint8_t> snap;
      if (!engine->Generate(first, 4, warm.data(), &error) ||
          !engine->SaveSnapshot(snap, &error)) {
        std::printf("RESULT draft-prompts: warm-up: %s\n", error.c_str());
        return 1;
      }
      const std::string name = paths[i].substr(paths[i].find_last_of('/') + 1);
      std::map<std::uint32_t, double> rates;
      const int r = DraftCompare(
          *engine, *drafter, snap, warm.back(), tokens, depths,
          "DRAFT-PROMPT " + name + " len " + std::to_string(prompts[i].size()),
          &rates);
      if (r < 0) {
        return 1;
      }
      failed += r;
      const auto it = rates.find(3);
      if (it != rates.end()) {
        depth3.push_back(it->second);
      }
    }
    if (depth3.size() == paths.size() && !depth3.empty()) {
      std::printf("POOLED depth 3: %.2f tok/s\n", Harmonic(depth3));
      std::printf("MEDIAN depth 3: %.2f tok/s\n", Median(depth3));
      std::fflush(stdout);
    }
  }
  std::printf("RESULT draft-prompts: %s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

/// Drafted output against plain with the built-in list held in each mode.
int DraftForceModes(const std::string& model, const std::string& ids_path,
                    const std::string& drafter_path, std::uint32_t steps) {
  if (drafter_path.empty() || steps == 0) {
    std::printf("RESULT draft-modes: arguments\n");
    return 1;
  }
  std::vector<std::int32_t> base;
  if (!ReadRawIds(ids_path, &base) || base.size() < 2) {
    std::printf("RESULT draft-modes: cannot read %s\n", ids_path.c_str());
    return 1;
  }
  constexpr std::uint32_t kPrompt = 128;
  std::vector<std::int32_t> ids;
  while (ids.size() < kPrompt) {
    ids.insert(ids.end(), base.begin(), base.end());
  }
  ids.resize(kPrompt);
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = kPrompt + steps + 8;
  auto engine = g4::Engine::Load(model, opt, &error);
  std::unique_ptr<g4::MtpGpu> drafter;
  if (engine) {
    drafter = g4::MtpGpu::Load(drafter_path, opt.max_context, &error);
  }
  if (!engine || !drafter) {
    std::printf("RESULT draft-modes: load: %s\n", error.c_str());
    return 1;
  }
  drafter->SetDraftFallback(true);
  std::vector<std::vector<std::int32_t>> heads;
  if (!HeadLists("", &heads) || !ArmHead(*drafter, heads.front(), &error)) {
    std::printf("RESULT draft-modes: %s\n",
                error.empty() ? "shortlist" : error.c_str());
    return 1;
  }
  const std::size_t vocab = engine->config().vocab_size;
  std::vector<float> logits(vocab);
  engine->Reset();
  drafter->ResetDraftMode();
  if (!engine->Prefill(ids.data(), ids.size(), logits.data(), &error)) {
    std::printf("RESULT draft-modes: prompt: %s\n", error.c_str());
    return 1;
  }
  const auto first = static_cast<std::int32_t>(Argmax(logits.data(), vocab));
  std::vector<std::int32_t> warm(4);
  std::vector<std::uint8_t> snap;
  if (!engine->Generate(first, 4, warm.data(), &error) ||
      !engine->SaveSnapshot(snap, &error)) {
    std::printf("RESULT draft-modes: warm-up: %s\n", error.c_str());
    return 1;
  }
  const int differ =
      DraftCompare(*engine, *drafter, snap, warm.back(), steps,
                   std::vector<std::uint32_t>{3}, "DRAFT-MODES", nullptr, true);
  if (differ < 0) {
    return 1;
  }
  std::printf("RESULT draft-modes: %s\n", differ == 0 ? "PASS" : "FAIL");
  return differ == 0 ? 0 : 1;
}

/// The N-row verify entry against single decode steps: at each start P0,
/// P0 steps, then Verify of N = 1..16 rows (logits to the host) against N
/// DecodeSteps over the same ids from the same state: every row bit-identical
/// (memcmp) and argmax equal; then Rollback(N) restores the state (the next
/// verify still matches).
int VerifyCheck(const std::string& model, const std::string& ids_path,
                const std::vector<std::uint32_t>& starts) {
  std::vector<std::int32_t> ids = CheckIds(model, ids_path);
  std::uint32_t longest = 0;
  for (const auto p : starts) {
    longest = std::max(longest, p + 16);
  }
  if (starts.empty() || ids.size() < longest) {
    std::printf("RESULT verify: %zu ids, need %u\n", ids.size(), longest);
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(longest, 1024);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT verify: load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = engine->config().vocab_size;
  int failed = 0;
  std::size_t two_stage_rows = 0;
  std::size_t two_stage_steps = 0;
  std::size_t undecided_rows = 0;
  for (const auto p0 : starts) {
    engine->Reset();
    for (std::uint32_t r = 0; r < p0; ++r) {
      if (!engine->DecodeStep(ids[r], nullptr, &error)) {
        std::printf("RESULT verify: step: %s\n", error.c_str());
        return 1;
      }
    }
    for (const std::uint32_t n : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 12U, 16U}) {
      std::vector<float> vl(n * V), sl(n * V), row(V);
      std::vector<std::int32_t> am(n);
      const bool v1 =
          engine->Verify(ids.data() + p0, n, am.data(), vl.data(), &error) &&
          engine->Rollback(n);
      std::vector<std::int32_t> am2(n);
      bool v2 =
          v1 && engine->Verify(ids.data() + p0, n, am2.data(), nullptr, &error);
      // A pass without a logits buffer still hands out each row on request.
      for (std::uint32_t i = 0; v2 && i < n; ++i) {
        v2 =
            engine->CopyVerifyLogits(i, row.data(), &error) &&
            std::memcmp(row.data(), vl.data() + static_cast<std::size_t>(i) * V,
                        V * sizeof(float)) == 0;
      }
      v2 =
          v2 && !engine->CopyVerifyLogits(n, row.data()) && engine->Rollback(n);
      bool ok = v1 && v2 && am == am2;
      for (std::uint32_t i = 0; ok && i < n; ++i) {
        if (!engine->DecodeStep(ids[p0 + i], row.data(), &error)) {
          ok = false;
          break;
        }
        std::memcpy(sl.data() + static_cast<std::size_t>(i) * V, row.data(),
                    V * sizeof(float));
        ok = ok && am[i] == static_cast<std::int32_t>(Argmax(row.data(), V));
      }
      const bool bits = ok && std::memcmp(vl.data(), sl.data(),
                                          vl.size() * sizeof(float)) == 0;
      std::printf(
          "VERIFY P0 %u N %u: rows bit-identical to single steps %s, "
          "argmax equal %s, rollback + re-verify equal %s\n",
          p0, n, bits ? "yes" : "NO", ok ? "yes" : "NO",
          (v2 && am == am2) ? "yes" : "NO");
      failed += bits ? 0 : 1;
      // The two-stage head (SUPERROC_G4_SPLIT_HEAD): the same argmax, the
      // tokens near the best one with the whole row's values, and the whole
      // row on request, in a check pass and in single steps.
      // With a floor below every token nothing can be decided: the engine has
      // to say so and answer from the whole head.
      // 9 to 12 below the best lie, for some rows, more tokens than a kept row
      // holds, yet too few to leave the pass undecided: the engine has to give
      // the whole row.
      for (const float slack : {0.0F, 7.5F, 9.0F, 10.5F, 12.0F, 1000.0F}) {
        const bool hopeless = slack > 100.0F;
        if (!engine->HasTwoStageHead() || !bits) {
          break;
        }
        std::vector<superroc::sampling::PartialLogitRow> kept;
        std::vector<std::int32_t> am3(n);
        bool two = engine->Rollback(n) &&
                   engine->Verify(ids.data() + p0, n, am3.data(), nullptr,
                                  &error, slack, &kept) &&
                   am3 == am;
        const std::size_t whole = kept.size() == n ? 0 : n;
        for (std::uint32_t i = 0; two && i < n; ++i) {
          const float* want = vl.data() + static_cast<std::size_t>(i) * V;
          two = (whole != 0 ||
                 superroc::testing::KeptMatches(kept[i], {want, V})) &&
                engine->CopyVerifyLogits(i, row.data(), &error) &&
                std::memcmp(row.data(), want, V * sizeof(float)) == 0;
        }
        two = two && (!hopeless || whole == n) && engine->Rollback(n);
        std::size_t listed = 0;
        for (std::uint32_t i = 0; two && i < n; ++i) {
          const float* want = vl.data() + static_cast<std::size_t>(i) * V;
          superroc::sampling::PartialLogitRow one;
          two =
              engine->DecodeStep(ids[p0 + i], row.data(), &error, slack, &one);
          two = two && !(hopeless && one.complete);
          if (one.complete) {
            listed += one.ids.size();
            ++two_stage_steps;
            two = two && superroc::testing::KeptMatches(one, {want, V}) &&
                  engine->StepLogits(row.data(), &error);
          }
          two = two && std::memcmp(row.data(), want, V * sizeof(float)) == 0;
        }
        std::printf(
            "VERIFY P0 %u N %u: two-stage head, floor %.1f below the best: "
            "equal %s, %.1f tokens a row, %zu rows left to the whole head\n",
            p0, n, slack, two ? "yes" : "NO", static_cast<double>(listed) / n,
            whole);
        failed += two ? 0 : 1;
        two_stage_rows += n - whole;
        undecided_rows += hopeless ? 0 : whole;
      }
      // Back to P0 for the next row count.
      if (engine->Position() < p0 ||
          !engine->Rollback(engine->Position() - p0)) {
        std::printf("RESULT verify: rollback to %u failed\n", p0);
        return 1;
      }
    }
  }
  // A head that leaves every pass to the whole one would pass all of that.
  failed +=
      engine->HasTwoStageHead() && (two_stage_rows == 0 || two_stage_steps == 0)
          ? 1
          : 0;
  std::printf(
      "RESULT verify: %zu starts x N 1..16, %d failed; two-stage head: %zu "
      "rows and %zu steps decided, %zu rows undecided\n",
      starts.size(), failed, two_stage_rows, two_stage_steps, undecided_rows);
  return failed == 0 ? 0 : 1;
}

/// Finding 1.1: Generate must refuse a count whose position + count bound
/// wraps in 32 bits. Runs last: on unfixed code the wrapped call does not
/// return, so this waits on a deadline and leaves the bounded worker to die
/// with the process.
int StateCheckGenerateRejectsWrappedCount(g4::Engine& engine) {
  std::string error;
  engine.Reset();
  for (std::uint32_t r = 0; r < 10; ++r) {
    if (!engine.DecodeStep(2, nullptr, &error)) {
      std::printf("STATE-CHECK generate-wrap: setup step %u (%s): FAIL\n", r,
                  error.c_str());
      return 1;
    }
  }
  if (engine.Position() != 10) {
    std::printf("STATE-CHECK generate-wrap: position %u, want 10: FAIL\n",
                engine.Position());
    return 1;
  }
  // 10 + 4294967286 wraps to 0 in 32 bits; the bound must still refuse it.
  constexpr std::uint32_t kWrappedCount = 4294967286u;
  static std::vector<std::int32_t> out(1 << 20);
  std::atomic<bool> done{false};
  std::atomic<bool> accepted{false};
  std::thread worker([&] {
    accepted = engine.Generate(2, kWrappedCount, out.data(), nullptr);
    done = true;
  });
  worker.detach();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!done.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (!done.load()) {
    std::printf(
        "STATE-CHECK generate-wrap: Generate did not refuse a wrapped count "
        "within 30 s: FAIL\n");
    std::printf(
        "RESULT state-checks: incomplete (generate-wrap did not "
        "return)\n");
    // The worker is still inside the wrapped call (it never returns on
    // unfixed code): a normal return would destroy the engine under it.
    // The FAIL is already printed above, so leave immediately.
    std::_Exit(1);
  }
  if (accepted.load()) {
    std::printf("STATE-CHECK generate-wrap: wrapped count accepted: FAIL\n");
    return 1;
  }
  std::printf("STATE-CHECK generate-wrap: wrapped count refused: PASS\n");
  return 0;
}

/// Finding 2.1: VerifyHidden rows must not survive Reset, a failed Verify or
/// RestoreSnapshot.
int StateCheckVerifyHiddenInvalidAfterReset(
    g4::Engine& engine, const std::vector<std::int32_t>& ids) {
  std::string error;
  std::int32_t am[4] = {0};
  engine.Reset();
  if (!engine.Verify(ids.data(), 4, am, nullptr, &error)) {
    std::printf("STATE-CHECK verify-hidden: setup verify (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  if (engine.VerifyHidden(0) == nullptr) {
    std::printf("STATE-CHECK verify-hidden: setup verify left no row: FAIL\n");
    return 1;
  }
  int bad = 0;
  std::printf("STATE-CHECK verify-hidden: setup verify returned, hidden %s\n",
              engine.VerifyHidden(0) == nullptr ? "null" : "ready");
  std::fflush(stdout);
  engine.Reset();
  if (engine.VerifyHidden(0) != nullptr) {
    std::printf("STATE-CHECK verify-hidden: row survives Reset: FAIL\n");
    bad = 1;
  } else {
    std::printf("STATE-CHECK verify-hidden: row cleared by Reset: PASS\n");
  }
  if (!engine.Verify(ids.data(), 4, am, nullptr, &error)) {
    std::printf("STATE-CHECK verify-hidden: second verify (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  std::int32_t bad_ids[4] = {-1, -1, -1, -1};
  if (engine.Verify(bad_ids, 4, am, nullptr, nullptr)) {
    std::printf("STATE-CHECK verify-hidden: bad-token verify accepted: FAIL\n");
    bad = 1;
  } else if (engine.VerifyHidden(0) != nullptr) {
    std::printf(
        "STATE-CHECK verify-hidden: row survives failed Verify: FAIL\n");
    bad = 1;
  } else {
    std::printf(
        "STATE-CHECK verify-hidden: row cleared by failed Verify: PASS\n");
  }
  if (!engine.Verify(ids.data(), 4, am, nullptr, &error)) {
    std::printf("STATE-CHECK verify-hidden: third verify (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  // The prompt's last row: there behind a prompt pass and a copy of the state,
  // gone behind every step.
  engine.Reset();
  std::vector<float> row_logits(engine.config().vocab_size);
  std::vector<std::uint8_t> behind;
  const bool passed =
      engine.Prefill(ids.data(), 4, row_logits.data(), &error) &&
      engine.PromptHidden() != nullptr && engine.SaveSnapshot(behind, &error) &&
      engine.PromptHidden() != nullptr &&
      engine.Verify(ids.data(), 1, am, nullptr, &error) &&
      engine.PromptHidden() == nullptr &&
      engine.RestoreSnapshot(behind, &error) &&
      engine.PromptHidden() == nullptr;
  std::printf("STATE-CHECK verify-hidden: the prompt's last row: %s\n",
              passed ? "PASS" : "FAIL");
  bad += passed ? 0 : 1;
  engine.Reset();
  if (!engine.Verify(ids.data(), 4, am, nullptr, &error)) {
    return 1;
  }
  std::vector<std::uint8_t> snap;
  if (!engine.SaveSnapshot(snap, &error)) {
    std::printf("STATE-CHECK verify-hidden: snapshot (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  if (!engine.RestoreSnapshot(snap, &error)) {
    std::printf("STATE-CHECK verify-hidden: restore (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  if (engine.VerifyHidden(0) != nullptr) {
    std::printf(
        "STATE-CHECK verify-hidden: row survives RestoreSnapshot: FAIL\n");
    bad = 1;
  } else {
    std::printf(
        "STATE-CHECK verify-hidden: row cleared by RestoreSnapshot: PASS\n");
  }
  return bad;
}

/// Findings 2.2/2.4: restoring a snapshot whose header geometry differs from
/// the engine's must be refused.
int StateCheckSnapshotGeometryRefused(g4::Engine& engine,
                                      const std::vector<std::int32_t>& ids) {
  std::string error;
  engine.Reset();
  constexpr std::uint32_t kP0 = 32;
  for (std::uint32_t r = 0; r < kP0; ++r) {
    if (!engine.DecodeStep(ids[r], nullptr, &error)) {
      std::printf("STATE-CHECK snapshot-geometry: setup step %u (%s): FAIL\n",
                  r, error.c_str());
      return 1;
    }
  }
  std::vector<std::uint8_t> snap;
  if (!engine.SaveSnapshot(snap, &error)) {
    std::printf("STATE-CHECK snapshot-geometry: snapshot (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  engine.Reset();
  if (!engine.RestoreSnapshot(snap, &error) || engine.Position() != kP0) {
    std::printf("STATE-CHECK snapshot-geometry: clean restore (%s): FAIL\n",
                error.c_str());
    return 1;
  }
  int bad = 0;
  const auto forged = [&](std::size_t off, std::uint8_t mask,
                          const char* what) {
    if (snap.size() <= off) {
      std::printf("STATE-CHECK snapshot-geometry: snapshot too short: FAIL\n");
      bad = 1;
      return;
    }
    std::vector<std::uint8_t> f = snap;
    f[off] ^= mask;
    engine.Reset();
    if (engine.RestoreSnapshot(f, nullptr)) {
      std::printf("STATE-CHECK snapshot-geometry: forged %s accepted: FAIL\n",
                  what);
      bad = 1;
    } else {
      std::printf("STATE-CHECK snapshot-geometry: forged %s refused: PASS\n",
                  what);
    }
  };
  forged(12, 0xFF, "ring_rows");
  forged(24, 0x01, "geometry tail");
  {
    const auto old_layout_refused = [&](std::uint32_t old_layout) {
      std::vector<std::uint8_t> f = snap;
      std::memcpy(f.data() + 4, &old_layout, sizeof(old_layout));
      engine.Reset();
      std::string why;
      if (engine.RestoreSnapshot(f, &why)) {
        std::printf(
            "STATE-CHECK snapshot-geometry: old layout version %u accepted: "
            "FAIL\n",
            old_layout);
        bad = 1;
      } else if (why.find("layout " + std::to_string(old_layout)) ==
                 std::string::npos) {
        std::printf(
            "STATE-CHECK snapshot-geometry: old layout %u refused without "
            "the layout-%u message (%s): FAIL\n",
            old_layout, old_layout, why.c_str());
        bad = 1;
      } else {
        std::printf(
            "STATE-CHECK snapshot-geometry: old layout version %u refused "
            "(%s): PASS\n",
            old_layout, why.c_str());
      }
    };
    old_layout_refused(1);
    old_layout_refused(2);
  }
  return bad;
}

/// Finding 3.4: a quantized row whose width is not block aligned must fail
/// at bind with a clear message. The crafted ref drives the same gate
/// Binder::Get applies; the reader already rejects such files earlier.
int StateCheckBindRejectsMisalignedQuantRow() {
  using superroc::models::gemma4::RowAlignmentErrorOf;
  using superroc::models::gemma4::TensorRef;
  int bad = 0;
  TensorRef ref;
  ref.type = superroc::core::GgmlType::kQ6_K;
  ref.cols = 2880;  // not a multiple of the 256-element block
  ref.rows = 8;
  ref.name = "token_embd.weight";
  const std::string err = RowAlignmentErrorOf(ref);
  if (err.empty() || err.find("block aligned") == std::string::npos) {
    std::printf("STATE-CHECK bind-align: misaligned Q6_K row accepted: FAIL\n");
    bad = 1;
  } else {
    std::printf(
        "STATE-CHECK bind-align: misaligned Q6_K row refused (%s): PASS\n",
        err.c_str());
  }
  TensorRef aligned;
  aligned.type = superroc::core::GgmlType::kQ6_K;
  aligned.cols = 2816;  // a multiple of 256
  aligned.name = "token_embd.weight";
  if (!RowAlignmentErrorOf(aligned).empty()) {
    std::printf("STATE-CHECK bind-align: aligned Q6_K row refused: FAIL\n");
    bad = 1;
  } else {
    std::printf("STATE-CHECK bind-align: aligned Q6_K row accepted: PASS\n");
  }
  return bad;
}

int StateChecks(const std::string& model, const std::string& ids_path) {
  std::vector<std::int32_t> ids = CheckIds(model, ids_path);
  if (ids.size() < 64) {
    std::printf("RESULT state-checks: %zu ids, need 64\n", ids.size());
    return 1;
  }
  ids[0] = 2;
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = 8192;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT state-checks: load: %s\n", error.c_str());
    return 1;
  }
  std::printf("STATE-CHECK loaded: position %u\n", engine->Position());
  std::fflush(stdout);
  // Unbuffered from here: on unfixed code the wrapped Generate call never
  // returns and the process dies by _Exit/kill/abort, so every line must
  // survive without normal exit flushing.
  setvbuf(stdout, nullptr, _IONBF, 0);
  int failed = 0;
  failed += StateCheckVerifyHiddenInvalidAfterReset(*engine, ids);
  failed += StateCheckSnapshotGeometryRefused(*engine, ids);
  failed += StateCheckBindRejectsMisalignedQuantRow();
  failed += StateCheckGenerateRejectsWrappedCount(*engine);
  std::printf("RESULT state-checks: %d failed\n", failed);
  return failed == 0 ? 0 : 1;
}

/// Writes the final-norm hidden rows (float32, hidden each) of decode steps
/// over the ids of each file in `ids_list` (comma-separated, up to `rows`
/// rows per file, BOS first) to `out`: the input of a head design study.
int DumpHidden(const std::string& model, const std::string& ids_list,
               std::uint32_t rows, const std::string& out) {
  std::string error;
  g4::EngineOptions opt;
  opt.max_context = std::max<std::uint32_t>(rows, 1024);
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("RESULT dump: load: %s\n", error.c_str());
    return 1;
  }
  File o = Open(out, "wb");
  if (!o) {
    std::printf("RESULT dump: cannot write %s\n", out.c_str());
    return 1;
  }
  const std::size_t H = engine->config().hidden_size;
  std::vector<float> row(H);
  std::size_t written = 0;
  std::istringstream list(ids_list);
  std::string path;
  while (std::getline(list, path, ',')) {
    std::vector<std::int32_t> ids;
    File f = Open(path, "rb");
    std::int32_t v = 0;
    while (f && std::fread(&v, sizeof(v), 1, f.get()) == 1 &&
           ids.size() < rows) {
      ids.push_back(v);
    }
    if (ids.empty()) {
      continue;
    }
    ids[0] = 2;
    engine->Reset();
    for (const auto id : ids) {
      if (!engine->DecodeStep(id, nullptr, &error) ||
          !engine->CopyFinalNormRow(row.data(), &error)) {
        std::printf("RESULT dump: %s\n", error.c_str());
        return 1;
      }
      std::fwrite(row.data(), sizeof(float), H, o.get());
      ++written;
    }
  }
  std::printf("RESULT dump: %zu rows x %zu floats to %s\n", written, H,
              out.c_str());
  return written > 0 ? 0 : 1;
}

}  // namespace

namespace {

struct Rng64 {
  std::uint64_t s;
  std::uint64_t Next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Small() {
    return static_cast<float>(static_cast<int>(Next() & 1023U) - 512) / 4096.0F;
  }
};

struct DevMem {
  void* p{nullptr};
  explicit DevMem(std::size_t bytes) {
    if (hipMalloc(&p, std::max<std::size_t>(bytes, 1)) != hipSuccess) {
      p = nullptr;
    }
  }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
};

int Fp4Bytes(int qtype) {
  return qtype == 101 ? 17 : 18;
}

std::size_t Fp4RowBytes(int qtype, int k) {
  return static_cast<std::size_t>(k / 32) *
         static_cast<std::size_t>(Fp4Bytes(qtype));
}

void FillFp4(std::vector<std::uint8_t>& bytes, int qtype, int rows, int k,
             std::uint64_t seed) {
  const int tsz = Fp4Bytes(qtype);
  bytes.assign(static_cast<std::size_t>(rows) * Fp4RowBytes(qtype, k), 0);
  Rng64 rng{seed};
  static const std::uint8_t kUe[4] = {0x08, 0x10, 0x14, 0x18};
  const std::size_t nblk = bytes.size() / static_cast<std::size_t>(tsz);
  for (std::size_t b = 0; b < nblk; ++b) {
    std::uint8_t* blk = bytes.data() + b * static_cast<std::size_t>(tsz);
    const std::uint64_t r = rng.Next();
    for (int i = 0; i < 16; ++i) {
      blk[i] = static_cast<std::uint8_t>(rng.Next() & 0xFFU);
    }
    blk[16] = kUe[r & 3U];
    if (tsz == 18) {
      blk[17] = kUe[(r >> 2) & 3U];
    }
  }
}

bool Put(const void* d, const void* h, std::size_t bytes) {
  return hipMemcpy(const_cast<void*>(d), h, bytes, hipMemcpyHostToDevice) ==
         hipSuccess;
}

bool Get(void* h, const void* d, std::size_t bytes, hipStream_t stream) {
  return hipMemcpyAsync(h, d, bytes, hipMemcpyDeviceToHost, stream) ==
             hipSuccess &&
         hipStreamSynchronize(stream) == hipSuccess;
}

bool ReportBits(const char* name, const std::vector<float>& a,
                const std::vector<float>& b) {
  std::size_t ndiff = 0;
  double max_abs = 0.0;
  const bool len = a.size() == b.size();
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t ia = 0;
    std::uint32_t ib = 0;
    std::memcpy(&ia, &a[i], sizeof(ia));
    std::memcpy(&ib, &b[i], sizeof(ib));
    if (ia != ib) {
      ++ndiff;
      const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
      if (d > max_abs) {
        max_abs = d;
      }
    }
  }
  const bool same = len && ndiff == 0;
  std::printf("%s bits %s ndiff %zu max_abs %.3e\n", name,
              same ? "identical" : "DIFFER", ndiff, max_abs);
  return same;
}

template<typename F>
double TimeUs(hipStream_t stream, int warm, int reps, F&& fn) {
  for (int i = 0; i < warm; ++i) {
    fn();
  }
  (void)hipStreamSynchronize(stream);
  hipEvent_t a = nullptr;
  hipEvent_t b = nullptr;
  if (hipEventCreate(&a) != hipSuccess || hipEventCreate(&b) != hipSuccess) {
    return -1.0;
  }
  (void)hipEventRecord(a, stream);
  for (int i = 0; i < reps; ++i) {
    fn();
  }
  (void)hipEventRecord(b, stream);
  if (hipEventSynchronize(b) != hipSuccess) {
    (void)hipEventDestroy(a);
    (void)hipEventDestroy(b);
    return -1.0;
  }
  float ms = 0.0F;
  const hipError_t st = hipEventElapsedTime(&ms, a, b);
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  if (st != hipSuccess || !(ms >= 0.0F) || reps <= 0) {
    return -1.0;
  }
  return static_cast<double>(ms) * 1000.0 / static_cast<double>(reps);
}

superroc::core::GgmlType AsGgml(int qtype) {
  return qtype == 101 ? superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST
                      : superroc::core::GgmlType::kQ4_0_ROCMFP4;
}

g4::Gemma4WeightType AsG4(int qtype) {
  return qtype == 101 ? g4::Gemma4WeightType::kQ4_0Rocmfp4Fast
                      : g4::Gemma4WeightType::kQ4_0Rocmfp4;
}

/// Q, K and (when v_rows > 0) V from one quantisation, against one GEMV each.
int CheckQkv(hipStream_t stream, const char* name, int q_rows, int k_rows,
             int v_rows, int k) {
  const int qtype = 100;
  std::vector<std::uint8_t> wq, wk, wv;
  FillFp4(wq, qtype, q_rows, k, 11);
  FillFp4(wk, qtype, k_rows, k, 12);
  if (v_rows > 0) {
    FillFp4(wv, qtype, v_rows, k, 13);
  }
  Rng64 rng{21};
  std::vector<float> x(static_cast<std::size_t>(k));
  for (float& v : x) {
    v = rng.Small();
  }
  DevMem dq(wq.size()), dk(wk.size()), dv(wv.size());
  DevMem dx(x.size() * sizeof(float));
  DevMem sq(static_cast<std::size_t>(q_rows) * sizeof(float));
  DevMem sk(static_cast<std::size_t>(k_rows) * sizeof(float));
  DevMem sv(static_cast<std::size_t>(std::max(v_rows, 1)) * sizeof(float));
  DevMem gq(static_cast<std::size_t>(q_rows) * sizeof(float));
  DevMem gk(static_cast<std::size_t>(k_rows) * sizeof(float));
  DevMem gv(static_cast<std::size_t>(std::max(v_rows, 1)) * sizeof(float));
  if (dq.p == nullptr || dk.p == nullptr || dx.p == nullptr ||
      sq.p == nullptr || sk.p == nullptr || gq.p == nullptr ||
      gk.p == nullptr ||
      (v_rows > 0 && (dv.p == nullptr || sv.p == nullptr || gv.p == nullptr))) {
    std::printf("%s alloc failed\n", name);
    return 1;
  }
  if (!Put(dq.p, wq.data(), wq.size()) || !Put(dk.p, wk.data(), wk.size()) ||
      !Put(dx.p, x.data(), x.size() * sizeof(float)) ||
      (v_rows > 0 && !Put(dv.p, wv.data(), wv.size()))) {
    std::printf("%s upload failed\n", name);
    return 1;
  }
  const auto qt = AsGgml(qtype);
  constexpr int slot = SUPERROC_FP4_Q8_SLOT_ATTN_NORM;
  const auto slot_launch = [&] {
    return superroc::hip::PrepareRocmFp4Act(static_cast<float*>(dx.p),
                                            static_cast<std::size_t>(k), slot,
                                            stream) &&
           superroc::hip::TryLaunchRocmFp4GemvSlot(
               qt, dq.p, slot, static_cast<float*>(sq.p),
               static_cast<std::size_t>(q_rows), static_cast<std::size_t>(k),
               stream) &&
           superroc::hip::TryLaunchRocmFp4GemvSlot(
               qt, dk.p, slot, static_cast<float*>(sk.p),
               static_cast<std::size_t>(k_rows), static_cast<std::size_t>(k),
               stream) &&
           (v_rows == 0 || superroc::hip::TryLaunchRocmFp4GemvSlot(
                               qt, dv.p, slot, static_cast<float*>(sv.p),
                               static_cast<std::size_t>(v_rows),
                               static_cast<std::size_t>(k), stream));
  };
  const auto gemv_launch = [&] {
    superroc::hip::LaunchGEMV(
        dq.p, qt, static_cast<float*>(dx.p), static_cast<float*>(gq.p),
        static_cast<std::size_t>(q_rows), static_cast<std::size_t>(k), stream);
    superroc::hip::LaunchGEMV(
        dk.p, qt, static_cast<float*>(dx.p), static_cast<float*>(gk.p),
        static_cast<std::size_t>(k_rows), static_cast<std::size_t>(k), stream);
    if (v_rows > 0) {
      superroc::hip::LaunchGEMV(dv.p, qt, static_cast<float*>(dx.p),
                                static_cast<float*>(gv.p),
                                static_cast<std::size_t>(v_rows),
                                static_cast<std::size_t>(k), stream);
    }
  };
  if (!slot_launch()) {
    std::printf("%s slot launch refused\n", name);
    return 1;
  }
  gemv_launch();
  if (hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("%s sync failed\n", name);
    return 1;
  }
  std::vector<float> hq(static_cast<std::size_t>(q_rows));
  std::vector<float> hk(static_cast<std::size_t>(k_rows));
  std::vector<float> hv(static_cast<std::size_t>(std::max(v_rows, 0)));
  std::vector<float> fq(hq.size()), fk(hk.size()), fv(hv.size());
  if (!Get(hq.data(), sq.p, hq.size() * sizeof(float), stream) ||
      !Get(hk.data(), sk.p, hk.size() * sizeof(float), stream) ||
      !Get(fq.data(), gq.p, fq.size() * sizeof(float), stream) ||
      !Get(fk.data(), gk.p, fk.size() * sizeof(float), stream) ||
      (v_rows > 0 &&
       (!Get(hv.data(), sv.p, hv.size() * sizeof(float), stream) ||
        !Get(fv.data(), gv.p, fv.size() * sizeof(float), stream)))) {
    std::printf("%s copy failed\n", name);
    return 1;
  }
  const bool same_q = ReportBits((std::string(name) + " Q").c_str(), hq, fq);
  const bool same_k = ReportBits((std::string(name) + " K").c_str(), hk, fk);
  const bool same_v =
      v_rows == 0 || ReportBits((std::string(name) + " V").c_str(), hv, fv);
  const bool same = same_q && same_k && same_v;
  const double slot_us = TimeUs(stream, 5, 30, slot_launch);
  const double gemv_us = TimeUs(stream, 5, 30, gemv_launch);
  std::printf("%s slot_us %.2f gemv_us %.2f\n", name, slot_us, gemv_us);
  return same && slot_us >= 0.0 && gemv_us >= 0.0 ? 0 : 1;
}

int CheckDense(hipStream_t stream, int qtype, int rows) {
  constexpr int k = 2816;
  constexpr int n_ff = 2112;
  std::vector<std::uint8_t> wg, wu, wd;
  FillFp4(wg, qtype, n_ff, k, 31 + static_cast<std::uint64_t>(qtype));
  FillFp4(wu, qtype, n_ff, k, 32 + static_cast<std::uint64_t>(qtype));
  FillFp4(wd, qtype, k, n_ff, 33 + static_cast<std::uint64_t>(qtype));
  Rng64 rng{40 + static_cast<std::uint64_t>(qtype)};
  std::vector<float> x(static_cast<std::size_t>(rows) * k);
  for (float& v : x) {
    v = rng.Small();
  }
  DevMem dg(wg.size()), du(wu.size()), dd(wd.size());
  DevMem dx(x.size() * sizeof(float));
  DevMem y0(static_cast<std::size_t>(k) * sizeof(float));
  DevMem y1(static_cast<std::size_t>(k) * sizeof(float));
  if (dg.p == nullptr || du.p == nullptr || dd.p == nullptr ||
      dx.p == nullptr || y0.p == nullptr || y1.p == nullptr ||
      !Put(dg.p, wg.data(), wg.size()) || !Put(du.p, wu.data(), wu.size()) ||
      !Put(dd.p, wd.data(), wd.size()) ||
      !Put(dx.p, x.data(), x.size() * sizeof(float))) {
    std::printf("DENSE qtype %d alloc failed\n", qtype);
    return 1;
  }
  const auto run = [&](const char* which, float* y, const float* row) {
    if (setenv("GEMMA4_DENSE_PATH", which, 1) != 0) {
      return false;
    }
    return g4::Gemma4DenseGeluDecode(AsG4(qtype), dg.p, du.p, dd.p, row, k,
                                     n_ff, y, stream) == g4::Gemma4Status::kOk;
  };
  bool identical = true;
  std::size_t ndiff = 0;
  double max_abs = 0.0;
  std::vector<float> a(static_cast<std::size_t>(k));
  std::vector<float> b(static_cast<std::size_t>(k));
  for (int r = 0; r < rows; ++r) {
    const float* row =
        static_cast<float*>(dx.p) + static_cast<std::size_t>(r) * k;
    if (!run("expert", static_cast<float*>(y0.p), row) ||
        !run("gemv", static_cast<float*>(y1.p), row) ||
        !Get(a.data(), y0.p, a.size() * sizeof(float), stream) ||
        !Get(b.data(), y1.p, b.size() * sizeof(float), stream)) {
      std::printf("DENSE qtype %d launch failed\n", qtype);
      (void)unsetenv("GEMMA4_DENSE_PATH");
      return 1;
    }
    for (int i = 0; i < k; ++i) {
      std::uint32_t ia = 0;
      std::uint32_t ib = 0;
      std::memcpy(&ia, &a[static_cast<std::size_t>(i)], sizeof(ia));
      std::memcpy(&ib, &b[static_cast<std::size_t>(i)], sizeof(ib));
      if (ia != ib) {
        identical = false;
        ++ndiff;
        const double d =
            std::fabs(static_cast<double>(a[static_cast<std::size_t>(i)]) -
                      b[static_cast<std::size_t>(i)]);
        if (d > max_abs) {
          max_abs = d;
        }
      }
    }
  }
  std::printf("DENSE qtype %d rows %d bits %s ndiff %zu max_abs %.3e\n", qtype,
              rows, identical ? "identical" : "DIFFER", ndiff, max_abs);
  const float* row0 = static_cast<float*>(dx.p);
  (void)setenv("GEMMA4_DENSE_PATH", "expert", 1);
  const double expert_us = TimeUs(stream, 5, 30, [&] {
    (void)g4::Gemma4DenseGeluDecode(AsG4(qtype), dg.p, du.p, dd.p, row0, k,
                                    n_ff, static_cast<float*>(y0.p), stream);
  });
  (void)setenv("GEMMA4_DENSE_PATH", "gemv", 1);
  const double gemv_us = TimeUs(stream, 5, 30, [&] {
    (void)g4::Gemma4DenseGeluDecode(AsG4(qtype), dg.p, du.p, dd.p, row0, k,
                                    n_ff, static_cast<float*>(y1.p), stream);
  });
  (void)unsetenv("GEMMA4_DENSE_PATH");
  std::printf("DENSE qtype %d expert_us %.2f gemv_us %.2f\n", qtype, expert_us,
              gemv_us);
  return expert_us >= 0.0 && gemv_us >= 0.0 ? 0 : 1;
}

int CheckRouter(hipStream_t stream) {
  constexpr int k = 2816;
  constexpr int e = 128;
  Rng64 rng{70};
  std::vector<float> x(static_cast<std::size_t>(k));
  std::vector<float> gate(static_cast<std::size_t>(e) * k);
  for (float& v : x) {
    v = rng.Small();
  }
  for (float& v : gate) {
    v = rng.Small();
  }
  DevMem dx(x.size() * sizeof(float));
  DevMem dg(gate.size() * sizeof(float));
  DevMem y0(static_cast<std::size_t>(e) * sizeof(float));
  DevMem y1(static_cast<std::size_t>(e) * sizeof(float));
  if (dx.p == nullptr || dg.p == nullptr || y0.p == nullptr ||
      y1.p == nullptr || !Put(dx.p, x.data(), x.size() * sizeof(float)) ||
      !Put(dg.p, gate.data(), gate.size() * sizeof(float))) {
    std::printf("ROUTER alloc failed\n");
    return 1;
  }
  superroc::hip::LaunchGEMV(dg.p, superroc::core::GgmlType::kF32,
                            static_cast<float*>(dx.p),
                            static_cast<float*>(y0.p), e, k, stream);
  if (g4::Gemma4RouterLogitsRows(
          static_cast<float*>(dx.p), static_cast<float*>(dg.p), k, e, 1,
          static_cast<float*>(y1.p), stream) != g4::Gemma4Status::kOk) {
    std::printf("ROUTER gemm launch failed\n");
    return 1;
  }
  std::vector<float> a(static_cast<std::size_t>(e));
  std::vector<float> b(static_cast<std::size_t>(e));
  if (!Get(a.data(), y0.p, a.size() * sizeof(float), stream) ||
      !Get(b.data(), y1.p, b.size() * sizeof(float), stream)) {
    std::printf("ROUTER copy failed\n");
    return 1;
  }
  ReportBits("ROUTER", a, b);
  const double gemv_us = TimeUs(stream, 5, 30, [&] {
    superroc::hip::LaunchGEMV(dg.p, superroc::core::GgmlType::kF32,
                              static_cast<float*>(dx.p),
                              static_cast<float*>(y0.p), e, k, stream);
  });
  const double gemm_us = TimeUs(stream, 5, 30, [&] {
    (void)g4::Gemma4RouterLogitsRows(static_cast<float*>(dx.p),
                                     static_cast<float*>(dg.p), k, e, 1,
                                     static_cast<float*>(y1.p), stream);
  });
  std::printf("ROUTER gemv_us %.2f gemm_us %.2f\n", gemv_us, gemm_us);
  return gemv_us >= 0.0 && gemm_us >= 0.0 ? 0 : 1;
}

// The NPU's gate/up split against the full GPU product, with the
// stand-in library. Small shapes, same multiples as the real ones.
// Block output rel error under 3 %, GPU rest columns bit-equal.
int NpuGateUpCheck(hipStream_t stream) {
  constexpr std::size_t kRows = 1024;
  constexpr std::size_t kH = 512;
  constexpr std::size_t kF = 2048;
  constexpr std::size_t kUsed = 1024;
  constexpr std::size_t kRest = kF - kUsed;
  constexpr int kQtype = 101;
  namespace fp4w = ::superroc::models::qwen38_flash_next::rocm;
  namespace npu = ::superroc::npu;
  std::vector<std::uint8_t> wg, wu, wd;
  FillFp4(wg, kQtype, kF, kH, 91);
  FillFp4(wu, kQtype, kF, kH, 92);
  FillFp4(wd, kQtype, kH, kF, 93);
  Rng64 rng{94};
  std::vector<float> x(kRows * kH);
  for (float& v : x) {
    v = rng.Small();
  }
  DevMem dg(wg.size()), du(wu.size()), dd(wd.size());
  DevMem dx(x.size() * sizeof(float));
  DevMem dh(kRows * kH * sizeof(float));
  if (dg.p == nullptr || du.p == nullptr || dd.p == nullptr ||
      dx.p == nullptr || dh.p == nullptr || !Put(dg.p, wg.data(), wg.size()) ||
      !Put(du.p, wu.data(), wu.size()) || !Put(dd.p, wd.data(), wd.size()) ||
      !Put(dx.p, x.data(), x.size() * sizeof(float))) {
    std::printf("NPU-SPLIT alloc failed\n");
    return 1;
  }
  // F16 input once, reused by both paths.
  DevMem dxh(kRows * kH * sizeof(__half));
  if (dxh.p == nullptr) {
    std::printf("NPU-SPLIT alloc failed\n");
    return 1;
  }
  try {
    superroc::hip::LaunchFloatToFp16(static_cast<float*>(dx.p), dxh.p,
                                     kRows * kH, stream);
  } catch (const std::exception&) {
    std::printf("NPU-SPLIT cast failed\n");
    return 1;
  }
  // Full gate/up on the GPU.
  DevMem g0(kRows * kF * sizeof(float));
  DevMem u0(kRows * kF * sizeof(float));
  DevMem gr(kRows * kRest * sizeof(float));
  DevMem ur(kRows * kRest * sizeof(float));
  if (g0.p == nullptr || u0.p == nullptr || gr.p == nullptr ||
      ur.p == nullptr) {
    std::printf("NPU-SPLIT alloc failed\n");
    return 1;
  }
  const auto* xh = static_cast<const __half*>(dxh.p);
  if (!fp4w::Fp4DenseF16Gemm(dg.p, xh, static_cast<float*>(g0.p), kRows, kF, kH,
                             true, stream) ||
      !fp4w::Fp4DenseF16Gemm(du.p, xh, static_cast<float*>(u0.p), kRows, kF, kH,
                             true, stream)) {
    std::printf("NPU-SPLIT full GEMM failed\n");
    return 1;
  }
  // GPU rest by pointer move, same kernel.
  const std::size_t row_bytes = kH / 32 * 17;
  const auto* gw = static_cast<const std::uint8_t*>(dg.p) + kUsed * row_bytes;
  const auto* uw = static_cast<const std::uint8_t*>(du.p) + kUsed * row_bytes;
  if (!fp4w::Fp4DenseF16Gemm(gw, xh, static_cast<float*>(gr.p), kRows, kRest,
                             kH, true, stream) ||
      !fp4w::Fp4DenseF16Gemm(uw, xh, static_cast<float*>(ur.p), kRows, kRest,
                             kH, true, stream)) {
    std::printf("NPU-SPLIT rest GEMM failed\n");
    return 1;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("NPU-SPLIT sync failed\n");
    return 1;
  }
  // Rest columns bit-equal to the full product's.
  std::vector<float> full(kRows * kF);
  std::vector<float> part(kRows * kRest);
  std::vector<float> full_u(kRows * kF);
  std::vector<float> part_u(kRows * kRest);
  if (!Get(full.data(), g0.p, full.size() * sizeof(float), stream) ||
      !Get(part.data(), gr.p, part.size() * sizeof(float), stream) ||
      !Get(full_u.data(), u0.p, full_u.size() * sizeof(float), stream) ||
      !Get(part_u.data(), ur.p, part_u.size() * sizeof(float), stream)) {
    std::printf("NPU-SPLIT copy failed\n");
    return 1;
  }
  std::size_t wrong = 0;
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < kRest; ++c) {
      std::uint32_t a = 0;
      std::uint32_t b = 0;
      const float fa = full[r * kF + kUsed + c];
      const float fb = part[r * kRest + c];
      const float ua = full_u[r * kF + kUsed + c];
      const float ub = part_u[r * kRest + c];
      std::memcpy(&a, &fa, 4);
      std::memcpy(&b, &fb, 4);
      wrong += (a != b);
      std::memcpy(&a, &ua, 4);
      std::memcpy(&b, &ub, 4);
      wrong += (a != b);
    }
  }
  std::printf("NPU-SPLIT gpu columns wrong %zu\n", wrong);
  if (wrong != 0) {
    return 1;
  }
  // NPU first channels via the stand-in; SKIP without it.
  setenv("SUPERROC_NPU_MODEL_COMPUTE", "1", 1);
  std::string error;
  npu::NpuGemm::Config cfg;
  cfg.xclbin = "/nowhere/levels.xclbin";
  cfg.tokens = kRows;
  auto gemm = npu::NpuGemm::Create(cfg, {}, &error);
  if (gemm == nullptr) {
    std::printf("NPU-SPLIT SKIP %s\n", error.c_str());
    return 0;
  }
  npu::LevelRun gate_run;
  gate_run.rows = kRows;
  gate_run.columns = kH;
  gate_run.weight_rows = kUsed;
  gate_run.result_pitch = kF;
  npu::LevelRun up_run = gate_run;
  up_run.weight_offset = npu::LevelBlocksBytes(kUsed, kH);
  const int gated = gemm->LevelProgram(gate_run, &error);
  const int up_prog = gemm->LevelProgram(up_run, &error);
  if (gated < 0 || up_prog < 0) {
    std::printf("NPU-SPLIT SKIP %s\n", error.c_str());
    return 0;
  }
  const int tiles = gemm->NewBuffer(kRows * kH / 8 * 9, &error);
  const int res_g = gemm->NewBuffer(kRows * kF * 2, &error);
  const int res_u = gemm->NewBuffer(kRows * kF * 2, &error);
  const int packed =
      gemm->NewBuffer(2 * npu::LevelBlocksBytes(kUsed, kH), &error);
  if (tiles < 0 || res_g < 0 || res_u < 0 || packed < 0) {
    std::printf("NPU-SPLIT SKIP %s\n", error.c_str());
    return 0;
  }
  std::vector<std::uint8_t> hg(kUsed * row_bytes);
  std::vector<std::uint8_t> hu(kUsed * row_bytes);
  if (hipMemcpy(hg.data(), dg.p, hg.size(), hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(hu.data(), du.p, hu.size(), hipMemcpyDeviceToHost) !=
          hipSuccess) {
    std::printf("NPU-SPLIT readback failed\n");
    return 1;
  }
  auto* out = static_cast<std::uint8_t*>(gemm->Host(packed));
  const auto ftype = superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
  if (!npu::PackLevelBlocks(ftype, hg.data(), row_bytes, kUsed, kH, out) ||
      !npu::PackLevelBlocks(ftype, hu.data(), row_bytes, kUsed, kH,
                            out + npu::LevelBlocksBytes(kUsed, kH)) ||
      !gemm->FinalizeWeights(packed)) {
    std::printf("NPU-SPLIT SKIP pack\n");
    return 0;
  }
  if (!npu::LaunchNpuLevelInput(dxh.p,
                                static_cast<std::uint8_t*>(gemm->Device(tiles)),
                                kRows, kRows, kH, stream)) {
    std::printf("NPU-SPLIT input failed\n");
    return 1;
  }
  std::array<npu::NpuRun, 2> runs;
  runs[0] = {tiles, packed, res_g, gated};
  runs[1] = {tiles, packed, res_u, up_prog};
  if (!gemm->Submit(stream, runs) || !gemm->Wait(stream, gemm->Ticket())) {
    std::printf("NPU-SPLIT SKIP submit\n");
    return 0;
  }
  // Merge NPU halves + GPU rest, GELU, down.
  DevMem g1(kRows * kF * sizeof(float));
  DevMem u1(kRows * kF * sizeof(float));
  DevMem h0(kRows * kF * sizeof(float));
  DevMem h1(kRows * kF * sizeof(float));
  DevMem y0(kRows * kH * sizeof(float));
  DevMem y1(kRows * kH * sizeof(float));
  DevMem hh(kRows * kF * sizeof(__half));
  if (g1.p == nullptr || u1.p == nullptr || h0.p == nullptr ||
      h1.p == nullptr || y0.p == nullptr || y1.p == nullptr ||
      hh.p == nullptr) {
    std::printf("NPU-SPLIT alloc failed\n");
    return 1;
  }
  const auto* ng = static_cast<const __half*>(gemm->Device(res_g));
  const auto* nu = static_cast<const __half*>(gemm->Device(res_u));
  // First channels from the NPU, rest from the GPU temps.
  // Reuse the merge in the engine via per-row copies here.
  std::vector<std::uint16_t> ng_h(kRows * kF);
  std::vector<std::uint16_t> nu_h(kRows * kF);
  if (hipMemcpy(ng_h.data(), ng, ng_h.size() * 2, hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(nu_h.data(), nu, nu_h.size() * 2, hipMemcpyDeviceToHost) !=
          hipSuccess) {
    std::printf("NPU-SPLIT result read failed\n");
    return 1;
  }
  std::vector<float> g1h(kRows * kF);
  std::vector<float> u1h(kRows * kF);
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < kF; ++c) {
      const std::size_t i = r * kF + c;
      if (c < kUsed) {
        g1h[i] = npu::HalfBitsToFloat(ng_h[i]);
        u1h[i] = npu::HalfBitsToFloat(nu_h[i]);
      } else {
        g1h[i] = part[r * kRest + (c - kUsed)];
        u1h[i] = part_u[r * kRest + (c - kUsed)];
      }
    }
  }
  if (!Put(g1.p, g1h.data(), g1h.size() * sizeof(float)) ||
      !Put(u1.p, u1h.data(), u1h.size() * sizeof(float))) {
    std::printf("NPU-SPLIT copy failed\n");
    return 1;
  }
  // Reference block: GELU over full GPU gate/up, then down.
  // NPU block: GELU over merged rows, then the same down.
  if (!g4::Gemma4GeluRows(static_cast<float*>(g0.p), static_cast<float*>(u0.p),
                          static_cast<float*>(h0.p), kRows * kF, stream) ||
      !g4::Gemma4GeluRows(static_cast<float*>(g1.p), static_cast<float*>(u1.p),
                          static_cast<float*>(h1.p), kRows * kF, stream)) {
    std::printf("NPU-SPLIT gelu failed\n");
    return 1;
  }
  DevMem hh1(kRows * kF * sizeof(__half));
  if (hh1.p == nullptr) {
    std::printf("NPU-SPLIT alloc failed\n");
    return 1;
  }
  try {
    superroc::hip::LaunchFloatToFp16(static_cast<float*>(h0.p), hh.p,
                                     kRows * kF, stream);
  } catch (const std::exception&) {
    std::printf("NPU-SPLIT cast failed\n");
    return 1;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("NPU-SPLIT sync failed\n");
    return 1;
  }
  try {
    superroc::hip::LaunchFloatToFp16(static_cast<float*>(h1.p), hh1.p,
                                     kRows * kF, stream);
  } catch (const std::exception&) {
    std::printf("NPU-SPLIT cast failed\n");
    return 1;
  }
  if (!fp4w::Fp4DenseF16Gemm(dd.p, static_cast<const __half*>(hh.p),
                             static_cast<float*>(y0.p), kRows, kH, kF, true,
                             stream) ||
      !fp4w::Fp4DenseF16Gemm(dd.p, static_cast<const __half*>(hh1.p),
                             static_cast<float*>(y1.p), kRows, kH, kF, true,
                             stream)) {
    std::printf("NPU-SPLIT down failed\n");
    return 1;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("NPU-SPLIT sync failed\n");
    return 1;
  }
  std::vector<float> ref(kRows * kH);
  std::vector<float> got(kRows * kH);
  if (!Get(ref.data(), y0.p, ref.size() * sizeof(float), stream) ||
      !Get(got.data(), y1.p, got.size() * sizeof(float), stream)) {
    std::printf("NPU-SPLIT copy failed\n");
    return 1;
  }
  double sum = 0;
  double off = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    sum += double{ref[i]} * double{ref[i]};
    const double d = double{got[i]} - double{ref[i]};
    off += d * d;
  }
  const double part_err = sum > 0 ? std::sqrt(off / sum) : 0;
  std::printf("NPU-SPLIT block rel err %.4f\n", part_err);
  if (!(part_err < 0.03)) {
    return 1;
  }
  if (!gemm->Healthy() || hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("NPU-SPLIT unhealthy\n");
    return 1;
  }
  std::printf("NPU-SPLIT PASS\n");
  return 0;
}

/// One user turn, greedy. stop_id is the stop token, or the invalid id
/// when the reply hits the length cap before a stop token.
int Chat(const std::string& model, const std::string& text,
         std::uint32_t max_new, const std::string& tokenizer_from) {
  const std::string& tok_path = tokenizer_from.empty() ? model : tokenizer_from;
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(
      tok_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (reader == nullptr) {
    std::printf("CHAT FAIL open %s: %s\n", tok_path.c_str(), error.c_str());
    return 1;
  }
  const auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::printf("CHAT FAIL tokenizer %s: %s\n", tok_path.c_str(),
                error.c_str());
    return 1;
  }
  superroc::models::gemma4::chat::Message message;
  message.role = "user";
  message.content = superroc::json::Value(text);
  superroc::models::gemma4::chat::RenderOptions render;
  render.add_generation_prompt = true;
  render.enable_thinking = false;
  const auto prompt =
      superroc::models::gemma4::chat::RenderChat({message}, render, &error);
  if (!prompt.has_value()) {
    std::printf("CHAT FAIL render: %s\n", error.c_str());
    return 1;
  }
  superroc::tokenization::TokenizerOptions enc;
  enc.add_bos = tokenizer->AddBosToken();
  enc.add_eos = false;
  enc.parse_special_tokens = true;
  const auto encoded = tokenizer->Encode(*prompt, enc);
  if (encoded.empty()) {
    std::printf("CHAT FAIL empty prompt\n");
    return 1;
  }
  std::vector<std::int32_t> ids(encoded.size());
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    ids[i] = static_cast<std::int32_t>(encoded[i]);
  }
  g4::EngineOptions opt;
  opt.max_context = static_cast<std::uint32_t>(ids.size()) + max_new + 8;
  auto engine = g4::Engine::Load(model, opt, &error);
  if (!engine) {
    std::printf("CHAT FAIL load: %s\n", error.c_str());
    return 1;
  }
  const std::size_t vocab = engine->config().vocab_size;
  std::vector<float> logits(vocab);
  if (!engine->Prefill(ids.data(), ids.size(), logits.data(), &error)) {
    std::printf("CHAT FAIL prefill: %s\n", error.c_str());
    return 1;
  }
  std::vector<superroc::tokenization::TokenId> kept;
  kept.reserve(max_new);
  const char* reason = "length";
  auto stop_id = superroc::tokenization::kInvalidTokenId;
  for (std::uint32_t n = 0; n < max_new; ++n) {
    const auto next = static_cast<superroc::tokenization::TokenId>(
        Argmax(logits.data(), vocab));
    if (tokenizer->IsStopToken(next)) {
      reason = "stop";
      stop_id = next;
      break;
    }
    kept.push_back(next);
    if (!engine->DecodeStep(static_cast<std::int32_t>(next), logits.data(),
                            &error)) {
      std::printf("CHAT FAIL step: %s\n", error.c_str());
      return 1;
    }
  }
  const std::string reply = tokenizer->Decode(kept);
  std::printf(
      "CHAT prompt_tokens %zu completion_tokens %zu stop_reason %s "
      "stop_id %u\n",
      ids.size(), kept.size(), reason, stop_id);
  std::printf("CHAT reply: %s\n", reply.c_str());
  if (reply.find("<turn|>") != std::string::npos ||
      reply.find("<eos>") != std::string::npos ||
      reply.find("<|turn>") != std::string::npos) {
    std::printf("CHAT FAIL marker\n");
    return 1;
  }
  std::printf("CHAT PASS\n");
  return 0;
}

}  // namespace

int GemvCheck() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
    std::printf("SKIP no device\n");
    return 77;
  }
  hipStream_t stream = nullptr;
  if (hipStreamCreate(&stream) != hipSuccess) {
    std::printf("RESULT gemv-check: stream\n");
    return 1;
  }
  if (!superroc::hip::WarmupRocmFp4Slots(8192, stream)) {
    std::printf("RESULT gemv-check: warmup\n");
    (void)hipStreamDestroy(stream);
    return 1;
  }
  // Full block: Q 16*512, K 2*512. Sliding block: Q 16*256, K and V 8*256.
  int failed = 0;
  failed += CheckQkv(stream, "QKV full", 8192, 1024, 0, 2816);
  failed += CheckQkv(stream, "QKV sliding", 4096, 2048, 2048, 2816);
  failed += CheckDense(stream, 100, 4);
  failed += CheckDense(stream, 101, 2);
  failed += CheckRouter(stream);
  failed += NpuGateUpCheck(stream);
  (void)hipStreamDestroy(stream);
  std::printf("RESULT gemv-check: %s\n", failed == 0 ? "PASS" : "FAIL");
  return failed == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv)) {
    return 77;
  }
  if (argc >= 2 && std::string_view(argv[1]) == "--gemv-check") {
    return GemvCheck();
  }
  if (argc < 3) {
    std::fprintf(
        stderr,
        "usage: %s --load FILE... | FILE --block-gate BLOCKS.bin "
        "[--floor FLOOR.bin] [--blocks LIST] | FILE --teacher R1[,R2...]\n",
        argv[0]);
    return 77;
  }
  if (std::string_view(argv[1]) == "--load") {
    return Load(argc, argv);
  }
  const std::string model = argv[1];
  std::string gate, floor_path, ppl_ids;
  std::uint32_t ppl_ctx = 4096, ppl_chunks = 1;
  std::string paths_ids;
  std::uint32_t paths_every = 28, paths_copy = 0;
  bool paths_bos = true;
  std::string paths_out;
  std::string paths_which = "1 2 4 8 16 17 48 8-5 48-40 p0 p16 p64 p128";
  std::string pvs_ids, state_ids, bench_ids, verify_ids, dump_ids, dump_out;
  std::string split_ids;
  std::vector<std::uint32_t> split_cuts;
  bool split_plant = false;
  std::string snapcont_ids, snapbehind_ids, passends_ids;
  bool snapcopy = false;
  std::vector<std::uint32_t> snapcont_ps;
  std::string state_check_ids;
  std::uint32_t dump_rows = 1024;
  std::string draft_bench_ids, drafter_path, head_spec, draft_modes_ids;
  std::string chat_text, tokenizer_from;
  bool chat_mode = false;
  bool have_max_new = false;
  std::uint32_t max_new = 0;
  std::vector<std::string> draft_prompt_paths;
  std::vector<std::string> draft_id_paths;
  std::vector<std::uint32_t> draft_contexts = {512, 4096};
  std::vector<std::uint32_t> draft_depths = {1, 2, 3, 4};
  std::uint32_t draft_tokens = 200;
  std::vector<std::uint32_t> bench_contexts = {512, 4096, 32768};
  std::uint32_t bench_steps = 64;
  std::vector<std::uint32_t> state_starts = {300, 1100, 2100};
  std::vector<std::uint32_t> pvs_lens;
  std::vector<std::string> teachers;
  std::vector<std::uint32_t> blocks = {0, 5, 29};
  std::uint32_t max_context = 4096;
  // CONTRACT 9.1: the gate passes the measured float-vs-twin floor here
  // (aggregate over the records); these defaults are the floor of p1-p3.
  double max_kl = 0.0847;
  double min_top1 = 0.928;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--block-gate" && has) {
      gate = argv[++i];
    } else if (a == "--teacher" && has) {
      std::istringstream list(argv[++i]);
      std::string one;
      while (std::getline(list, one, ',')) {
        teachers.push_back(one);
      }
    } else if (a == "--inject" && has) {
      if (!ParseInject(argv[++i])) {
        std::fprintf(stderr, "gemma4_gpu_test: unknown --inject %s\n", argv[i]);
        return 2;
      }
    } else if (a == "--ppl-buckets" && has) {
      g_ppl_buckets =
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--ppl-dump-rows" && has) {
      std::istringstream rows_in(argv[++i]);
      std::uint32_t r = 0;
      while (rows_in >> r) {
        g_ppl_dump_rows.push_back(r);
      }
    } else if (a == "--score-from" && has) {
      g_ppl_score_from =
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--ppl-rows" && has) {
      g_ppl_rows = std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10)), 1,
          16);
    } else if (a == "--ppl" && has) {
      ppl_ids = argv[++i];
    } else if (a == "--prompt-vs-step" && has) {
      pvs_ids = argv[++i];
    } else if (a == "--score-paths" && has) {
      paths_ids = argv[++i];
    } else if (a == "--copy" && has) {
      paths_copy = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (a == "--out" && has) {
      paths_out = argv[++i];
    } else if (a == "--paths" && has) {
      paths_which = argv[++i];
    } else if (a == "--no-bos") {
      paths_bos = false;
    } else if (a == "--every" && has) {
      paths_every = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (a == "--ring-poison") {
      g_ring_poison = true;
    } else if (a == "--split-check" && has) {
      split_ids = argv[++i];
    } else if (a == "--plant-split-diff") {
      split_plant = true;
    } else if (a == "--cut" && has) {
      split_cuts.push_back(static_cast<std::uint32_t>(std::atoi(argv[++i])));
    } else if (a == "--cuts" && has) {
      std::istringstream list(argv[++i]);
      std::uint32_t v = 0;
      while (list >> v) {
        split_cuts.push_back(v);
      }
    } else if (a == "--snapshot-cont" && has) {
      snapcont_ids = argv[++i];
    } else if (a == "--pass-ends" && has) {
      passends_ids = argv[++i];
    } else if (a == "--snapshot-copy") {
      snapcopy = true;
    } else if (a == "--snapshot-behind" && has) {
      snapbehind_ids = argv[++i];
    } else if (a == "--snapshot-ps" && has) {
      std::istringstream list(argv[++i]);
      std::uint32_t w = 0;
      while (list >> w) {
        snapcont_ps.push_back(w);
      }
    } else if (a == "--bench" && has) {
      bench_ids = argv[++i];
    } else if (a == "--draft-bench" && has) {
      draft_bench_ids = argv[++i];
    } else if (a == "--draft-prompts" && has) {
      std::istringstream list(argv[++i]);
      std::string one;
      while (std::getline(list, one, ',')) {
        draft_prompt_paths.push_back(one);
      }
    } else if (a == "--draft-ids" && has) {
      std::istringstream list(argv[++i]);
      std::string one;
      while (std::getline(list, one, ',')) {
        draft_id_paths.push_back(one);
      }
    } else if (a == "--draft-modes" && has) {
      draft_modes_ids = argv[++i];
    } else if (a == "--draft-fallback" && has) {
      const std::string_view fallback = argv[++i];
      if (fallback == "off") {
        g_draft_fallback = false;
      } else if (fallback == "on") {
        g_draft_fallback = true;
      } else {
        std::fprintf(stderr, "gemma4_gpu_test: --draft-fallback off|on\n");
        return 2;
      }
    } else if (a == "--drafter" && has) {
      drafter_path = argv[++i];
    } else if (a == "--shortlist" && has) {
      head_spec = argv[++i];
    } else if (a == "--depths" && has) {
      draft_depths.clear();
      std::istringstream list(argv[++i]);
      std::uint32_t v = 0;
      while (list >> v) {
        draft_depths.push_back(v);
      }
    } else if (a == "--tokens" && has) {
      draft_tokens = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--contexts" && has) {
      bench_contexts.clear();
      std::istringstream list(argv[++i]);
      std::uint32_t v = 0;
      while (list >> v) {
        bench_contexts.push_back(v);
      }
      draft_contexts = bench_contexts;
    } else if (a == "--steps" && has) {
      bench_steps = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--dump-hidden" && has && i + 2 < argc) {
      dump_ids = argv[++i];
      dump_out = argv[++i];
    } else if (a == "--rows" && has) {
      dump_rows = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--verify-check" && has) {
      verify_ids = argv[++i];
    } else if (a == "--state-checks" && has) {
      state_check_ids = argv[++i];
    } else if (a == "--state" && has) {
      state_ids = argv[++i];
    } else if (a == "--starts" && has) {
      state_starts.clear();
      std::istringstream list(argv[++i]);
      std::uint32_t v = 0;
      while (list >> v) {
        state_starts.push_back(v);
      }
    } else if (a == "--lens" && has) {
      std::istringstream list(argv[++i]);
      std::uint32_t l = 0;
      while (list >> l) {
        pvs_lens.push_back(l);
      }
    } else if (a == "--ctx" && has) {
      ppl_ctx = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--chunks" && has) {
      ppl_chunks = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--floor" && has) {
      floor_path = argv[++i];
    } else if (a == "--max-kl" && has) {
      max_kl = std::atof(argv[++i]);
    } else if (a == "--min-top1" && has) {
      min_top1 = std::atof(argv[++i]);
    } else if (a == "--max-context" && has) {
      max_context = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--blocks" && has) {
      blocks.clear();
      std::istringstream s(argv[++i]);
      std::uint32_t b = 0;
      while (s >> b) {
        blocks.push_back(b);
      }
    } else if (a == "--chat" && has) {
      chat_mode = true;
      chat_text = argv[++i];
    } else if (a == "--max-new" && has) {
      have_max_new = true;
      max_new = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--tokenizer-from" && has) {
      tokenizer_from = argv[++i];
    } else {
      std::fprintf(stderr, "gemma4_gpu_test: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (chat_mode || have_max_new || !tokenizer_from.empty()) {
    const bool other =
        !gate.empty() || !dump_ids.empty() || !verify_ids.empty() ||
        !bench_ids.empty() || !draft_bench_ids.empty() ||
        !draft_prompt_paths.empty() || !draft_id_paths.empty() ||
        !draft_modes_ids.empty() || !state_ids.empty() || !pvs_ids.empty() ||
        !ppl_ids.empty() || !teachers.empty() || !split_ids.empty() ||
        !snapcont_ids.empty() || !snapbehind_ids.empty() ||
        !passends_ids.empty() || snapcopy;
    if (other || !chat_mode || !have_max_new) {
      std::fprintf(stderr,
                   "gemma4_gpu_test: --chat TEXT --max-new N "
                   "[--tokenizer-from FILE]\n");
      return 2;
    }
    return Chat(model, chat_text, max_new, tokenizer_from);
  }
  if (!gate.empty()) {
    return BlockGate(model, gate, floor_path, blocks);
  }
  if (!dump_ids.empty()) {
    return DumpHidden(model, dump_ids, dump_rows, dump_out);
  }
  if (!verify_ids.empty()) {
    return VerifyCheck(model, verify_ids, state_starts);
  }
  if (!state_check_ids.empty()) {
    return StateChecks(model, state_check_ids);
  }
  if (!bench_ids.empty()) {
    return Bench(model, bench_ids, bench_contexts, bench_steps);
  }
  if (!draft_bench_ids.empty()) {
    return DraftBench(model, draft_bench_ids, drafter_path, draft_contexts,
                      draft_depths, bench_steps, head_spec);
  }
  if (!draft_modes_ids.empty()) {
    return DraftForceModes(model, draft_modes_ids, drafter_path, draft_tokens);
  }
  if (!draft_prompt_paths.empty()) {
    return DraftPrompts(model, draft_prompt_paths, drafter_path, draft_depths,
                        draft_tokens, head_spec, false);
  }
  if (!draft_id_paths.empty()) {
    return DraftPrompts(model, draft_id_paths, drafter_path, draft_depths,
                        draft_tokens, head_spec, true);
  }
  if (!state_ids.empty()) {
    return State(model, state_ids, state_starts);
  }
  if (!snapcont_ids.empty()) {
    return SnapshotCont(model, snapcont_ids, snapcont_ps);
  }
  if (!passends_ids.empty()) {
    if (pvs_lens.empty()) {
      pvs_lens = {1, 2, 17, 63, 64, 65};
    }
    return PassEnds(model, passends_ids, pvs_lens);
  }
  if (!snapbehind_ids.empty()) {
    return SnapshotBehind(model, snapbehind_ids, snapcont_ps);
  }
  if (snapcopy) {
    return SnapshotCopyCheck(model);
  }
  if (!split_ids.empty()) {
    return SplitCheck(model, split_ids, split_cuts, split_plant);
  }
  if (!paths_ids.empty()) {
    return ScorePaths(model, paths_ids, paths_every, paths_copy, paths_bos,
                      paths_which, paths_out);
  }
  if (!pvs_ids.empty()) {
    return PromptVsStep(model, pvs_ids, pvs_lens);
  }
  if (!ppl_ids.empty()) {
    return Perplexity(model, ppl_ids, ppl_ctx, ppl_chunks);
  }
  if (!teachers.empty()) {
    return Teacher(model, teachers, max_context, max_kl, min_top1);
  }
  return 2;
}
