// gemma4_reference_test -- checks the gemma4 CPU reference forward against
// next-token logits recorded from the reference engine on the same file.
//
// Usage:
//   gemma4_reference_test <model.gguf> --ref DIR --prompts NAME[,NAME...]
//                         [--numerics engine|float]
//                         [--expert-scale-applications N]
//                         [--max-context N] [--sums DIR] [--rows]
//                         [--save DIR] [--f32-accumulation]
//
// For each prompt NAME the reference record DIR/NAME.bin holds: int32 magic
// 0x47344c47, vocabulary size, prompt length P, continuation length G; the P
// prompt ids; the G greedy ids of the reference engine; then P + G rows of
// float32 logits, row r being the distribution after token r of the prompt
// followed by the continuation.
//
// The prompt runs as one batched Forward and every prompt row is scored;
// then the model continues greedily token by token on its own, and each of
// its rows is scored while its continuation still equals the reference's.
// Per row: KL(reference || ours) over the whole vocabulary in double, and
// whether the top-1 tokens agree (ties go to the lower id on both sides).
//
// --sums DIR writes DIR/NAME.sums.txt during the prompt pass: per traced
// tensor `name[-block] rows sum_last sumsq_last sum_all sumsq_all`, the
// same layout the reference recorder writes, to find the first block where
// the two sides part.
//
// --save DIR writes this run's own record (prompt rows, then the rows of its
// own continuation) in the same layout, so two settings of the reference can
// be scored against each other. --f32-accumulation accumulates the matrix
// products in f32 instead of double (a sensitivity probe). --kv-half stores
// the K/V history as the engine's session state does (F16; a full block's K
// formed from the stored V-hat).
//
// Numerics: --numerics engine|float sets the preset; --act CLASS=MODE
// (CLASS attn|dense|experts|head|all, MODE none|half|engine|q81) and --gelu
// exact|table override it per weight class.
// --ppl IDS [--ctx N] [--chunks C]: perplexity over the int32 ids in IDS in
// the reference engine's scoring (no records needed).
// --export-blocks FILE: the first prompt's per-block inputs, K/V history and
// traced tensors, the input of the per-block GPU gate. --replay-inputs FILE
// (with --export-blocks) runs every block on the block inputs of another
// export of the same prompt: the gate's floor (other numerics, same inputs).
// --export-only "0 5 29" keeps the traced tensors of those blocks only (the
// inputs and K/V history of every block are always written).
// --export-ids FILE [--export-rows-from N]: record-free export over the raw
// int32 ids in FILE (no scoring): Forward over every row, then export as
// above, cut to rows [N, P). With --replay-inputs the twin export's offset
// must equal N: the twin history is seeded and the run continues at row N
// over the replayed twin inputs. N = 0 writes the legacy layout bit for bit.
// --forced feeds the record's own continuation (teacher forcing) and scores
// every row, the protocol of gemma4_gpu_test --teacher.
//
// Exit 0 when every row's top-1 agrees, the mean KL is at most 1e-4 and
// every continuation is identical; 1 otherwise; 77 without arguments (the
// ctest skip code). CPU only: no HIP, no GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/config.hpp"
#include "src/models/gemma4/reference.hpp"
#include "src/models/gemma4/weights.hpp"
#include "tests/testing/or_inf.hpp"

namespace gemma4 = superroc::models::gemma4;

namespace {

constexpr std::int32_t kMagic = 0x47344c47;
constexpr double kMaxMeanKl = 1e-4;

struct Record {
  std::int32_t vocab{0};
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> gen;
  std::vector<float> rows;  ///< (prompt + gen) x vocab
};

bool ReadRecord(const std::string& path, Record* r, std::string* error) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    *error = "cannot open " + path;
    return false;
  }
  std::int32_t hdr[4] = {};
  if (std::fread(hdr, sizeof(std::int32_t), 4, f.get()) != 4 ||
      hdr[0] != kMagic || hdr[1] <= 0 || hdr[2] <= 0 || hdr[3] < 0) {
    *error = "bad header in " + path;
    return false;
  }
  r->vocab = hdr[1];
  r->prompt.resize(static_cast<std::size_t>(hdr[2]));
  r->gen.resize(static_cast<std::size_t>(hdr[3]));
  const std::size_t nrows =
      static_cast<std::size_t>(hdr[2]) + static_cast<std::size_t>(hdr[3]);
  r->rows.resize(nrows * static_cast<std::size_t>(hdr[1]));
  if (std::fread(r->prompt.data(), sizeof(std::int32_t), r->prompt.size(),
                 f.get()) != r->prompt.size() ||
      std::fread(r->gen.data(), sizeof(std::int32_t), r->gen.size(), f.get()) !=
          r->gen.size() ||
      std::fread(r->rows.data(), sizeof(float), r->rows.size(), f.get()) !=
          r->rows.size()) {
    *error = "short read in " + path;
    return false;
  }
  return true;
}

std::size_t Argmax(const float* x, std::size_t n) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > x[best]) {
      best = i;
    }
  }
  return best;
}

/// log(sum(exp(x))) in double.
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

/// KL(P || Q) for the softmax distributions of two logit rows.
double KlDivergence(const float* p_logits, const float* q_logits,
                    std::size_t n) {
  const double lp = LogSumExp(p_logits, n);
  const double lq = LogSumExp(q_logits, n);
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(p_logits[i]) - lp;
    const double b = static_cast<double>(q_logits[i]) - lq;
    kl += std::exp(a) * (a - b);
  }
  return std::max(kl, 0.0);
}

struct Score {
  std::size_t rows{0};
  std::size_t top1{0};
  double kl_sum{0.0};
  double kl_max{0.0};
  float max_abs{0.0F};

  bool print_rows{false};

  void Add(const float* ref, const float* ours, std::size_t n) {
    ++rows;
    const std::size_t ra = Argmax(ref, n);
    const std::size_t oa = Argmax(ours, n);
    top1 += ra == oa ? 1U : 0U;
    const double kl = KlDivergence(ref, ours, n);
    if (print_rows) {
      std::printf("  row %zu: KL %.3e top1 ref %zu ours %zu%s\n", rows - 1, kl,
                  ra, oa, ra == oa ? "" : "  <== differs");
    }
    kl_sum += kl;
    // A NaN difference must fail the gate, not read as zero.
    kl_max = std::max(kl_max, superroc::test::OrInf(kl));
    for (std::size_t i = 0; i < n; ++i) {
      // A NaN difference must fail the gate, not read as zero.
      max_abs =
          std::max(max_abs, superroc::test::OrInf(std::abs(ref[i] - ours[i])));
    }
  }
  void Merge(const Score& o) {
    rows += o.rows;
    top1 += o.top1;
    kl_sum += o.kl_sum;
    // A NaN difference must fail the gate, not read as zero.
    kl_max = std::max(kl_max, superroc::test::OrInf(o.kl_max));
    max_abs = std::max(max_abs, o.max_abs);
  }
  [[nodiscard]] double MeanKl() const {
    return rows == 0 ? 0.0 : kl_sum / static_cast<double>(rows);
  }
};

/// Per traced tensor: rows, sums over the last row and over all rows.
struct SumsWriter {
  FILE* out{nullptr};
  void operator()(std::int32_t block, const char* name, const float* data,
                  std::size_t width, std::size_t rows) const {
    if (out == nullptr || rows == 0) {
      return;
    }
    double sl = 0.0;
    double ql = 0.0;
    double sa = 0.0;
    double qa = 0.0;
    const std::size_t n = width * rows;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = data[i];
      sa += v;
      qa += v * v;
      if (i >= (rows - 1) * width) {
        sl += v;
        ql += v * v;
      }
    }
    if (block >= 0) {
      std::fprintf(out, "%s-%d %zu %.9e %.9e %.9e %.9e\n", name, block, rows,
                   sl, ql, sa, qa);
    } else {
      std::fprintf(out, "%s %zu %.9e %.9e %.9e %.9e\n", name, rows, sl, ql, sa,
                   qa);
    }
  }
};

std::vector<std::string> Split(const std::string& s) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  while (pos <= s.size()) {
    const std::size_t e = s.find(',', pos);
    const std::string part =
        s.substr(pos, e == std::string::npos ? e : e - pos);
    if (!part.empty()) {
      out.push_back(part);
    }
    if (e == std::string::npos) {
      break;
    }
    pos = e + 1;
  }
  return out;
}

double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

/// Every traced tensor of one Forward, whole: (block, name) -> rows x width.
struct BlockTraces {
  struct Tensor {
    std::int32_t block;
    std::string name;
    std::size_t width;
    std::size_t rows;
    std::vector<float> data;
  };
  std::vector<Tensor> tensors;
  /// Blocks whose tensors are kept (empty: every block and block -1).
  std::vector<std::int32_t> only;
  /// Window kept when a full batch of `from + keep` rows is traced (a long
  /// prompt's tail export); otherwise every row is kept.
  std::uint32_t row_from{0};
  std::uint32_t row_keep{0};
  void operator()(std::int32_t block, const char* name, const float* data,
                  std::size_t width, std::size_t rows) {
    if (!only.empty() &&
        std::find(only.begin(), only.end(), block) == only.end()) {
      return;
    }
    if (row_keep > 0 && rows == static_cast<std::size_t>(row_from) + row_keep) {
      data += static_cast<std::size_t>(row_from) * width;
      rows = row_keep;
    }
    tensors.push_back({block, name, width, rows,
                       std::vector<float>(data, data + width * rows)});
  }
};

constexpr std::uint32_t kExportMagic = 0x4B423447U;
constexpr std::uint32_t kExportMagicOffset = 0x4F423447U;

/// The per-block gate's input file: magic "G4BK", blocks, rows (positions
/// 0 .. rows-1), hidden; per block: its input rows [rows][hidden], its K and V
/// history [rows][kv heads][head dim] (full blocks: V is V-hat), then its
/// traced tensors (count, then per tensor: name length, name, width, rows,
/// data). Tensors outside the blocks (block -1) follow last as block "-1".
/// A tail export (row offset N > 0) uses magic "G4BO" with one more header
/// word (the offset N): inputs and traced tensors cover rows [N, P) with
/// P = N + rows, a sliding block's history the ring rows covering
/// [N - window, P), a full block's V-hat rows [0, P). A zero offset writes
/// the legacy layout bit for bit.
bool ExportBlocks(const std::string& path, const gemma4::ReferenceModel& model,
                  const gemma4::Config& c, const BlockTraces& traces,
                  std::uint32_t rows_total, std::uint32_t row_from) {
  if (rows_total > 0 && row_from >= rows_total) {
    return false;
  }
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "wb"),
                                          &std::fclose);
  if (!f) {
    return false;
  }
  const auto put32 = [&](std::uint32_t v) {
    std::fwrite(&v, sizeof(v), 1, f.get());
  };
  const auto put_tensors = [&](std::int32_t block) {
    std::uint32_t count = 0;
    for (const auto& t : traces.tensors) {
      count += t.block == block ? 1U : 0U;
    }
    put32(count);
    for (const auto& t : traces.tensors) {
      if (t.block != block) {
        continue;
      }
      put32(static_cast<std::uint32_t>(t.name.size()));
      std::fwrite(t.name.data(), 1, t.name.size(), f.get());
      put32(static_cast<std::uint32_t>(t.width));
      put32(static_cast<std::uint32_t>(t.rows));
      std::fwrite(t.data.data(), sizeof(float), t.data.size(), f.get());
    }
  };
  const std::uint32_t rows_out = rows_total - row_from;
  put32(row_from == 0 ? kExportMagic : kExportMagicOffset);
  put32(c.block_count);
  put32(rows_out);
  put32(c.hidden_size);
  if (row_from > 0) {
    put32(row_from);
  }
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const auto& in = model.BlockInput(b);
    if (in.size() != static_cast<std::size_t>(rows_out) * c.hidden_size) {
      return false;
    }
    std::fwrite(in.data(), sizeof(float), in.size(), f.get());
    const std::size_t kv_row =
        static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
    const std::uint32_t hstart =
        c.IsFull(b)
            ? 0
            : (row_from > c.sliding_window ? row_from - c.sliding_window : 0);
    const std::size_t hcount = static_cast<std::size_t>(rows_total) - hstart;
    std::fwrite(model.KHistory(b) + static_cast<std::size_t>(hstart) * kv_row,
                sizeof(float), hcount * kv_row, f.get());
    std::fwrite(model.VHistory(b) + static_cast<std::size_t>(hstart) * kv_row,
                sizeof(float), hcount * kv_row, f.get());
    put_tensors(static_cast<std::int32_t>(b));
  }
  put_tensors(-1);
  return true;
}

/// An --export-blocks file for replay: the row offset, the exported rows,
/// every block's input rows and K/V history with its start position.
struct ReplayExport {
  std::uint32_t offset{0};
  std::uint32_t rows{0};
  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> k;
  std::vector<std::vector<float>> v;
  std::vector<std::uint32_t> hist_start;
};

/// The per-block inputs and K/V histories of an --export-blocks file (the
/// traced tensors skipped). Accepts the legacy layout (offset 0) and the
/// tail layout with its offset word.
bool ReadReplayExport(const std::string& path, const gemma4::Config& c,
                      ReplayExport* out) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    return false;
  }
  const auto get32 = [&](std::uint32_t* v) {
    return std::fread(v, sizeof(*v), 1, f.get()) == 1;
  };
  std::uint32_t magic = 0, blocks = 0, rows = 0, hidden = 0, offset = 0;
  if (!get32(&magic) || !get32(&blocks) || !get32(&rows) || !get32(&hidden) ||
      (magic != kExportMagic && magic != kExportMagicOffset) ||
      blocks != c.block_count || hidden != c.hidden_size || rows == 0) {
    return false;
  }
  if (magic == kExportMagicOffset && !get32(&offset)) {
    return false;
  }
  out->offset = offset;
  out->rows = rows;
  out->inputs.assign(blocks, {});
  out->k.assign(blocks, {});
  out->v.assign(blocks, {});
  out->hist_start.assign(blocks, 0);
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint32_t hstart =
        c.IsFull(b)
            ? 0
            : (offset > c.sliding_window ? offset - c.sliding_window : 0);
    const std::size_t kv_row =
        static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
    const std::size_t hcount = static_cast<std::size_t>(offset) + rows - hstart;
    out->hist_start[b] = hstart;
    auto& in = out->inputs[b];
    auto& kk = out->k[b];
    auto& vv = out->v[b];
    in.resize(static_cast<std::size_t>(rows) * hidden);
    kk.resize(hcount * kv_row);
    vv.resize(hcount * kv_row);
    if (std::fread(in.data(), sizeof(float), in.size(), f.get()) != in.size() ||
        std::fread(kk.data(), sizeof(float), kk.size(), f.get()) != kk.size() ||
        std::fread(vv.data(), sizeof(float), vv.size(), f.get()) != vv.size()) {
      return false;
    }
    std::uint32_t count = 0;
    if (!get32(&count)) {
      return false;
    }
    for (std::uint32_t t = 0; t < count; ++t) {
      std::uint32_t len = 0, width = 0, trows = 0;
      if (!get32(&len) || std::fseek(f.get(), len, SEEK_CUR) != 0 ||
          !get32(&width) || !get32(&trows) ||
          std::fseek(f.get(),
                     static_cast<long>(width) * trows *
                         static_cast<long>(sizeof(float)),
                     SEEK_CUR) != 0) {
        return false;
      }
    }
  }
  return true;
}

/// Raw int32 ids of a file, little endian.
bool ReadIdsFile(const std::string& path, std::vector<std::int32_t>* ids) {
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"),
                                          &std::fclose);
  if (!f) {
    return false;
  }
  if (std::fseek(f.get(), 0, SEEK_END) != 0) {
    return false;
  }
  const long size = std::ftell(f.get());
  if (size <= 0 || size % 4 != 0 || std::fseek(f.get(), 0, SEEK_SET) != 0) {
    return false;
  }
  ids->resize(static_cast<std::size_t>(size) / 4);
  return std::fread(ids->data(), sizeof(std::int32_t), ids->size(), f.get()) ==
         ids->size();
}

/// Record-free export over raw int32 ids: Forward over every row, export the
/// window [`rows_from`, P). Floor mode (`replay_inputs` set): the twin
/// export's offset must equal `rows_from`; the twin history is seeded and the
/// run continues at `rows_from` over the replayed twin inputs. No scoring.
int RunIdsExport(gemma4::ReferenceModel& model, const gemma4::Config& c,
                 const std::vector<std::int32_t>& ids, std::uint32_t rows_from,
                 const std::string& export_blocks,
                 const std::string& replay_inputs,
                 const std::vector<std::int32_t>& export_only) {
  const std::uint32_t P = static_cast<std::uint32_t>(ids.size());
  if (rows_from >= P) {
    std::fprintf(
        stderr, "gemma4_reference_test: --export-rows-from %u outside %u ids\n",
        rows_from, P);
    return 1;
  }
  model.Reset();
  std::vector<std::vector<float>> replay;
  const bool floor = !replay_inputs.empty();
  std::uint32_t first = 0;
  if (floor) {
    ReplayExport twin;
    if (!ReadReplayExport(replay_inputs, c, &twin)) {
      std::fprintf(stderr,
                   "gemma4_reference_test: cannot read %s (needs an export "
                   "of these ids at this offset)\n",
                   replay_inputs.c_str());
      return 1;
    }
    if (twin.offset != rows_from || twin.rows != P - rows_from ||
        twin.inputs.size() != c.block_count) {
      std::fprintf(stderr,
                   "gemma4_reference_test: cannot replay %s (offset %u, rows "
                   "%u; need offset %u, rows %u)\n",
                   replay_inputs.c_str(), twin.offset, twin.rows, rows_from,
                   P - rows_from);
      return 1;
    }
    for (std::uint32_t b = 0; b < c.block_count; ++b) {
      const std::size_t kv_row =
          static_cast<std::size_t>(c.HeadCountKv(b)) * c.HeadDim(b);
      const std::uint32_t hcount =
          static_cast<std::uint32_t>(twin.k[b].size() / kv_row);
      if (kv_row == 0 || twin.k[b].size() != hcount * kv_row ||
          twin.v[b].size() != hcount * kv_row ||
          twin.inputs[b].size() !=
              static_cast<std::size_t>(P - rows_from) * c.hidden_size) {
        std::fprintf(stderr,
                     "gemma4_reference_test: cannot replay %s (block %u "
                     "shape)\n",
                     replay_inputs.c_str(), b);
        return 1;
      }
      if (!model.SeedHistory(b, twin.hist_start[b], twin.k[b].data(),
                             twin.v[b].data(), hcount)) {
        std::fprintf(stderr,
                     "gemma4_reference_test: cannot seed block %u (past the "
                     "history)\n",
                     b);
        return 1;
      }
    }
    model.Seek(rows_from);
    replay = std::move(twin.inputs);
    model.SetReplayBlockInputs(&replay);
    first = rows_from;
  } else {
    model.SetCaptureWindow(rows_from, P - rows_from);
  }
  model.SetCaptureBlockInputs(true);
  BlockTraces traces;
  traces.only = export_only;
  if (!floor) {
    traces.row_from = rows_from;
    traces.row_keep = P - rows_from;
  }
  model.SetTrace(std::ref(traces));
  std::vector<float> logits;
  std::string error;
  std::span<const std::int32_t> batch(ids.data() + first, P - first);
  const bool ok = model.Forward(batch, batch.size() - 1, logits, &error);
  model.SetTrace(nullptr);
  model.SetCaptureBlockInputs(false);
  model.SetReplayBlockInputs(nullptr);
  if (!ok) {
    std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
    return 1;
  }
  if (!ExportBlocks(export_blocks, model, c, traces, P, rows_from)) {
    std::fprintf(stderr, "gemma4_reference_test: cannot write %s\n",
                 export_blocks.c_str());
    return 1;
  }
  std::printf("exported %u blocks of %u rows (offset %u) to %s\n",
              c.block_count, P - rows_from, rows_from, export_blocks.c_str());
  return 0;
}

/// Perplexity in the reference engine's scoring: chunks of `ctx` ids from the
/// file (int32, little endian), the chunk's first id replaced by BOS, rows
/// ctx/2 .. ctx-2 scored on the next id. Prints the per-chunk and the total
/// negative log-likelihood and perplexity.
int RunPerplexity(gemma4::ReferenceModel& model, const std::string& ids_path,
                  std::uint32_t ctx, std::uint32_t chunks, std::size_t V) {
  std::vector<std::int32_t> ids;
  {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(ids_path.c_str(), "rb"),
                                            &std::fclose);
    if (!f) {
      std::fprintf(stderr, "gemma4_reference_test: cannot open %s\n",
                   ids_path.c_str());
      return 1;
    }
    std::int32_t v = 0;
    while (std::fread(&v, sizeof(v), 1, f.get()) == 1) {
      ids.push_back(v);
    }
  }
  if (ids.size() < static_cast<std::size_t>(ctx) * chunks || ctx < 4) {
    std::fprintf(stderr, "gemma4_reference_test: %zu ids, need %u x %u\n",
                 ids.size(), ctx, chunks);
    return 1;
  }
  const std::uint32_t first = ctx / 2;
  double nll = 0.0;
  std::size_t scored = 0;
  std::size_t argmax_hits = 0;
  std::string error;
  std::vector<float> logits;
  for (std::uint32_t c = 0; c < chunks; ++c) {
    std::vector<std::int32_t> chunk(ids.begin() + c * ctx,
                                    ids.begin() + (c + 1) * ctx);
    chunk[0] = 2;  // BOS, as the scorer of the reference engine does
    model.Reset();
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.Forward(chunk, static_cast<std::size_t>(first), logits,
                       &error)) {
      std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
      return 1;
    }
    double chunk_nll = 0.0;
    for (std::uint32_t j = first; j + 1 < ctx; ++j) {
      const float* row = logits.data() + (j - first) * V;
      const double lse = LogSumExp(row, V);
      chunk_nll += lse - static_cast<double>(row[chunk[j + 1]]);
      argmax_hits += Argmax(row, V) == static_cast<std::size_t>(chunk[j + 1]);
      ++scored;
    }
    nll += chunk_nll;
    std::printf("CHUNK %u: scored %u, nll %.6f, ppl %.4f, %.1f s\n", c,
                ctx - 1 - first, chunk_nll / (ctx - 1 - first),
                std::exp(chunk_nll / (ctx - 1 - first)),
                Seconds(t0, std::chrono::steady_clock::now()));
  }
  std::printf(
      "RESULT PPL ctx %u chunks %u: scored %zu, mean nll %.6f, ppl "
      "%.4f, argmax hits %zu\n",
      ctx, chunks, scored, nll / scored, std::exp(nll / scored), argmax_hits);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(
        stderr,
        "usage: %s <model.gguf> --ref DIR --prompts NAME[,NAME...] "
        "[--numerics engine|float] [--expert-scale-applications N] "
        "[--max-context N] [--sums DIR] [--rows] [--save DIR] "
        "[--f32-accumulation] [--kv-half] [--forced] [--export-blocks FILE "
        "[--replay-inputs FILE] [--export-only LIST]]\n"
        "   or: %s <model.gguf> --export-ids IDS [--export-rows-from N] "
        "--export-blocks FILE [--replay-inputs FILE] [--export-only LIST]\n",
        argv[0], argv[0]);
    return 77;
  }
  const std::string model_path = argv[1];
  std::string ref_dir;
  std::string sums_dir;
  bool print_rows = false;
  std::string save_dir;
  std::vector<std::string> names;
  std::vector<std::string> act_overrides;
  std::string gelu_mode;
  std::string ppl_ids;
  std::string export_blocks;
  std::string replay_inputs;
  std::string export_ids;
  std::uint32_t export_rows_from{0};
  bool forced = false;
  std::vector<std::int32_t> export_only;
  std::uint32_t ppl_ctx = 2048;
  std::uint32_t ppl_chunks = 2;
  gemma4::ReferenceOptions opt;
  opt.max_context = 2048;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--ref" && has) {
      ref_dir = argv[++i];
    } else if (a == "--prompts" && has) {
      names = Split(argv[++i]);
    } else if (a == "--numerics" && has) {
      const std::string_view m = argv[++i];
      opt.numerics = m == "float" ? gemma4::Numerics::kFloat
                                  : gemma4::Numerics::kEngineMatch;
    } else if (a == "--expert-scale-applications" && has) {
      opt.expert_scale_applications =
          static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--max-context" && has) {
      opt.max_context = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--f32-accumulation") {
      opt.float_accumulation = true;
    } else if (a == "--kv-half") {
      opt.kv_half = true;
    } else if (a == "--save" && has) {
      save_dir = argv[++i];
    } else if (a == "--act" && has) {
      act_overrides.push_back(argv[++i]);
    } else if (a == "--gelu" && has) {
      gelu_mode = argv[++i];
    } else if (a == "--ppl" && has) {
      ppl_ids = argv[++i];
    } else if (a == "--ctx" && has) {
      ppl_ctx = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--chunks" && has) {
      ppl_chunks = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--export-ids" && has) {
      export_ids = argv[++i];
    } else if (a == "--export-rows-from" && has) {
      export_rows_from = static_cast<std::uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--export-blocks" && has) {
      export_blocks = argv[++i];
    } else if (a == "--export-only" && has) {
      std::istringstream list(argv[++i]);
      std::int32_t blk = 0;
      while (list >> blk) {
        export_only.push_back(blk);
      }
    } else if (a == "--forced") {
      forced = true;
    } else if (a == "--replay-inputs" && has) {
      replay_inputs = argv[++i];
    } else if (a == "--rows") {
      print_rows = true;
    } else if (a == "--sums" && has) {
      sums_dir = argv[++i];
    } else {
      std::fprintf(stderr, "gemma4_reference_test: unknown argument %s\n",
                   argv[i]);
      return 2;
    }
  }
  opt.ApplyPreset();
  for (const std::string& o : act_overrides) {
    const std::size_t eq = o.find('=');
    const std::string cls = o.substr(0, eq);
    const std::string mode_name =
        eq == std::string::npos ? "" : o.substr(eq + 1);
    gemma4::ActivationRounding r = gemma4::ActivationRounding::kEngine;
    if (mode_name == "none") {
      r = gemma4::ActivationRounding::kNone;
    } else if (mode_name == "half") {
      r = gemma4::ActivationRounding::kHalf;
    } else if (mode_name == "q81") {
      r = gemma4::ActivationRounding::kQ8_1;
    } else if (mode_name != "engine") {
      std::fprintf(stderr, "gemma4_reference_test: bad --act %s\n", o.c_str());
      return 2;
    }
    const std::pair<const char*, gemma4::WeightClass> classes[] = {
        {"attn", gemma4::WeightClass::kAttention},
        {"dense", gemma4::WeightClass::kDense},
        {"experts", gemma4::WeightClass::kExperts},
        {"head", gemma4::WeightClass::kHead}};
    bool found = false;
    for (const auto& [n, c] : classes) {
      if (cls == n || cls == "all") {
        opt.activation[static_cast<std::size_t>(c)] = r;
        found = true;
      }
    }
    if (!found) {
      std::fprintf(stderr, "gemma4_reference_test: bad --act %s\n", o.c_str());
      return 2;
    }
  }
  if (gelu_mode == "exact") {
    opt.gelu_half_table = false;
  } else if (gelu_mode == "table") {
    opt.gelu_half_table = true;
  }
  if (ppl_ids.empty() && export_ids.empty() &&
      (ref_dir.empty() || names.empty())) {
    std::fprintf(stderr,
                 "gemma4_reference_test: --ref and --prompts (or --ppl, or "
                 "--export-ids) needed\n");
    return 2;
  }
  if (!export_ids.empty() && !ppl_ids.empty()) {
    std::fprintf(stderr,
                 "gemma4_reference_test: --export-ids takes no --ppl\n");
    return 2;
  }
  if (!export_ids.empty() && export_blocks.empty()) {
    std::fprintf(stderr,
                 "gemma4_reference_test: --export-ids needs --export-blocks\n");
    return 2;
  }
  if (!export_ids.empty() &&
      (!save_dir.empty() || !sums_dir.empty() || forced || !names.empty())) {
    std::fprintf(stderr,
                 "gemma4_reference_test: --export-ids needs no record "
                 "(--ref/--prompts/--save/--sums/--forced)\n");
    return 2;
  }
  if (export_ids.empty() && export_rows_from > 0) {
    std::fprintf(stderr,
                 "gemma4_reference_test: --export-rows-from needs "
                 "--export-ids\n");
    return 2;
  }
  std::vector<std::int32_t> export_id_list;
  if (!export_ids.empty()) {
    if (!ReadIdsFile(export_ids, &export_id_list)) {
      std::fprintf(stderr, "gemma4_reference_test: cannot read %s\n",
                   export_ids.c_str());
      return 1;
    }
    if (static_cast<std::size_t>(opt.max_context) < export_id_list.size()) {
      opt.max_context = static_cast<std::uint32_t>(export_id_list.size());
      std::printf("max context raised to %u for %zu ids\n", opt.max_context,
                  export_id_list.size());
    }
  }

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(
      model_path, &error, superroc::core::GgufReader::FileRole::kMetadata);
  if (!reader) {
    std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
    return 1;
  }
  auto config = gemma4::Config::FromGguf(*reader, &error);
  if (!config) {
    std::fprintf(stderr, "gemma4_reference_test: config: %s\n", error.c_str());
    return 1;
  }
  auto weights = gemma4::Weights::Bind(*reader, *config, &error);
  if (!weights) {
    std::fprintf(stderr, "gemma4_reference_test: bind: %s\n", error.c_str());
    return 1;
  }
  const std::size_t V = config->vocab_size;
  gemma4::ReferenceModel model(*weights, opt);
  const char* mode =
      opt.numerics == gemma4::Numerics::kFloat ? "float" : "engine";
  std::printf("model %s numerics %s expert-scale-applications %u\n",
              model_path.c_str(), mode, opt.expert_scale_applications);
  {
    static const char* kRound[] = {"none", "half", "engine", "q81"};
    std::printf(
        "activations: attn %s, dense %s, experts %s, head %s; gelu %s\n",
        kRound[static_cast<int>(opt.activation[0])],
        kRound[static_cast<int>(opt.activation[1])],
        kRound[static_cast<int>(opt.activation[2])],
        kRound[static_cast<int>(opt.activation[3])],
        opt.gelu_half_table ? "half table" : "exact");
  }
  if (!ppl_ids.empty()) {
    return RunPerplexity(model, ppl_ids, ppl_ctx, ppl_chunks, V);
  }
  if (!export_ids.empty()) {
    return RunIdsExport(model, *config, export_id_list, export_rows_from,
                        export_blocks, replay_inputs, export_only);
  }
  {
    // The per-expert scales, so a run can say whether applying them once or
    // twice matters at all.
    float lo = 1e30F;
    float hi = -1e30F;
    double sum = 0.0;
    std::size_t count = 0;
    for (const auto& l : weights->layers) {
      const auto* s =
          static_cast<const float*>(l.ffn_down_exps_scale.tensor.data);
      for (std::size_t e = 0; e < config->expert_count; ++e) {
        lo = std::min(lo, s[e]);
        hi = std::max(hi, s[e]);
        sum += s[e];
        ++count;
      }
    }
    std::printf(
        "ffn_down_exps.scale over %zu entries: min %.6g max %.6g "
        "mean %.6g\n",
        count, static_cast<double>(lo), static_cast<double>(hi),
        sum / static_cast<double>(count));
  }

  Score total;
  std::size_t prompts_identical = 0;
  std::size_t gen_equal_total = 0;
  std::size_t gen_total = 0;
  double prompt_seconds = 0.0;
  std::size_t prompt_tokens = 0;
  double step_seconds = 0.0;
  std::size_t step_tokens = 0;
  for (const std::string& name : names) {
    Record rec;
    if (!ReadRecord(ref_dir + "/" + name + ".bin", &rec, &error)) {
      std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
      return 1;
    }
    if (static_cast<std::size_t>(rec.vocab) != V) {
      std::fprintf(stderr, "gemma4_reference_test: vocabulary differs\n");
      return 1;
    }
    model.Reset();
    SumsWriter sums;
    if (!sums_dir.empty()) {
      sums.out = std::fopen((sums_dir + "/" + name + ".sums.txt").c_str(), "w");
      model.SetTrace(sums);
    }
    std::vector<float> logits;
    const bool exporting = !export_blocks.empty() && &name == &names.front();
    model.SetCaptureBlockInputs(exporting);
    ReplayExport replay;
    if (exporting && !replay_inputs.empty()) {
      if (!ReadReplayExport(replay_inputs, *config, &replay) ||
          replay.offset != 0 || replay.rows != rec.prompt.size()) {
        std::fprintf(stderr,
                     "gemma4_reference_test: cannot replay %s (needs an "
                     "export of this prompt)\n",
                     replay_inputs.c_str());
        return 1;
      }
      model.SetReplayBlockInputs(&replay.inputs);
    }
    BlockTraces traces;
    traces.only = export_only;
    if (exporting) {
      model.SetTrace(std::ref(traces));
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.Forward(rec.prompt, true, logits, &error)) {
      std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
      return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    prompt_seconds += Seconds(t0, t1);
    prompt_tokens += rec.prompt.size();
    if (sums.out != nullptr) {
      std::fclose(sums.out);
      model.SetTrace(nullptr);
    }
    if (exporting) {
      model.SetTrace(nullptr);
      model.SetCaptureBlockInputs(false);
      model.SetReplayBlockInputs(nullptr);
      if (!ExportBlocks(export_blocks, model, *config, traces,
                        static_cast<std::uint32_t>(rec.prompt.size()), 0)) {
        std::fprintf(stderr, "gemma4_reference_test: cannot write %s\n",
                     export_blocks.c_str());
        return 1;
      }
      std::printf("exported %u blocks of %zu rows to %s\n", config->block_count,
                  rec.prompt.size(), export_blocks.c_str());
    }
    Score score;
    score.print_rows = print_rows;
    const std::size_t P = rec.prompt.size();
    for (std::size_t r = 0; r < P; ++r) {
      score.Add(rec.rows.data() + r * V, logits.data() + r * V, V);
    }
    // Free greedy continuation, scored while it follows the reference.
    std::vector<std::int32_t> ours;
    std::size_t next = Argmax(logits.data() + (P - 1) * V, V);
    bool same = true;
    std::size_t equal = 0;
    std::vector<float> step;
    std::vector<float> saved;
    for (std::size_t g = 0; g < rec.gen.size(); ++g) {
      if (forced) {
        next = static_cast<std::size_t>(rec.gen[g]);
      }
      ours.push_back(static_cast<std::int32_t>(next));
      same = same && ours.back() == rec.gen[g];
      equal += same ? 1U : 0U;
      const auto s0 = std::chrono::steady_clock::now();
      if (!model.Step(static_cast<std::int32_t>(next), step, &error)) {
        std::fprintf(stderr, "gemma4_reference_test: %s\n", error.c_str());
        return 1;
      }
      step_seconds += Seconds(s0, std::chrono::steady_clock::now());
      if (!save_dir.empty()) {
        saved.insert(saved.end(), step.begin(), step.end());
      }
      ++step_tokens;
      if (same || forced) {
        score.Add(rec.rows.data() + (P + g) * V, step.data(), V);
      }
      next = Argmax(step.data(), V);
    }
    if (!save_dir.empty()) {
      // Our own record in the reference layout: prompt rows, then the rows
      // of our continuation (scored or not), so two settings of this
      // reference can be compared with each other.
      std::unique_ptr<FILE, int (*)(FILE*)> f(
          std::fopen((save_dir + "/" + name + ".bin").c_str(), "wb"),
          &std::fclose);
      if (f) {
        const std::int32_t hdr[4] = {kMagic, static_cast<std::int32_t>(V),
                                     static_cast<std::int32_t>(P),
                                     static_cast<std::int32_t>(ours.size())};
        std::fwrite(hdr, sizeof(std::int32_t), 4, f.get());
        std::fwrite(rec.prompt.data(), sizeof(std::int32_t), P, f.get());
        std::fwrite(ours.data(), sizeof(std::int32_t), ours.size(), f.get());
        std::fwrite(logits.data(), sizeof(float), P * V, f.get());
        std::fwrite(saved.data(), sizeof(float), saved.size(), f.get());
      }
    }
    const bool identical = equal == rec.gen.size();
    prompts_identical += identical ? 1U : 0U;
    gen_equal_total += equal;
    gen_total += rec.gen.size();
    std::string ids;
    for (const auto t : ours) {
      ids += std::to_string(t) + ' ';
    }
    std::printf(
        "PROMPT %s: prompt %zu, rows %zu, top1 %zu/%zu, mean KL %.3e, max KL "
        "%.3e, max |dlogit| %.4g, continuation %zu/%zu %s\n",
        name.c_str(), P, score.rows, score.top1, score.rows, score.MeanKl(),
        score.kl_max, static_cast<double>(score.max_abs), equal, rec.gen.size(),
        identical ? "identical" : "DIFFERS");
    std::printf("  ours %s\n", ids.c_str());
    total.Merge(score);
  }
  const bool pass = total.top1 == total.rows && total.MeanKl() <= kMaxMeanKl &&
                    prompts_identical == names.size();
  std::printf(
      "RESULT G3 numerics %s scale-apps %u: rows %zu, top1 %zu/%zu, mean KL "
      "%.3e, max KL %.3e, max |dlogit| %.4g, continuations identical %zu/%zu "
      "(%zu/%zu tokens), prompt pass %.3f s/token, step %.3f s/token: %s\n",
      mode, opt.expert_scale_applications, total.rows, total.top1, total.rows,
      total.MeanKl(), total.kl_max, static_cast<double>(total.max_abs),
      prompts_identical, names.size(), gen_equal_total, gen_total,
      prompt_tokens == 0 ? 0.0 : prompt_seconds / prompt_tokens,
      step_tokens == 0 ? 0.0 : step_seconds / step_tokens,
      pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
