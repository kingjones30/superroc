// superroc_quant_rules_test — superroc-quant v0.5 rules,
// protect files, fork head flags, census, and manifest.
//
//   Part 1  in-process rule matching: exact/anchor/glob/substring + kinds.
//   Part 2  in-process protect-file parsing: comments, `RULE TYPE # why`,
//           unknown-type and malformed-line errors.
//   Part 3  in-process census helpers: family normalization (pinned to
//           gguf_census.py, quirk included) and per-type byte sizes.
//   Part 4  the built superroc-quant binary on a tiny deterministic BF16 synth:
//           =exact vs substring, first-match-wins, protect precedence and the
//           zero-match error (+ --protect-allow-unmatched), the fork head
//           flags (incl. tied-model no-op and --leave-output-tensor gating),
//           --tensor-type-trace, census text/JSON, and --manifest receipts.
//
// Usage: superroc_quant_rules_test <path-to-superroc-quant> [workdir]

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "census.hpp"
#include "gguf.hpp"
#include "rules.hpp"
#include "sha256.hpp"

namespace gqt = superroc::quant_tool;

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

std::string ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  Expect(!!f, "cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

void WriteFile(const std::string& path, const std::string& s) {
  std::ofstream f(path, std::ios::binary);
  Expect(!!f, "cannot write " + path);
  f << s;
}

// ---- Part 1: rule matching ----------------------------------------------
void Part1() {
  auto R = [](const std::string& spec) {
    return gqt::ParseRule(spec, (gqt::Type)8, "cli");
  };
  // The motivating case: substring `output.weight` hits
  // blk.N.attn_output.weight; `=output.weight` does not.
  gqt::Rule sub = R("output.weight");
  Expect(sub.kind == gqt::RuleKind::kSubstring, "P1: plain is substring");
  // The guide says that both cases of a type name are accepted.
  for (const auto& [name, type] : gqt::TypeNameTable()) {
    std::string other = name;
    for (char& c : other)
      c = static_cast<char>(std::islower(static_cast<unsigned char>(c))
                                ? std::toupper(static_cast<unsigned char>(c))
                                : std::tolower(static_cast<unsigned char>(c)));
    const auto it = gqt::TypeNameTable().find(other);
    Expect(it != gqt::TypeNameTable().end() && it->second == type,
           "P1: " + name + " has its other case");
  }
  Expect(sub.Matches("output.weight"), "P1: substring hits output");
  Expect(sub.Matches("blk.0.attn_output.weight"),
         "P1: substring hits attn_output");
  gqt::Rule ex = R("=output.weight");
  Expect(ex.kind == gqt::RuleKind::kExact, "P1: = is exact");
  Expect(ex.Matches("output.weight"), "P1: exact hits output");
  Expect(!ex.Matches("blk.0.attn_output.weight"),
         "P1: exact misses attn_output");
  Expect(!ex.Matches("output.weightx"), "P1: exact misses prefix");
  // Anchors.
  gqt::Rule pre = R("^blk.0.");
  Expect(pre.kind == gqt::RuleKind::kPrefix, "P1: ^ is prefix");
  Expect(pre.Matches("blk.0.attn_q.weight"), "P1: prefix hits blk.0");
  Expect(!pre.Matches("blk.10.attn_q.weight"), "P1: prefix misses blk.10");
  gqt::Rule suf = R("attn_k.weight$");
  Expect(suf.kind == gqt::RuleKind::kSuffix, "P1: $ is suffix");
  Expect(suf.Matches("blk.3.attn_k.weight"), "P1: suffix hits");
  Expect(!suf.Matches("blk.3.attn_k.weightx"), "P1: suffix misses");
  Expect(!suf.Matches("blk.3.xattn_k.weighty"), "P1: suffix misses 2");
  // Globs: '*' is any run within the one name (may cross dots, may be empty).
  gqt::Rule g1 = R("blk.*.ssm_alpha.weight");
  Expect(g1.kind == gqt::RuleKind::kGlob, "P1: * is glob");
  Expect(g1.Matches("blk.3.ssm_alpha.weight"), "P1: glob hits blk.3");
  Expect(g1.Matches("blk.12.ssm_alpha.weight"), "P1: glob hits blk.12");
  Expect(!g1.Matches("blk.3.ssm_beta.weight"), "P1: glob misses beta");
  Expect(!g1.Matches("blk.3.ssm_alpha.weightx"), "P1: glob is full-match");
  Expect(!g1.Matches("xblk.3.ssm_alpha.weight"), "P1: glob anchored front");
  gqt::Rule g2 = R("*ffn_gate_inp.weight");
  Expect(g2.Matches("blk.0.ffn_gate_inp.weight"), "P1: lead-star hits router");
  Expect(!g2.Matches("blk.0.ffn_gate_inp_shexp.weight"),
         "P1: lead-star misses shexp");
  gqt::Rule g3 = R("blk.*.attn_*");
  Expect(g3.Matches("blk.7.attn_qkv.weight"), "P1: two-star hits");
  Expect(!g3.Matches("blk.7.ffn_up.weight"), "P1: two-star misses");
  // Degenerate: '*' and '' match everything ('' is the pre-v0.5 `=Q8_0` form).
  Expect(R("*").Matches("anything.at.all"), "P1: star matches all");
  Expect(R("").Matches("anything.at.all"), "P1: empty matches all");
  // Anchors around a glob core are accepted (redundant: globs full-match).
  gqt::Rule g4 = R("^blk.*.weight$");
  Expect(g4.kind == gqt::RuleKind::kGlob, "P1: anchored glob is glob");
  Expect(g4.Matches("blk.3.attn_q.weight"), "P1: anchored glob hits");
  // '=' disables globbing.
  gqt::Rule g5 = R("=blk.*.weight");
  Expect(g5.kind == gqt::RuleKind::kExact, "P1: = disables glob");
  Expect(!g5.Matches("blk.3.attn_q.weight"), "P1: literal star misses");
  std::cout << "Part 1 rule matching PASS\n";
}

// ---- Part 2: protect files -----------------------------------------------
void Part2(const std::filesystem::path& dir) {
  const std::string pp = (dir / "p.txt").string();
  WriteFile(pp,
            "# qwen35 v0 (test)\n"
            "\n"
            "=output.weight Q6_K  # head: exact, never 4-bit\n"
            "*ssm_alpha.weight q8_0\n"
            "  *ssm_beta.weight\tQ8_0  # tab separated\n");
  auto rules = gqt::ParseProtectFile(pp);
  Expect(rules.size() == 3, "P2: three rules");
  Expect(rules[0].kind == gqt::RuleKind::kExact, "P2: rule 0 exact");
  Expect(rules[0].type == (gqt::Type)14, "P2: rule 0 Q6_K");
  Expect(rules[0].source == "protect:" + pp + ":3",
         "P2: rule 0 source, got " + rules[0].source);
  Expect(rules[1].kind == gqt::RuleKind::kGlob, "P2: rule 1 glob");
  Expect(rules[1].type == (gqt::Type)8, "P2: rule 1 q8_0 lower");
  Expect(rules[2].text == "*ssm_beta.weight", "P2: rule 2 text");
  const std::string bad = (dir / "bad.txt").string();
  WriteFile(bad, "=output.weight Q9_Z\n");
  bool threw = false;
  try {
    (void)gqt::ParseProtectFile(bad);
  } catch (const std::exception& e) {
    threw = true;
    Expect(std::string(e.what()).find("unknown type") != std::string::npos,
           "P2: unknown-type message");
  }
  Expect(threw, "P2: unknown type throws");
  WriteFile(bad, "lonelyrule\n");
  threw = false;
  try {
    (void)gqt::ParseProtectFile(bad);
  } catch (...) {
    threw = true;
  }
  Expect(threw, "P2: malformed line throws");
  std::cout << "Part 2 protect parsing PASS\n";
}

// ---- Part 3: census helpers -----------------------------------------------
void Part3() {
  Expect(gqt::CensusFamily("blk.12.attn_q.weight") == "blk.N.attn_q.weight",
         "P3: blk family");
  Expect(gqt::CensusFamily("token_embd.weight") == "token_embd.weight",
         "P3: plain family");
  // gguf_census.py quirk: the consumed trailing dot is not re-scanned.
  Expect(gqt::CensusFamily("a.1.2.b") == "a.#.2.b", "P3: numeric quirk");
  // Every CensusTensorBytes enum row, pinned against ggml's GGML_TYPE_SIZES
  // (repo ground truth: qfn_ggml_stubs.h). Each row: type, block elems, block
  // bytes. Probed with 3 rows so the row multiply is pinned too.
  struct TypeRow {
    gqt::Type t;
    const char* name;
    std::uint64_t be, bb;
  };
  const TypeRow kRows[] = {
      {0, "F32", 1, 4},
      {1, "F16", 1, 2},
      {2, "Q4_0", 32, 18},
      {3, "Q4_1", 32, 20},
      {6, "Q5_0", 32, 22},
      {7, "Q5_1", 32, 24},
      {8, "Q8_0", 32, 34},
      {9, "Q8_1", 32, 36},
      {10, "Q2_K", 256, 84},
      {11, "Q3_K", 256, 110},
      {12, "Q4_K", 256, 144},
      {13, "Q5_K", 256, 176},
      {14, "Q6_K", 256, 210},
      {15, "Q8_K", 256, 292},
      {16, "IQ2_XXS", 256, 66},
      {17, "IQ2_XS", 256, 74},
      {18, "IQ3_XXS", 256, 98},
      {19, "IQ1_S", 256, 50},
      {20, "IQ4_NL", 32, 18},
      {21, "IQ3_S", 256, 110},
      {22, "IQ2_S", 256, 82},
      {23, "IQ4_XS", 256, 136},
      {24, "I8", 1, 1},
      {25, "I16", 1, 2},
      {26, "I32", 1, 4},
      {27, "I64", 1, 8},
      {28, "F64", 1, 8},
      {29, "IQ1_M", 256, 56},
      {30, "BF16", 1, 2},
      {100, "ROCMFP4", 32, 18},
      {101, "ROCMFP4_FAST", 32, 17},
      {120, "G4_Q4", 32, 18},
      {121, "G4_Q4_FAST", 32, 17},
      // v0.8 (F3): ggml MXFP4-family layouts (qfn_ggml_stubs.h).
      {39, "MXFP4", 32, 17},
      {40, "NVFP4", 64, 18},
      {41, "Q1_0", 256, 36},
  };
  for (const auto& r : kRows) {
    bool known = false;
    const std::vector<std::uint64_t> dims = {r.be, 3};
    const std::uint64_t got = gqt::CensusTensorBytes(r.t, dims, &known);
    Expect(known && got == r.bb * 3,
           std::string("P3: ") + r.name + " bytes, got " + std::to_string(got));
    Expect(gqt::CensusTypeName(r.t) == r.name,
           std::string("P3: ") + r.name + " name");
  }
  bool known = false;
  (void)gqt::CensusTensorBytes(31, {32, 8}, &known);
  Expect(!known, "P3: Q8_0_ROCMFPX unknown layout");
  // v0.8 (F3): id 32 is not MXFP4 (no header in 1194fea defines it) -- it is
  // the generic T32 and keeps the offset-differencing fallback.
  (void)gqt::CensusTensorBytes(32, {32, 8}, &known);
  Expect(!known, "P3: T32 unknown layout");
  Expect(gqt::CensusTypeName((gqt::Type)32) == "T32", "P3: T32 name");
  (void)gqt::CensusTensorBytes(2, {33, 8}, &known);
  Expect(!known, "P3: unaligned ne0 falls back to diffing");
  // The reader/writer size helpers for the K-quant types community files
  // carry: Q3_K and Q4_K blocks are 110/144 bytes per 256 elements, and the
  // row size multiplies the block count (512 elements = 2 blocks).
  Expect(gqt::BlockBytes(11) == 110 && gqt::BlockElems(11) == 256 &&
             gqt::RowSize(11, 512) == 220 && gqt::TypeName(11) == "Q3_K",
         "P3: Q3_K block bytes");
  Expect(gqt::BlockBytes(12) == 144 && gqt::BlockElems(12) == 256 &&
             gqt::RowSize(12, 512) == 288 && gqt::TypeName(12) == "Q4_K",
         "P3: Q4_K block bytes");
  // RowSize refuses a row that is not a whole number of blocks.
  bool threw = false;
  try {
    (void)gqt::RowSize(12, 255);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Expect(threw, "P3: Q4_K partial block rejected");
  std::cout << "Part 3 census helpers PASS\n";
}

// ---- Part 4: the binary on a tiny deterministic synth ----------------------
gqt::KvValue KvStr(const std::string& s) {
  gqt::KvValue v;
  v.type = gqt::ValType::kString;
  v.str = s;
  return v;
}
gqt::KvValue KvU32(std::uint32_t x) {
  gqt::KvValue v;
  v.type = gqt::ValType::kUint32;
  v.scalar_bytes.assign((std::uint8_t*)&x, (std::uint8_t*)&x + 4);
  return v;
}

// Tiny BF16 source. ne0=256 for the head pair (Q6_K/Q5_K need %256==0 when a
// head flag or rule selects them: no shape fallback there, like the fork);
// ne0=32 everywhere else (ROC/Q8_0 need %32==0).
std::string MakeSynth(const std::filesystem::path& dir, const std::string& leaf,
                      bool with_output) {
  gqt::GgufFile src;
  src.alignment = 32;
  src.kv.emplace_back("general.architecture", KvStr("qwen35"));
  src.kv.emplace_back("qwen35.block_count", KvU32(2));
  auto add = [&](const std::string& name, std::vector<std::uint64_t> dims) {
    gqt::GgufTensor t;
    t.name = name;
    t.dims = std::move(dims);
    t.type = 30;  // BF16 source
    std::uint64_t nelem = 1;
    for (auto d : t.dims)
      nelem *= d;
    for (std::uint64_t k = 0; k < nelem; ++k) {
      // Deterministic sane values in [-1, 1): the k-quant encoders assert on
      // huge magnitudes, and garbage BF16 patterns trip them.
      float v = (float)((k * 2654435761u) % 2000) / 1000.0f - 1.0f + 0.0005f;
      std::uint32_t u;
      std::memcpy(&u, &v, 4);
      std::uint16_t h = (std::uint16_t)(u >> 16);
      t.raw.push_back((std::uint8_t)(h & 0xFF));
      t.raw.push_back((std::uint8_t)(h >> 8));
    }
    t.size_bytes = t.raw.size();
    src.tensors.push_back(std::move(t));
  };
  add("blk.0.attn_q.weight", {32, 32});
  add("blk.0.attn_output.weight", {32, 32});
  add("blk.0.ssm_alpha.weight", {32, 8});
  add("blk.1.ssm_alpha.weight", {32, 8});
  add("blk.0.ffn_gate_inp.weight", {32, 8});  // router: 2-D, gate-blocked
  add("token_embd.weight", {256, 8});
  if (with_output)
    add("output.weight", {256, 8});
  add("output_norm.weight", {32});  // 1-D: never quantized
  std::vector<gqt::Type> types(src.tensors.size(), 30);
  std::vector<std::vector<std::uint8_t>> payloads;
  for (auto& t : src.tensors)
    payloads.push_back(t.raw);
  const std::string p = (dir / leaf).string();
  gqt::WriteGguf(p, src, types, payloads, /*ftype=*/0, {});
  return p;
}

std::map<std::string, gqt::Type> OutTypes(const std::string& path) {
  std::map<std::string, gqt::Type> m;
  gqt::GgufFile f = gqt::LoadGgufHeaderOnly(path);
  for (auto& t : f.tensors)
    m[t.name] = t.type;
  return m;
}

int Run(const std::string& cmd) {
  return std::system(cmd.c_str());
}

// Decoded exit code (-1 when killed by a signal): distinguishes exit 2 from
// an abort, which plain `system()` nonzero cannot.
int ExitCode(const std::string& cmd) {
  const int st = std::system(cmd.c_str());
  if (WIFEXITED(st))
    return WEXITSTATUS(st);
  return -1;
}

// A synth carrying a non-writable type (Q4_K), like the stock reference
// quants the formula censuses. Payload content is filler: the census reads
// the header only, but the size must be the true layout (144 B/block).
std::string MakeQ4KSynth(const std::filesystem::path& dir,
                         const std::string& leaf) {
  gqt::GgufFile src;
  src.alignment = 32;
  src.kv.emplace_back("general.architecture", KvStr("qwen35"));
  src.kv.emplace_back("qwen35.block_count", KvU32(2));
  gqt::GgufTensor t;
  t.name = "blk.0.attn_q.weight";
  t.dims = {256, 4};
  t.type = 30;
  src.tensors.push_back(t);
  std::vector<std::vector<std::uint8_t>> payloads(1);
  payloads[0].assign(4 * 144, 0);
  const std::string p = (dir / leaf).string();
  gqt::WriteGguf(p, src, {(gqt::Type)12}, payloads, /*ftype=*/0, {});
  return p;
}

void Part4(const std::string& superroc_quant,
           const std::filesystem::path& dir) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string src = MakeSynth(dir, "synth-bf16.gguf", true);
  const std::string log = (dir / "q.log").string();
  auto q = [&](const std::string& out, const std::string& opts) {
    return Run(Q + " " + opts + " \"" + src + "\" \"" + out +
               "\" STRIX 2 > \"" + log + "\" 2>&1");
  };

  // =exact hits output only; the recipe keeps attn_output at 101 on STRIX.
  {
    const std::string o = (dir / "exact.gguf").string();
    Expect(q(o, "--tensor-type =output.weight=Q6_K") == 0, "P4: exact run");
    auto t = OutTypes(o);
    Expect(t["output.weight"] == (gqt::Type)14, "P4: exact output Q6_K");
    Expect(t["blk.0.attn_output.weight"] == (gqt::Type)101,
           "P4: exact leaves attn_output at recipe");
  }
  // Plain substring keeps the legacy meaning: output.weight hits both.
  {
    const std::string o = (dir / "sub.gguf").string();
    Expect(q(o, "--tensor-type output.weight=Q8_0") == 0, "P4: substring run");
    auto t = OutTypes(o);
    Expect(t["output.weight"] == (gqt::Type)8, "P4: substring output Q8_0");
    Expect(t["blk.0.attn_output.weight"] == (gqt::Type)8,
           "P4: substring also hits attn_output");
  }
  // First matching rule wins (CLI order).
  {
    const std::string o = (dir / "first.gguf").string();
    Expect(
        q(o, "--tensor-type attn_q=Q8_0 --tensor-type attn=Q4_0 --dry-run") ==
            0,
        "P4: first-match run");
    // dry-run writes nothing; re-run for real to read types.
    Expect(q(o, "--tensor-type attn_q=Q8_0 --tensor-type attn=Q4_0") == 0,
           "P4: first-match run 2");
    auto t = OutTypes(o);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)8, "P4: first rule wins");
    Expect(t["blk.0.attn_output.weight"] == (gqt::Type)2,
           "P4: second rule takes the rest");
  }
  // v0.6: --dry-run prints a real run's table exactly (sizes only, no
  // encode), and writes nothing.
  {
    const std::string o = (dir / "dryeq.gguf").string();
    const std::string dry_tab = (dir / "dryeq-dry.txt").string();
    const std::string real_tab = (dir / "dryeq-real.txt").string();
    const std::string opts =
        "--tensor-type attn_q=Q8_0 --tensor-type attn=Q4_0";
    Expect(Run(Q + " " + opts + " --dry-run \"" + src + "\" \"" + o +
               "\" STRIX 2 > \"" + dry_tab + "\" 2> \"" + log + "\"") == 0,
           "P4: dry-run table run");
    Expect(!std::filesystem::exists(o), "P4: dry-run writes nothing");
    Expect(Run(Q + " " + opts + " \"" + src + "\" \"" + o + "\" STRIX 2 > \"" +
               real_tab + "\" 2> \"" + log + "\"") == 0,
           "P4: dry-run real run");
    Expect(ReadFile(dry_tab) == ReadFile(real_tab),
           "P4: dry-run table == real-run table");
  }
  // v0.6: --dry-run is header-only (no tensor
  // reads, no hashing), so with --manifest it records sizes without sha256
  // and says so in the JSON.
  {
    const std::string o = (dir / "drym.gguf").string();
    const std::string dm = (dir / "drym.json").string();
    Expect(Run(Q + " --dry-run --manifest \"" + dm + "\" \"" + src + "\" \"" +
               o + "\" STRIX 2 > \"" + log + "\" 2>&1") == 0,
           "P4: dry-manifest run");
    Expect(!std::filesystem::exists(o), "P4: dry-manifest writes no GGUF");
    const std::string mj = ReadFile(dm);
    Expect(mj.find("\"sha256\": null") != std::string::npos,
           "P4: dry-manifest null sha");
    Expect(mj.find("\"hash_note\"") != std::string::npos,
           "P4: dry-manifest note");
    Expect(mj.find("\"hash_seconds\": 0.00") != std::string::npos,
           "P4: dry-manifest zero hash");
    Expect(mj.find("\"output\": null") != std::string::npos,
           "P4: dry-manifest null output");
    Expect(mj.find("\"bytes\": " + std::to_string(std::filesystem::file_size(
                                       src))) != std::string::npos,
           "P4: dry-manifest stat size");
  }
  // --protect applies BEFORE --tensor-type; globs; router unlock.
  {
    const std::string pf = (dir / "p.txt").string();
    WriteFile(pf,
              "=output.weight Q8_0  # beats the CLI rule below\n"
              "*ssm_alpha.weight Q8_0\n"
              "*ffn_gate_inp.weight Q8_0\n");
    const std::string o = (dir / "prot.gguf").string();
    Expect(
        q(o, "--protect \"" + pf + "\" --tensor-type =output.weight=Q6_K") == 0,
        "P4: protect run: " + ReadFile(log));
    auto t = OutTypes(o);
    Expect(t["output.weight"] == (gqt::Type)8, "P4: protect beats CLI");
    Expect(t["blk.0.ssm_alpha.weight"] == (gqt::Type)8 &&
               t["blk.1.ssm_alpha.weight"] == (gqt::Type)8,
           "P4: protect glob hits both ssm_alpha");
    Expect(t["blk.0.ffn_gate_inp.weight"] == (gqt::Type)8,
           "P4: protect unlocks the router");
    Expect(t["output_norm.weight"] == (gqt::Type)30, "P4: 1-D kept");
  }
  // A protect rule matching zero tensors is an error; --protect-allow-
  // unmatched relaxes it with a printed notice.
  {
    const std::string pf = (dir / "pz.txt").string();
    WriteFile(pf, "*no_such_family.weight Q8_0\n");
    const std::string o = (dir / "pz.gguf").string();
    Expect(q(o, "--protect \"" + pf + "\"") != 0,
           "P4: unmatched protect fails");
    Expect(ReadFile(log).find("matched 0 tensors") != std::string::npos,
           "P4: unmatched message");
    Expect(q(o, "--protect \"" + pf + "\" --protect-allow-unmatched") == 0,
           "P4: unmatched allowed");
    Expect(ReadFile(log).find("--protect-allow-unmatched") != std::string::npos,
           "P4: allowed notice");
  }
  // Fork head flags: exact names, recorded provenance, trace text.
  {
    const std::string o = (dir / "head.gguf").string();
    Expect(q(o,
             "--output-tensor-type Q6_K --token-embedding-type Q8_0 "
             "--tensor-type-trace --manifest \"" +
                 (dir / "m.json").string() + "\"") == 0,
           "P4: head run: " + ReadFile(log));
    auto t = OutTypes(o);
    Expect(t["output.weight"] == (gqt::Type)14, "P4: head output Q6_K");
    Expect(t["token_embd.weight"] == (gqt::Type)8, "P4: head embd Q8_0");
    Expect(t["blk.0.attn_output.weight"] == (gqt::Type)101,
           "P4: head flag misses attn_output");
    const std::string tab = ReadFile(log);
    Expect(tab.find("output.weight") != std::string::npos &&
               tab.find("via --output-tensor-type") != std::string::npos,
           "P4: trace shows the head flag");
    Expect(tab.find("via recipe") != std::string::npos,
           "P4: trace shows recipe");
    gqt::GgufFile f = gqt::LoadGgufHeaderOnly(o);
    bool found_out = false, found_tok = false;
    for (auto& [k, v] : f.kv) {
      if (k == "superroc.quant.output_tensor_type" && v.str == "Q6_K")
        found_out = true;
      if (k == "superroc.quant.token_embedding_type" && v.str == "Q8_0")
        found_tok = true;
    }
    Expect(found_out && found_tok, "P4: head provenance keys");
    // Manifest: inputs/output sha + bytes, rules, families, wall time.
    const std::string mj = ReadFile((dir / "m.json").string());
    std::uint64_t inb = 0;
    const std::string insha = gqt::Sha256File(src, &inb);
    std::uint64_t outb = 0;
    const std::string outsha = gqt::Sha256File(o, &outb);
    Expect(mj.find(insha) != std::string::npos, "P4: manifest input sha");
    Expect(mj.find(outsha) != std::string::npos, "P4: manifest output sha");
    Expect(mj.find("\"bytes\": " + std::to_string(inb)) != std::string::npos,
           "P4: manifest input bytes");
    Expect(mj.find("\"recipe\": \"STRIX\"") != std::string::npos,
           "P4: manifest recipe");
    Expect(mj.find("\"wall_seconds\"") != std::string::npos,
           "P4: manifest wall");
    Expect(mj.find("\"blk.N.ssm_alpha.weight\"") != std::string::npos,
           "P4: manifest families");
  }
  // Head flag beats rules (fork order); --leave-output-tensor gates the head
  // flag (fork-exact) while a CLI rule still bypasses the gate (superroc).
  {
    const std::string o = (dir / "h2.gguf").string();
    Expect(
        q(o, "--output-tensor-type Q5_K --tensor-type =output.weight=Q6_K") ==
            0,
        "P4: head-beats-rule run");
    Expect(OutTypes(o)["output.weight"] == (gqt::Type)13,
           "P4: head beats rule");
    const std::string o2 = (dir / "h3.gguf").string();
    Expect(q(o2, "--leave-output-tensor --output-tensor-type Q6_K") == 0,
           "P4: leave run");
    Expect(OutTypes(o2)["output.weight"] == (gqt::Type)30,
           "P4: leave gates the head flag");
    const std::string o3 = (dir / "h4.gguf").string();
    Expect(
        q(o3, "--leave-output-tensor --tensor-type =output.weight=Q6_K") == 0,
        "P4: leave+rule run");
    Expect(OutTypes(o3)["output.weight"] == (gqt::Type)14,
           "P4: CLI rule bypasses leave");
  }
  // Tied model (no output.weight): --output-tensor-type warns and is a no-op;
  // --token-embedding-type still applies.
  {
    const std::string tied = MakeSynth(dir, "tied-bf16.gguf", false);
    const std::string o = (dir / "tied.gguf").string();
    const std::string cmd = Q + " --output-tensor-type Q8_0 \"" + tied +
                            "\" \"" + o + "\" LEAN 2 > \"" + log + "\" 2>&1";
    Expect(Run(cmd) == 0, "P4: tied run");
    Expect(ReadFile(log).find("no-op") != std::string::npos,
           "P4: tied warning");
    auto t = OutTypes(o);
    Expect(t["token_embd.weight"] == (gqt::Type)13,
           "P4: tied embd keeps recipe Q5_K, got " +
               gqt::TypeName(t["token_embd.weight"]));
    const std::string cmd2 = Q +
                             " --output-tensor-type Q8_0 "
                             "--token-embedding-type Q8_0 \"" +
                             tied + "\" \"" + o + "\" LEAN 2 > \"" + log +
                             "\" 2>&1";
    Expect(Run(cmd2) == 0, "P4: tied run 2");
    Expect(OutTypes(o)["token_embd.weight"] == (gqt::Type)8,
           "P4: tied embd takes the token flag");
  }
  // Census: text fields and JSON keys (prot.gguf has the Q8_0 ssm pair,
  // head.gguf the Q6_K output).
  {
    const std::string clog = (dir / "c.log").string();
    Expect(Run(Q + " census \"" + (dir / "prot.gguf").string() + "\" > \"" +
               clog + "\" 2>&1") == 0,
           "P4: census run");
    const std::string c = ReadFile(clog);
    Expect(c.find("arch=qwen35") != std::string::npos, "P4: census arch");
    Expect(c.find("tensors=8") != std::string::npos, "P4: census count");
    Expect(c.find("block_count=2") != std::string::npos, "P4: census hyper");
    Expect(c.find("blk.N.ssm_alpha.weight") != std::string::npos &&
               c.find("Q8_0 x2") != std::string::npos,
           "P4: census family row");
    Expect(Run(Q + " census \"" + (dir / "head.gguf").string() + "\" > \"" +
               clog + "\" 2>&1") == 0,
           "P4: census run 2");
    const std::string c2 = ReadFile(clog);
    Expect(c2.find("output.weight") != std::string::npos &&
               c2.find("Q6_K x1") != std::string::npos,
           "P4: census head row");
    Expect(c2.find("superroc.quant.tool = superroc-quant 0.10") !=
               std::string::npos,
           "P4: census provenance");
    Expect(c2.find("BPW=") != std::string::npos, "P4: census BPW");
    Expect(Run(Q + " census \"" + (dir / "head.gguf").string() +
               "\" --json > \"" + clog + "\" 2>&1") == 0,
           "P4: census json run");
    const std::string j = ReadFile(clog);
    Expect(j.find("\"bpw\"") != std::string::npos, "P4: json bpw");
    Expect(j.find("\"types_2d\"") != std::string::npos, "P4: json types");
    Expect(j.find("\"provenance\"") != std::string::npos, "P4: json prov");
  }
  // Census of a file with a non-writable type (Q4_K) succeeds
  // and sizes it at 144 B/block; F5: a missing file exits 2, never aborts.
  {
    const std::string qs = MakeQ4KSynth(dir, "q4k.gguf");
    const std::string qlog = (dir / "q4k.log").string();
    // NOTE: run first, THEN read the log (C++ argument order is unspecified,
    // so ReadFile must not sit in the same Expect as the command itself).
    const int qrc =
        ExitCode(Q + " census \"" + qs + "\" > \"" + qlog + "\" 2>&1");
    Expect(qrc == 0, "P4: census Q4_K rc 0: " + ReadFile(qlog));
    const std::string c = ReadFile(qlog);
    Expect(c.find("Q4_K x1") != std::string::npos, "P4: census Q4_K row");
    Expect(c.find("bytes=576") != std::string::npos,
           "P4: census Q4_K 144 B/block");
    const std::string mlog = (dir / "q4k-miss.log").string();
    Expect(ExitCode(Q + " census \"" + (dir / "nope.gguf").string() +
                    "\" > \"" + mlog + "\" 2>&1") == 2,
           "P4: census missing rc 2");
    Expect(ReadFile(mlog).find("cannot open") != std::string::npos,
           "P4: census missing message");
  }
  // v0.8 (F4 note): Q5_1 is nameable end to end (the encoder and the recipe
  // fallback already knew it; only the CLI table did not).
  {
    const std::string o = (dir / "q51.gguf").string();
    // NOTE: run first, THEN read the log (C++ argument order is unspecified).
    const int q51rc = q(o, "--tensor-type =blk.0.attn_q.weight=Q5_1");
    Expect(q51rc == 0, "P4: Q5_1 run: " + ReadFile(log));
    Expect(OutTypes(o)["blk.0.attn_q.weight"] == (gqt::Type)7,
           "P4: Q5_1 named type applied");
  }
  // v0.8 (F3): the census text says when a size came from offset
  // differencing (unknown-layout id 32, now the generic T32); a fully-known
  // file carries no such line.
  {
    gqt::GgufFile src;
    src.alignment = 32;
    src.kv.emplace_back("general.architecture", KvStr("qwen35"));
    src.kv.emplace_back("qwen35.block_count", KvU32(2));
    gqt::GgufTensor t;
    t.name = "blk.0.mystery.weight";
    t.dims = {32, 8};
    t.type = 30;
    src.tensors.push_back(t);
    std::vector<std::vector<std::uint8_t>> payloads(1);
    payloads[0].assign(64, 0);
    const std::string tp = (dir / "t32.gguf").string();
    gqt::WriteGguf(tp, src, {(gqt::Type)32}, payloads, /*ftype=*/0, {});
    const std::string tlog = (dir / "t32.log").string();
    // NOTE: run first, THEN read the log (C++ argument order is unspecified;
    // gcc evaluates ReadFile first and fails on the missing file).
    const int t32rc =
        ExitCode(Q + " census \"" + tp + "\" > \"" + tlog + "\" 2>&1");
    Expect(t32rc == 0, "P4: census T32 rc 0: " + ReadFile(tlog));
    const std::string c = ReadFile(tlog);
    Expect(c.find("T32 x1") != std::string::npos, "P4: census T32 row");
    Expect(c.find("sizes from offset differencing (alignment padding "
                  "included): blk.0.mystery.weight") != std::string::npos,
           "P4: census offset-diff line");
    const std::string hlog = (dir / "t32-head.log").string();
    Expect(Run(Q + " census \"" + (dir / "head.gguf").string() + "\" > \"" +
               hlog + "\" 2>&1") == 0,
           "P4: census head rerun");
    Expect(ReadFile(hlog).find("offset differencing") == std::string::npos,
           "P4: no offset-diff line for fully-known files");
  }
  std::cout << "Part 4 binary end-to-end PASS\n";
}

// ---- Part FQ1: threads default, input hashes, like/types, reuse ----
void PartFQ1(const std::string& superroc_quant,
             const std::filesystem::path& dir) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string src = MakeSynth(dir, "fq1-bf16.gguf", true);
  const std::string log = (dir / "fq1.log").string();

  // Part 1: default threads = hardware_concurrency, printed as threads=N.
  {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0)
      hc = 1;
    const std::string o1 = (dir / "fq1-t1.gguf").string();
    Expect(Run(Q + " \"" + src + "\" \"" + o1 + "\" FAST > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: default-threads run");
    std::string lg = ReadFile(log);
    Expect(lg.find("threads=" + std::to_string(hc)) != std::string::npos,
           "FQ1: default threads=" + std::to_string(hc) + ", got: " + lg);
    const std::string o2 = (dir / "fq1-t2.gguf").string();
    Expect(Run(Q + " \"" + src + "\" \"" + o2 + "\" FAST 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: explicit-threads run");
    Expect(ReadFile(log).find("threads=2") != std::string::npos,
           "FQ1: explicit threads=2");
    Expect(ReadFile(o1) == ReadFile(o2), "FQ1: threads do not change bytes");
  }

  // --sampling: what the maker recommends stands in the file, as the number
  // types a reader expects; anything else than a known KEY=NUMBER is refused.
  {
    const auto value = [](const std::string& file, const std::string& key,
                          std::uint32_t type) {
      const auto at = file.find(key);
      std::array<char, 8> field{};
      if (at == std::string::npos ||
          file.find(key, at + 1) != std::string::npos)
        return std::string("missing or twice");
      file.copy(field.data(), field.size(), at + key.size());
      std::uint32_t stored = 0;
      std::memcpy(&stored, field.data(), sizeof stored);
      if (stored != type)
        return "type " + std::to_string(stored);
      return std::string(field.data() + 4, 4);
    };
    const auto bytes = [](auto x) {
      static_assert(sizeof x == 4);
      std::string s(4, '\0');
      std::memcpy(s.data(), &x, 4);
      return s;
    };
    const std::string first = (dir / "sampling-1.gguf").string();
    const std::string second = (dir / "sampling-2.gguf").string();
    Expect(Run(Q +
               " --sampling temp=0.7 --sampling top_p=0.95 --sampling "
               "top_k=20 \"" +
               src + "\" \"" + first + "\" FAST 2 > \"" + log + "\" 2>&1") == 0,
           "sampling: run");
    const std::string one = ReadFile(first);
    Expect(value(one, "general.sampling.temp", 6) == bytes(0.7F),
           "sampling: temp");
    Expect(value(one, "general.sampling.top_p", 6) == bytes(0.95F),
           "sampling: top_p");
    Expect(value(one, "general.sampling.top_k", 5) == bytes(std::int32_t{20}),
           "sampling: top_k");
    for (const char* bad : {"temp=", "temp=warm", "=1", "nope", "heat=1"})
      Expect(ExitCode(Q + " --sampling " + bad + " \"" + src + "\" \"" +
                      second + "\" FAST 2 > \"" + log + "\" 2>&1") == 2,
             std::string("sampling: refuses ") + bad);
    Expect(!std::filesystem::exists(second),
           "sampling: a refused run writes no file");
  }

  // Part 3: --input-sha256, cache, --rehash (manifest source fields).
  {
    const std::string cache_home = (dir / "cachehome").string();
    std::filesystem::create_directories(cache_home);
    const std::string o = (dir / "fq1-h.gguf").string();
    const std::string m1 = (dir / "fq1-h1.json").string();
    // First run hashes (source hashed) and populates the cache.
    Expect(Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q + " --manifest \"" +
               m1 + "\" \"" + src + "\" \"" + o + "\" FAST 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: hash run: " + ReadFile(log));
    std::string mj = ReadFile(m1);
    Expect(mj.find("\"source\": \"hashed\"") != std::string::npos,
           "FQ1: hashed source");
    // Second run hits the cache (no hashing).
    const std::string m2 = (dir / "fq1-h2.json").string();
    const std::string o2 = (dir / "fq1-hb.gguf").string();
    Expect(Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q + " --manifest \"" +
               m2 + "\" \"" + src + "\" \"" + o2 + "\" FAST 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: cache run");
    Expect(ReadFile(m2).find("\"source\": \"cache\"") != std::string::npos,
           "FQ1: cache source");
    // --input-sha256 supplies the value (source given, no hashing).
    const std::string given = (dir / "given.sha").string();
    Expect(Run("sha256sum \"" + src + "\" | sed 's| .*|  " +
               std::filesystem::path(src).filename().string() + "|' > \"" +
               given + "\"") == 0,
           "FQ1: sha256sum");
    const std::string m3 = (dir / "fq1-h3.json").string();
    const std::string o3 = (dir / "fq1-hc.gguf").string();
    Expect(Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q + " --manifest \"" +
               m3 + "\" --input-sha256 \"" + given + "\" \"" + src + "\" \"" +
               o3 + "\" FAST 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: given run: " + ReadFile(log));
    Expect(ReadFile(m3).find("\"source\": \"given\"") != std::string::npos,
           "FQ1: given source");
    // --rehash ignores both (back to hashed).
    const std::string m4 = (dir / "fq1-h4.json").string();
    const std::string o4 = (dir / "fq1-hd.gguf").string();
    Expect(Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q + " --manifest \"" +
               m4 + "\" --input-sha256 \"" + given + "\" --rehash \"" + src +
               "\" \"" + o4 + "\" FAST 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: rehash run");
    Expect(ReadFile(m4).find("\"source\": \"hashed\"") != std::string::npos,
           "FQ1: rehash source");
    Expect(ReadFile(o) == ReadFile(o3), "FQ1: given sha, same bytes");
  }

  // Part 4: --like (gguf + tsv), donor fallback, missing exits 2, override
  // wins, `types` subcommand.
  {
    const std::string ref = (dir / "fq1-ref.gguf").string();
    Expect(Run(Q + " \"" + src + "\" \"" + ref + "\" FAST 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: like ref build");
    // types subcommand prints the tsv --like accepts.
    const std::string tsv = (dir / "fq1-ref.tsv").string();
    Expect(Run(Q + " types \"" + ref + "\" > \"" + tsv + "\" 2> \"" + log +
               "\"") == 0,
           "FQ1: types run: " + ReadFile(log));
    std::string tt = ReadFile(tsv);
    Expect(tt.find("#file_type\t") != std::string::npos, "FQ1: types ftype");
    Expect(tt.find("blk.0.attn_q.weight\t") != std::string::npos,
           "FQ1: types entry");
    // --like REF.gguf with recipe omitted derives the recipe.
    const std::string o1 = (dir / "fq1-like1.gguf").string();
    Expect(Run(Q + " --dry-run \"" + src + "\" \"" + o1 + "\" --like \"" + ref +
               "\" 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: like gguf dry: " + ReadFile(log));
    // --like TSV likewise.
    const std::string o2 = (dir / "fq1-like2.gguf").string();
    Expect(Run(Q + " --dry-run \"" + src + "\" \"" + o2 + "\" --like \"" + tsv +
               "\" 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: like tsv dry");
    // Every file type a reference can carry names a recipe the tool knows.
    const std::string body = tt.substr(tt.find('\n') + 1);
    for (int ft = 100; ft <= 106; ++ft) {
      const std::string ftsv =
          (dir / ("fq1-ft" + std::to_string(ft) + ".tsv")).string();
      WriteFile(ftsv, "#file_type\t" + std::to_string(ft) + "\n" + body);
      Expect(
          Run(Q + " --dry-run \"" + src + "\" \"" + o2 + "\" --like \"" + ftsv +
              "\" 2 > \"" + log + "\" 2>&1") == 0,
          "FQ1: like file_type " + std::to_string(ft) + ": " + ReadFile(log));
    }
    // --tensor-type wins over --like.
    const std::string o3 = (dir / "fq1-like3.gguf").string();
    Expect(Run(Q +
               " --dry-run --tensor-type-trace --tensor-type "
               "=blk.0.attn_q.weight=Q8_0 \"" +
               src + "\" \"" + o3 + "\" --like \"" + tsv + "\" 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: like override dry");
    Expect(ReadFile(log).find("via rule") != std::string::npos,
           "FQ1: override wins");
    // Donor fallback: drop a blk.1 entry, expect a printed donor notice.
    std::string slim;
    {
      std::istringstream in(tt);
      std::string line;
      while (std::getline(in, line)) {
        if (line.find("blk.1.ssm_alpha.weight\t") == 0)
          continue;
        slim += line + "\n";
      }
    }
    const std::string slim_p = (dir / "fq1-slim.tsv").string();
    WriteFile(slim_p, slim);
    Expect(Run(Q + " --dry-run \"" + src + "\" \"" + o1 + "\" --like \"" +
               slim_p + "\" 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: like donor dry: " + ReadFile(log));
    Expect(
        ReadFile(log).find("blk.1.ssm_alpha.weight") != std::string::npos &&
            ReadFile(log).find("blk.0.ssm_alpha.weight") != std::string::npos,
        "FQ1: donor printed");
    // Missing with no lower donor exits 2 naming the tensor.
    std::string slow;
    {
      std::istringstream in(tt);
      std::string line;
      while (std::getline(in, line)) {
        if (line.find("blk.0.") == 0)
          continue;
        slow += line + "\n";
      }
    }
    const std::string slow_p = (dir / "fq1-slow.tsv").string();
    WriteFile(slow_p, slow);
    Expect(ExitCode(Q + " --dry-run \"" + src + "\" \"" + o1 + "\" --like \"" +
                    slow_p + "\" 2 > \"" + log + "\" 2>&1") == 2,
           "FQ1: like missing exits 2");
    Expect(ReadFile(log).find("blk.0.") != std::string::npos,
           "FQ1: like missing names tensor");
  }

  // Part 5: --reuse copies byte-identically; manifest always written with
  // an encoder id; --no-manifest disables it.
  {
    const std::string prev = (dir / "fq1-prev.gguf").string();
    Expect(Run(Q + " \"" + src + "\" \"" + prev + "\" FAST 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ1: reuse prev build");
    // Default manifest was written beside the output.
    Expect(std::filesystem::exists(prev + ".manifest.json"),
           "FQ1: default manifest");
    Expect(ReadFile(prev + ".manifest.json").find("\"encoder\"") !=
               std::string::npos,
           "FQ1: encoder id");
    const std::string full = (dir / "fq1-full.gguf").string();
    Expect(Run(Q + " --tensor-type =blk.0.attn_q.weight=Q8_0 \"" + src +
               "\" \"" + full + "\" FAST 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: reuse full build");
    const std::string re = (dir / "fq1-re.gguf").string();
    Expect(Run(Q + " --reuse \"" + prev +
               "\" --tensor-type "
               "=blk.0.attn_q.weight=Q8_0 \"" +
               src + "\" \"" + re + "\" FAST 2 > \"" + log + "\" 2>&1") == 0,
           "FQ1: reuse run: " + ReadFile(log));
    Expect(ReadFile(log).find("reused ") != std::string::npos,
           "FQ1: reuse printed");
    Expect(ReadFile(re) == ReadFile(full), "FQ1: reuse byte-identical");
    // --no-manifest disables the default.
    const std::string nm = (dir / "fq1-nm.gguf").string();
    std::filesystem::remove(nm + ".manifest.json");
    Expect(Run(Q + " --no-manifest \"" + src + "\" \"" + nm + "\" FAST 2 > \"" +
               log + "\" 2>&1") == 0,
           "FQ1: no-manifest run");
    Expect(!std::filesystem::exists(nm + ".manifest.json"),
           "FQ1: no manifest file");
  }

  std::cout << "Part FQ1 (threads/hashes/like/reuse) PASS\n";
}

// ---- Part FQ3: provenance, seconds, verify-manifest ----
void PartFQ3(const std::string& superroc_quant,
             const std::filesystem::path& dir) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string src = MakeSynth(dir, "fq3-bf16.gguf", true);
  const std::string log = (dir / "fq3.log").string();
  auto q = [&](const std::string& out, const std::string& opts) {
    return Run(Q + " " + opts + " \"" + src + "\" \"" + out +
               "\" STRIX 2 > \"" + log + "\" 2>&1");
  };

  // 1. Flag accepted: KV stored after the tool keys, in command-line order,
  // with the exact values; manifest lists them under "provenance" and in
  // "quant_keys".
  {
    const std::string o = (dir / "fq3-p.gguf").string();
    const std::string m = (dir / "fq3-p.json").string();
    // NOTE: run first, THEN read the log (C++ argument order is unspecified).
    int fq3prc = q(o, "--manifest \"" + m +
                          "\" --provenance z.last=1 --provenance a.first=2");
    Expect(fq3prc == 0, "FQ3: provenance run: " + ReadFile(log));
    gqt::GgufFile f = gqt::LoadGgufHeaderOnly(o);
    std::vector<std::string> qkeys;
    std::map<std::string, std::string> qvals;
    for (auto& [k, v] : f.kv) {
      if (k.rfind("superroc.quant.", 0) == 0) {
        qkeys.push_back(k);
        if (v.type == gqt::ValType::kString)
          qvals[k] = v.str;
      }
    }
    Expect(qkeys.size() >= 5, "FQ3: quant key count");
    Expect(qkeys[0] == "superroc.quant.tool", "FQ3: tool first");
    Expect(qkeys[1] == "superroc.quant.recipe", "FQ3: recipe second");
    Expect(qkeys[2] == "superroc.quant.format_version", "FQ3: version third");
    Expect(qkeys[qkeys.size() - 2] == "superroc.quant.z.last",
           "FQ3: provenance order 1");
    Expect(qkeys[qkeys.size() - 1] == "superroc.quant.a.first",
           "FQ3: provenance order 2");
    Expect(qvals["superroc.quant.z.last"] == "1", "FQ3: prov value 1");
    Expect(qvals["superroc.quant.a.first"] == "2", "FQ3: prov value 2");
    const std::string mj = ReadFile(m);
    Expect(mj.find("\"z.last\": \"1\"") != std::string::npos,
           "FQ3: manifest provenance 1");
    Expect(mj.find("\"a.first\": \"2\"") != std::string::npos,
           "FQ3: manifest provenance 2");
    Expect(mj.find("\"superroc.quant.z.last\": \"1\"") != std::string::npos,
           "FQ3: manifest quant_keys 1");
    Expect(mj.find("\"superroc.quant.a.first\": \"2\"") != std::string::npos,
           "FQ3: manifest quant_keys 2");
  }

  // 2. Refusals: bad key, bad value, duplicate, collision — each exit 2
  // naming the key. VALUE with '=' inside is accepted (split at the first).
  {
    const std::string o = (dir / "fq3-r.gguf").string();
    auto refuse = [&](const std::string& prov, const std::string& named) {
      const std::string cmd = Q + " --provenance \"" + prov + "\" \"" + src +
                              "\" \"" + o + "\" STRIX 2 > \"" + log + "\" 2>&1";
      // NOTE: run first, THEN read the log (argument order is unspecified).
      int rrc = ExitCode(cmd);
      std::string rlg = ReadFile(log);
      Expect(rrc == 2, "FQ3: refuse " + prov + ": " + rlg);
      Expect(rlg.find(named) != std::string::npos,
             "FQ3: refusal names " + named + ": " + rlg);
    };
    refuse("ABC=1", "ABC");                                     // uppercase key
    refuse("a b=1", "a b");                                     // space in key
    refuse("=v", "bad key");                                    // empty key
    refuse(std::string(49, 'a') + "=1", std::string(49, 'a'));  // too long
    refuse("novalue", "novalue");                               // missing '='
    std::string longval(513, 'x');
    refuse("k=" + longval, "k");  // value too long
    refuse("bad\tkey=1", "bad");  // control char in value path
    refuse("tool=1", "tool");     // collisions with tool keys
    refuse("recipe=1", "recipe");
    refuse("format_version=1", "format_version");
    refuse("like=1", "like");
    refuse("imatrix.sha256=1", "imatrix.sha256");
    refuse("imatrix=1", "imatrix");
    refuse("post_pass=1", "post_pass");
    refuse("output_tensor_type=1", "output_tensor_type");
    refuse("token_embedding_type=1", "token_embedding_type");
    refuse("lora.scale=1", "lora.scale");
    refuse("lorax=1", "lorax");
    // Duplicate key.
    const std::string cmd = Q + " --provenance dup=1 --provenance dup=2 \"" +
                            src + "\" \"" + o + "\" STRIX 2 > \"" + log +
                            "\" 2>&1";
    Expect(ExitCode(cmd) == 2, "FQ3: duplicate exits 2");
    Expect(ReadFile(log).find("dup") != std::string::npos,
           "FQ3: duplicate names key");
    // '=' inside VALUE is fine.
    // NOTE: run first, THEN read the log (argument order is unspecified).
    int eqrc = q(o, "--provenance eq=a=b=c");
    Expect(eqrc == 0, "FQ3: equals in value: " + ReadFile(log));
    gqt::GgufFile f = gqt::LoadGgufHeaderOnly(o);
    bool found = false;
    for (auto& [k, v] : f.kv)
      if (k == "superroc.quant.eq" && v.str == "a=b=c")
        found = true;
    Expect(found, "FQ3: equals value stored whole");
  }

  // 3. Bytes unchanged without the flag: two plain runs are identical and
  // carry no user provenance keys; the manifest still has inputs source and
  // the seconds split.
  {
    const std::string cache_home = (dir / "fq3cache").string();
    std::filesystem::create_directories(cache_home);
    const std::string o1 = (dir / "fq3-b1.gguf").string();
    const std::string m1 = (dir / "fq3-b1.json").string();
    const std::string o2 = (dir / "fq3-b2.gguf").string();
    const std::string m2 = (dir / "fq3-b2.json").string();
    // NOTE: run first, THEN read the log (argument order is unspecified).
    int b1rc = Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q +
                   " --manifest \"" + m1 + "\" \"" + src + "\" \"" + o1 +
                   "\" STRIX 2 > \"" + log + "\" 2>&1");
    Expect(b1rc == 0, "FQ3: plain run 1: " + ReadFile(log));
    Expect(Run("XDG_CACHE_HOME=\"" + cache_home + "\" " + Q + " --manifest \"" +
               m2 + "\" \"" + src + "\" \"" + o2 + "\" STRIX 2 > \"" + log +
               "\" 2>&1") == 0,
           "FQ3: plain run 2");
    Expect(ReadFile(o1) == ReadFile(o2), "FQ3: plain bytes identical");
    gqt::GgufFile f = gqt::LoadGgufHeaderOnly(o1);
    for (auto& [k, v] : f.kv) {
      (void)v;
      Expect(k.rfind("superroc.quant.z.", 0) != 0 &&
                 k.rfind("superroc.quant.a.", 0) != 0 &&
                 k != "superroc.quant.eq",
             "FQ3: no user key without the flag");
    }
    const std::string mj = ReadFile(m1);
    Expect(mj.find("\"source\": \"hashed\"") != std::string::npos,
           "FQ3: inputs source present");
    Expect(mj.find("\"seconds\"") != std::string::npos, "FQ3: seconds present");
    for (const char* k : {"\"fetch\"", "\"encode\"", "\"write\"", "\"hash\""})
      Expect(mj.find(k) != std::string::npos,
             std::string("FQ3: seconds has ") + k);
    Expect(mj.find("\"provenance\": {}") != std::string::npos,
           "FQ3: empty provenance object");
  }

  // 4. verify-manifest passes on a good pair (explicit and default paths).
  {
    const std::string o = (dir / "fq3-v.gguf").string();
    const std::string m = (dir / "fq3-v.json").string();
    // NOTE: run first, THEN read the log (argument order is unspecified).
    int vbrc = q(o, "--manifest \"" + m +
                        "\" --provenance who=test --provenance why=fq3");
    Expect(vbrc == 0, "FQ3: verify build: " + ReadFile(log));
    const std::string vlog = (dir / "fq3-v.log").string();
    // NOTE: run first, THEN read the log (argument order is unspecified).
    int vrc = ExitCode(Q + " verify-manifest \"" + o + "\" \"" + m + "\" > \"" +
                       vlog + "\" 2>&1");
    Expect(vrc == 0, "FQ3: verify explicit pass: " + ReadFile(vlog));
    // Default manifest path (OUT.manifest.json).
    const std::string o2 = (dir / "fq3-vd.gguf").string();
    Expect(q(o2, "--provenance who=test") == 0, "FQ3: verify default build");
    int vdrc =
        ExitCode(Q + " verify-manifest \"" + o2 + "\" > \"" + vlog + "\" 2>&1");
    Expect(vdrc == 0, "FQ3: verify default pass: " + ReadFile(vlog));
  }

  // 5. verify-manifest fails (exit 4, one line per mismatch) on a tampered
  // sha, size, and header key.
  {
    const std::string o = (dir / "fq3-v.gguf").string();
    const std::string m = (dir / "fq3-v.json").string();
    std::uint64_t bb = 0;
    const std::string sha = gqt::Sha256File(o, &bb);
    const std::string vlog = (dir / "fq3-vf.log").string();
    // Tampered sha.
    const std::string bad1 = (dir / "fq3-bad1.json").string();
    {
      std::string mj = ReadFile(m);
      std::string needle = "\"sha256\": \"" + sha + "\"";
      Expect(mj.find(needle) != std::string::npos,
             "FQ3: output sha in manifest");
      size_t p = mj.find(needle);
      mj.replace(p + 11, 64, std::string(64, '0'));
      WriteFile(bad1, mj);
    }
    int rc = ExitCode(Q + " verify-manifest \"" + o + "\" \"" + bad1 +
                      "\" > \"" + vlog + "\" 2>&1");
    Expect(rc == 4, "FQ3: bad sha exits 4, got " + std::to_string(rc));
    Expect(ReadFile(vlog).find("output.sha256") != std::string::npos,
           "FQ3: bad sha names field");
    // Tampered provenance value.
    const std::string bad2 = (dir / "fq3-bad2.json").string();
    {
      std::string mj = ReadFile(m);
      Expect(mj.find("\"why\": \"fq3\"") != std::string::npos,
             "FQ3: provenance in manifest");
      size_t p = mj.find("\"why\": \"fq3\"");
      mj.replace(p, std::string("\"why\": \"fq3\"").size(),
                 "\"why\": \"tampered\"");
      WriteFile(bad2, mj);
    }
    rc = ExitCode(Q + " verify-manifest \"" + o + "\" \"" + bad2 + "\" > \"" +
                  vlog + "\" 2>&1");
    Expect(rc == 4, "FQ3: bad key exits 4, got " + std::to_string(rc));
    Expect(ReadFile(vlog).find("superroc.quant.why") != std::string::npos,
           "FQ3: bad key names key: " + ReadFile(vlog));
    // Crossed pair: another output's manifest.
    const std::string o3 = (dir / "fq3-vx.gguf").string();
    Expect(q(o3, "--provenance who=other") == 0, "FQ3: cross build");
    rc = ExitCode(Q + " verify-manifest \"" + o3 + "\" \"" + m + "\" > \"" +
                  vlog + "\" 2>&1");
    Expect(rc == 4, "FQ3: crossed pair exits 4");
    Expect(ReadFile(vlog).find("mismatch") != std::string::npos,
           "FQ3: crossed pair reports mismatch");
  }

  std::cout << "Part FQ3 (provenance/seconds/verify-manifest) PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: superroc_quant_rules_test <path-to-superroc-quant> "
                 "[workdir]\n";
    return 2;
  }
  const std::string superroc_quant = argv[1];
  std::filesystem::path dir;
  if (argc > 2) {
    dir = argv[2];
  } else {
    dir = std::filesystem::temp_directory_path() /
          ("superroc-quant-rules-test-" + std::to_string((long)getpid()));
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  Expect(!ec, "cannot create workdir " + dir.string());

  Part1();
  Part2(dir);
  Part3();
  Part4(superroc_quant, dir);
  PartFQ1(superroc_quant, dir);
  PartFQ3(superroc_quant, dir);

  std::filesystem::remove_all(dir, ec);
  std::cout << "superroc_quant_rules_test PASS\n";
  return 0;
}
