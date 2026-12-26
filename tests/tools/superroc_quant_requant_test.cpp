// superroc_quant_requant_test — --allow-requantize on a quantized source.
//
// With the flag, a Q8_0 source is read back to floats and encoded again.
// Every other quantized source is refused. Without the flag a Q8_0 source
// is refused as before. A damaged file that kept the old Q8_0 bytes under
// the new type's name fails the size and decode checks below.
//
//   Part 1  BF16 64x256 -> Q8_0, then --allow-requantize -> Q6_K.
//           Tensor data is 64 * 210 bytes; decoded values lie within 2%
//           RMS of the BF16 source.
//   Part 2  the same Q8_0 file --allow-requantize -> type 101.
//           Tensor data is 64 * 8 * 17 bytes; decoded values lie within
//           12% RMS of the BF16 source.
//   Part 3  a Q6_K source with --allow-requantize to Q8_0 is refused:
//           nonzero exit, message names the source type, no output file.
//   Part 4  the Q8_0 source without --allow-requantize is refused.
//
// Usage: superroc_quant_requant_test <path-to-superroc-quant> [workdir]

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "g4_encode.hpp"
#include "gguf.hpp"
#include "vendored_quantize.hpp"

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

int Run(const std::string& cmd) {
  return std::system(cmd.c_str());
}

int ExitCode(const std::string& cmd) {
  const int st = std::system(cmd.c_str());
  if (WIFEXITED(st))
    return WEXITSTATUS(st);
  return -1;
}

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

constexpr int kRows = 64;
constexpr int kCols = 256;
constexpr const char* kTensor = "blk.0.attn_q.weight";

float Bf16ToF32(std::uint16_t h) {
  std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Tiny BF16 source: one 64-row by 256-column matrix, same fill as the
// neighbouring superroc_quant tests.
std::string MakeSynth(const std::filesystem::path& dir, const std::string& leaf,
                      std::vector<float>* values) {
  gqt::GgufFile src;
  src.alignment = 32;
  src.kv.emplace_back("general.architecture", KvStr("qwen35"));
  src.kv.emplace_back("qwen35.block_count", KvU32(2));
  gqt::GgufTensor t;
  t.name = kTensor;
  t.dims = {(std::uint64_t)kCols, (std::uint64_t)kRows};
  t.type = 30;  // BF16 source
  const std::uint64_t nelem = (std::uint64_t)kRows * (std::uint64_t)kCols;
  if (values)
    values->resize((std::size_t)nelem);
  for (std::uint64_t k = 0; k < nelem; ++k) {
    float v = (float)((k * 2654435761u) % 2000) / 1000.0f - 1.0f + 0.0005f;
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    std::uint16_t h = (std::uint16_t)(u >> 16);
    t.raw.push_back((std::uint8_t)(h & 0xFF));
    t.raw.push_back((std::uint8_t)(h >> 8));
    if (values)
      (*values)[(std::size_t)k] = Bf16ToF32(h);
  }
  t.size_bytes = t.raw.size();
  src.tensors.push_back(std::move(t));
  const std::string p = (dir / leaf).string();
  gqt::WriteGguf(p, src, {(gqt::Type)30}, {src.tensors[0].raw}, /*ftype=*/0,
                 {});
  return p;
}

const gqt::GgufTensor& OnlyTensor(const gqt::GgufFile& f) {
  Expect(f.tensors.size() == 1,
         "expected one tensor, got " + std::to_string(f.tensors.size()));
  Expect(f.tensors[0].name == kTensor, "tensor name " + f.tensors[0].name);
  return f.tensors[0];
}

// ggml-quants.c dequantize_row_q6_K, using the block layout and fp16 decode
// the tool already contains.
void DequantQ6K(const std::uint8_t* raw, float* y, int k) {
  Expect(k % QK_K == 0, "Q6_K length");
  const int nb = k / QK_K;
  const block_q6_K* x = (const block_q6_K*)raw;
  for (int i = 0; i < nb; ++i) {
    const float d = GGML_FP16_TO_FP32(x[i].d);
    const std::uint8_t* ql = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* sc = x[i].scales;
    for (int n = 0; n < QK_K; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const std::int8_t q1 =
            (std::int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const std::int8_t q2 =
            (std::int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const std::int8_t q3 =
            (std::int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const std::int8_t q4 =
            (std::int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

double RelRms(const std::vector<float>& got, const std::vector<float>& ref) {
  Expect(got.size() == ref.size(), "rms length");
  double err2 = 0, ref2 = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = (double)got[i] - (double)ref[i];
    err2 += d * d;
    ref2 += (double)ref[i] * (double)ref[i];
  }
  Expect(ref2 > 0, "rms reference is zero");
  return std::sqrt(err2 / ref2);
}

void RunOk(const std::string& cmd, const std::string& log,
           const std::string& what) {
  int rc = Run(cmd);
  if (rc == 0)
    return;
  std::string lg;
  {
    std::ifstream f(log, std::ios::binary);
    if (f)
      lg.assign(std::istreambuf_iterator<char>(f),
                std::istreambuf_iterator<char>());
  }
  Expect(false, what + " rc=" + std::to_string(rc) + " log: " + lg);
}

void Part1(const std::string& superroc_quant, const std::filesystem::path& dir,
           const std::string& q8, const std::vector<float>& bf16) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string log = (dir / "rq.log").string();
  const std::string out = (dir / "rq-q6k.gguf").string();
  const std::string cmd = Q +
                          " --allow-requantize --no-manifest --tensor-type =" +
                          std::string(kTensor) + "=Q6_K \"" + q8 + "\" \"" +
                          out + "\" STRIX 1 > \"" + log + "\" 2>&1";
  RunOk(cmd, log, "Q8_0 -> Q6_K requantize");
  gqt::GgufFile f = gqt::LoadGguf(out);
  const gqt::GgufTensor& t = OnlyTensor(f);
  Expect(t.type == (gqt::Type)14,
         "P1: type is Q6_K, got " + std::to_string((int)t.type));
  const std::uint64_t want = (std::uint64_t)kRows * 210;
  Expect(t.size_bytes == want && t.raw.size() == want,
         "P1: tensor data size " + std::to_string(t.raw.size()) + " want " +
             std::to_string(want));
  std::vector<float> got((std::size_t)kRows * (std::size_t)kCols);
  for (int r = 0; r < kRows; ++r)
    DequantQ6K(t.raw.data() + (std::size_t)r * 210, got.data() + r * kCols,
               kCols);
  const double rel = RelRms(got, bf16);
  std::cout << "Part 1 Q6_K rel RMS " << rel << "\n";
  Expect(rel < 0.02, "P1: Q6_K rel RMS " + std::to_string(rel) + " >= 0.02");
  std::cout << "Part 1 Q8_0 to Q6_K PASS\n";
}

void Part2(const std::string& superroc_quant, const std::filesystem::path& dir,
           const std::string& q8, const std::vector<float>& bf16) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string log = (dir / "rq.log").string();
  const std::string out = (dir / "rq-101.gguf").string();
  const std::string cmd = Q +
                          " --allow-requantize --no-manifest --tensor-type =" +
                          std::string(kTensor) + "=Q4_0_ROCMFP4_FAST \"" + q8 +
                          "\" \"" + out + "\" STRIX 1 > \"" + log + "\" 2>&1";
  RunOk(cmd, log, "Q8_0 -> type 101 requantize");
  gqt::GgufFile f = gqt::LoadGguf(out);
  const gqt::GgufTensor& t = OnlyTensor(f);
  Expect(t.type == (gqt::Type)101,
         "P2: type is 101, got " + std::to_string((int)t.type));
  const std::uint64_t want = (std::uint64_t)kRows * 8 * 17;
  Expect(t.size_bytes == want && t.raw.size() == want,
         "P2: tensor data size " + std::to_string(t.raw.size()) + " want " +
             std::to_string(want));
  std::vector<float> got((std::size_t)kRows * (std::size_t)kCols);
  const std::uint64_t rowb = 8 * 17;
  for (int r = 0; r < kRows; ++r)
    gqt::DecodeRowRocmFp4(t.raw.data() + (std::size_t)r * rowb, (gqt::Type)101,
                          kCols, got.data() + r * kCols);
  const double rel = RelRms(got, bf16);
  std::cout << "Part 2 type 101 rel RMS " << rel << "\n";
  Expect(rel < 0.12,
         "P2: type 101 rel RMS " + std::to_string(rel) + " >= 0.12");
  std::cout << "Part 2 Q8_0 to type 101 PASS\n";
}

void Part3(const std::string& superroc_quant, const std::filesystem::path& dir,
           const std::string& bf16_path) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string log = (dir / "rq.log").string();
  const std::string q6 = (dir / "rq-src-q6k.gguf").string();
  RunOk(Q + " --no-manifest --tensor-type =" + std::string(kTensor) +
            "=Q6_K \"" + bf16_path + "\" \"" + q6 + "\" STRIX 1 > \"" + log +
            "\" 2>&1",
        log, "BF16 -> Q6_K source");
  {
    gqt::GgufFile f = gqt::LoadGguf(q6);
    Expect(OnlyTensor(f).type == (gqt::Type)14, "P3: source is Q6_K");
  }
  const std::string out = (dir / "rq-q6k-to-q8.gguf").string();
  const std::string cmd = Q +
                          " --allow-requantize --no-manifest --tensor-type =" +
                          std::string(kTensor) + "=Q8_0 \"" + q6 + "\" \"" +
                          out + "\" STRIX 1 > \"" + log + "\" 2>&1";
  const int rc = ExitCode(cmd);
  Expect(rc != 0, "P3: Q6_K requantize exits 0");
  const std::string err = ReadFile(log);
  Expect(err.find("14") != std::string::npos ||
             err.find("Q6_K") != std::string::npos,
         "P3: refusal names the source type: " + err);
  Expect(!std::filesystem::exists(out), "P3: refused run left an output file");
  std::cout << "Part 3 Q6_K source refused PASS\n";
}

void Part4(const std::string& superroc_quant, const std::filesystem::path& dir,
           const std::string& q8) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string log = (dir / "rq.log").string();
  const std::string out = (dir / "rq-noflag.gguf").string();
  const std::string cmd =
      Q + " --no-manifest --tensor-type =" + std::string(kTensor) + "=Q6_K \"" +
      q8 + "\" \"" + out + "\" STRIX 1 > \"" + log + "\" 2>&1";
  const int rc = ExitCode(cmd);
  Expect(rc != 0, "P4: Q8_0 without --allow-requantize exits 0");
  Expect(!std::filesystem::exists(out), "P4: refused run left an output file");
  std::cout << "Part 4 Q8_0 without flag refused PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: superroc_quant_requant_test <path-to-superroc-quant> "
                 "[workdir]\n";
    return 2;
  }
  const std::string superroc_quant = argv[1];
  std::filesystem::path dir;
  if (argc > 2) {
    dir = argv[2];
  } else {
    dir = std::filesystem::temp_directory_path() /
          ("superroc-quant-requant-test-" + std::to_string((long)getpid()));
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  Expect(!ec, "cannot create workdir " + dir.string());

  std::vector<float> bf16;
  const std::string src = MakeSynth(dir, "rq-bf16.gguf", &bf16);
  const std::string q8 = (dir / "rq-q8.gguf").string();
  const std::string log = (dir / "rq.log").string();
  const std::string Q = "\"" + superroc_quant + "\"";
  RunOk(Q + " --no-manifest --tensor-type =" + std::string(kTensor) +
            "=Q8_0 \"" + src + "\" \"" + q8 + "\" STRIX 1 > \"" + log +
            "\" 2>&1",
        log, "BF16 -> Q8_0");
  {
    gqt::GgufFile f = gqt::LoadGguf(q8);
    const gqt::GgufTensor& t = OnlyTensor(f);
    Expect(t.type == (gqt::Type)8, "first run type is Q8_0");
    Expect(t.raw.size() == (std::uint64_t)kRows * 8 * 34,
           "first run Q8_0 size");
  }

  Part1(superroc_quant, dir, q8, bf16);
  Part2(superroc_quant, dir, q8, bf16);
  Part3(superroc_quant, dir, src);
  Part4(superroc_quant, dir, q8);

  std::filesystem::remove_all(dir, ec);
  std::cout << "superroc_quant_requant_test PASS\n";
  return 0;
}
