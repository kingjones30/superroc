// KAT: bind a synthetic qwen35moe whose experts are BF16 and prove ExpertSlice
// uses a k·2 stride. A null slice used to reuse the previous expert's scratch.
// Also refuses expert_count > 256 and expert_used_count > 8 at bind, and
// refuses a gate tensor whose element count matches but whose dimensions do
// not.

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/moe/forward_moe.hpp"

namespace {

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL " << msg << "\n";
    std::exit(1);
  }
}

void PutU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  o.insert(o.end(), p, p + 4);
}

void PutU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  o.insert(o.end(), p, p + 8);
}

void PutStr(std::vector<std::uint8_t>& o, const std::string& s) {
  PutU64(o, s.size());
  o.insert(o.end(), s.begin(), s.end());
}

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type = 0;  // ggml: 0 F32, 1 F16, 30 BF16
  std::vector<std::uint8_t> raw;
};

struct Kv {
  std::string key;
  enum Kind { kU32, kF32, kStr } kind;
  std::uint32_t u = 0;
  float f = 0;
  std::string s;
};

void AddU32(std::vector<Kv>& kv, const std::string& k, std::uint32_t v) {
  kv.push_back(Kv{k, Kv::kU32, v, 0, {}});
}

void AddF32(std::vector<Kv>& kv, const std::string& k, float v) {
  kv.push_back(Kv{k, Kv::kF32, 0, v, {}});
}

void AddStr(std::vector<Kv>& kv, const std::string& k, const std::string& v) {
  kv.push_back(Kv{k, Kv::kStr, 0, 0, v});
}

std::uint64_t NElem(const std::vector<std::uint64_t>& d) {
  std::uint64_t n = 1;
  for (auto v : d) {
    n *= v;
  }
  return n;
}

void AddF32Tensor(std::vector<Tensor>& ts, const std::string& name,
                  std::vector<std::uint64_t> dims) {
  Tensor t;
  t.name = name;
  t.dims = std::move(dims);
  t.type = 0;
  t.raw.assign(static_cast<std::size_t>(NElem(t.dims)) * 4, 0);
  ts.push_back(std::move(t));
}

void AddBf16Tensor(std::vector<Tensor>& ts, const std::string& name,
                   std::vector<std::uint64_t> dims, std::uint16_t bits) {
  Tensor t;
  t.name = name;
  t.dims = std::move(dims);
  t.type = 30;
  const auto n = static_cast<std::size_t>(NElem(t.dims));
  t.raw.resize(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(t.raw.data() + i * 2, &bits, 2);
  }
  ts.push_back(std::move(t));
}

// One FP4 expert tensor: type 100 packs 18 bytes per 32 weights, type 101
// packs 17. Dims must stay multiples of 32 for the row check.
void AddFp4Tensor(std::vector<Tensor>& ts, const std::string& name,
                  std::vector<std::uint64_t> dims, std::uint32_t type) {
  Tensor t;
  t.name = name;
  t.dims = std::move(dims);
  t.type = type;
  const std::size_t blocks = static_cast<std::size_t>(NElem(t.dims)) / 32;
  t.raw.assign(blocks * (type == 100 ? 18 : 17), 0);
  ts.push_back(std::move(t));
}

// Gate/up layout is [hidden, ff, n_expert], expert e packed contiguously.
void AddBf16Experts(std::vector<Tensor>& ts, const std::string& name,
                    std::uint64_t k, std::uint64_t rows, std::uint64_t n_expert,
                    std::uint16_t expert0, std::uint16_t expert1) {
  Tensor t;
  t.name = name;
  t.dims = {k, rows, n_expert};
  t.type = 30;
  const auto per = static_cast<std::size_t>(k * rows);
  t.raw.resize(per * static_cast<std::size_t>(n_expert) * 2);
  for (std::uint64_t e = 0; e < n_expert; ++e) {
    const std::uint16_t bits = e == 0 ? expert0 : expert1;
    for (std::size_t i = 0; i < per; ++i) {
      std::memcpy(t.raw.data() + (static_cast<std::size_t>(e) * per + i) * 2,
                  &bits, 2);
    }
  }
  ts.push_back(std::move(t));
}

std::vector<std::uint8_t> WriteGguf(const std::vector<Kv>& kv,
                                    const std::vector<Tensor>& ts) {
  constexpr std::uint32_t kAlign = 32;
  std::vector<std::uint8_t> o;
  o.push_back('G');
  o.push_back('G');
  o.push_back('U');
  o.push_back('F');
  PutU32(o, 3);
  PutU64(o, ts.size());
  PutU64(o, kv.size());
  for (const auto& item : kv) {
    PutStr(o, item.key);
    if (item.kind == Kv::kStr) {
      PutU32(o, 8);
      PutStr(o, item.s);
    } else if (item.kind == Kv::kF32) {
      PutU32(o, 6);
      const auto* p = reinterpret_cast<const std::uint8_t*>(&item.f);
      o.insert(o.end(), p, p + 4);
    } else {
      PutU32(o, 4);
      PutU32(o, item.u);
    }
  }
  std::uint64_t run = 0;
  std::vector<std::uint64_t> offs(ts.size());
  for (std::size_t i = 0; i < ts.size(); ++i) {
    offs[i] = run;
    const auto nb = static_cast<std::uint64_t>(ts[i].raw.size());
    run += (nb + kAlign - 1) / kAlign * kAlign;
  }
  for (std::size_t i = 0; i < ts.size(); ++i) {
    PutStr(o, ts[i].name);
    PutU32(o, static_cast<std::uint32_t>(ts[i].dims.size()));
    for (auto d : ts[i].dims) {
      PutU64(o, d);
    }
    PutU32(o, ts[i].type);
    PutU64(o, offs[i]);
  }
  while (o.size() % kAlign) {
    o.push_back(0);
  }
  for (const auto& t : ts) {
    o.insert(o.end(), t.raw.begin(), t.raw.end());
    while (o.size() % kAlign) {
      o.push_back(0);
    }
  }
  return o;
}

void BaseKv(std::vector<Kv>& kv, std::uint32_t n_expert, std::uint32_t n_used,
            std::uint32_t ff, std::uint32_t shexp) {
  const std::string arch = n_expert == 0 ? "qwen35" : "qwen35moe";
  AddStr(kv, "general.architecture", arch);
  AddU32(kv, "general.alignment", 32);
  AddU32(kv, arch + ".block_count", 4);
  AddU32(kv, arch + ".embedding_length", 32);
  if (n_expert == 0) {
    AddU32(kv, arch + ".feed_forward_length", ff);
  } else {
    AddU32(kv, arch + ".expert_count", n_expert);
    AddU32(kv, arch + ".expert_used_count", n_used);
    AddU32(kv, arch + ".expert_feed_forward_length", ff);
    AddU32(kv, arch + ".expert_shared_feed_forward_length", shexp);
  }
  AddU32(kv, arch + ".attention.head_count", 2);
  AddU32(kv, arch + ".attention.head_count_kv", 1);
  AddU32(kv, arch + ".attention.key_length", 16);
  AddU32(kv, arch + ".context_length", 128);
  AddU32(kv, arch + ".full_attention_interval", 4);
  AddU32(kv, arch + ".rope.dimension_count", 4);
  AddF32(kv, arch + ".rope.freq_base", 10000.0F);
  AddU32(kv, arch + ".ssm.conv_kernel", 4);
  AddU32(kv, arch + ".ssm.state_size", 128);
  AddU32(kv, arch + ".ssm.group_count", 1);
  AddU32(kv, arch + ".ssm.time_step_rank", 1);
  AddU32(kv, arch + ".ssm.inner_size", 128);
}

std::string BindFile(const std::vector<std::uint8_t>& bytes, const char* path) {
  const int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
  Expect(fd >= 0, "open synth");
  std::size_t off = 0;
  while (off < bytes.size()) {
    const ssize_t n = write(fd, bytes.data() + off, bytes.size() - off);
    Expect(n > 0, "write synth");
    off += static_cast<std::size_t>(n);
  }
  close(fd);
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    return "open: " + error;
  }
  auto weights =
      superroc::models::QwenModelWeights::LoadFromGguf(*reader, &error);
  if (!weights.has_value()) {
    return error;
  }
  return "";
}

void AddTrunk(std::vector<Tensor>& ts, bool swap_gate_dims,
              bool dense = false) {
  constexpr std::uint64_t H = 32;
  constexpr std::uint64_t FF = 8;
  constexpr std::uint64_t SH = 8;
  constexpr std::uint64_t E = 2;
  constexpr std::uint64_t QKV = 384;  // 2*1*128 + 128
  constexpr std::uint64_t INNER = 128;
  constexpr std::uint64_t ATTN = 32;  // 2 heads * 16
  constexpr std::uint64_t KV = 16;
  const std::uint16_t one = 0x3f80;  // BF16 1.0
  const std::uint16_t zero = 0;
  const std::uint64_t vocab = dense ? 64 : 8;
  AddF32Tensor(ts, "token_embd.weight", {H, vocab});
  AddF32Tensor(ts, "output_norm.weight", {H});
  if (!dense) {
    AddF32Tensor(ts, "output.weight", {H, vocab});
  }
  for (int layer = 0; layer < 4; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    AddF32Tensor(ts, p + "attn_norm.weight", {H});
    AddF32Tensor(ts, p + "post_attention_norm.weight", {H});
    const bool attn = ((layer + 1) % 4) == 0;
    if (attn) {
      AddF32Tensor(ts, p + "attn_q.weight", {H, 2 * ATTN});
      AddF32Tensor(ts, p + "attn_k.weight", {H, KV});
      AddF32Tensor(ts, p + "attn_v.weight", {H, KV});
      AddF32Tensor(ts, p + "attn_output.weight", {ATTN, H});
      AddF32Tensor(ts, p + "attn_q_norm.weight", {16});
      AddF32Tensor(ts, p + "attn_k_norm.weight", {16});
    } else {
      AddF32Tensor(ts, p + "attn_qkv.weight", {H, QKV});
      AddF32Tensor(ts, p + "attn_gate.weight", {H, INNER});
      AddF32Tensor(ts, p + "ssm_a", {1});
      AddF32Tensor(ts, p + "ssm_conv1d.weight", {QKV * 4});
      AddF32Tensor(ts, p + "ssm_dt.bias", {1});
      AddF32Tensor(ts, p + "ssm_alpha.weight", {H, 1});
      AddF32Tensor(ts, p + "ssm_beta.weight", {H, 1});
      AddF32Tensor(ts, p + "ssm_norm.weight", {128});
      AddF32Tensor(ts, p + "ssm_out.weight", {INNER, H});
    }
    if (dense) {
      AddF32Tensor(ts, p + "ffn_gate.weight", {H, FF});
      AddF32Tensor(ts, p + "ffn_up.weight", {H, FF});
      AddF32Tensor(ts, p + "ffn_down.weight", {FF, H});
      continue;
    }
    AddF32Tensor(ts, p + "ffn_gate_inp.weight", {H, E});
    if (swap_gate_dims) {
      // Same element count as [H, FF, E], wrong axis order.
      AddBf16Tensor(ts, p + "ffn_gate_exps.weight", {FF, H, E}, one);
    } else {
      AddBf16Experts(ts, p + "ffn_gate_exps.weight", H, FF, E, one, zero);
    }
    AddBf16Tensor(ts, p + "ffn_up_exps.weight", {H, FF, E}, one);
    AddBf16Tensor(ts, p + "ffn_down_exps.weight", {FF, H, E}, one);
    AddF32Tensor(ts, p + "ffn_gate_inp_shexp.weight", {H});
    AddBf16Tensor(ts, p + "ffn_gate_shexp.weight", {H, SH}, one);
    AddBf16Tensor(ts, p + "ffn_up_shexp.weight", {H, SH}, one);
    AddBf16Tensor(ts, p + "ffn_down_shexp.weight", {SH, H}, one);
  }
}

// Same trunk as above at H=32 with 32-wide feed-forward rows, but the experts
// are ROCmFP4: type 100 in the trunk and 101 in the shared expert, except the
// two up projections.
void AddMixedFp4Trunk(std::vector<Tensor>& ts, std::uint32_t up_type,
                      std::uint32_t up_shared_type) {
  constexpr std::uint64_t H = 32;
  constexpr std::uint64_t FF = 32;
  constexpr std::uint64_t SH = 32;
  constexpr std::uint64_t E = 2;
  constexpr std::uint64_t QKV = 384;  // 2*1*128 + 128
  constexpr std::uint64_t INNER = 128;
  constexpr std::uint64_t ATTN = 32;  // 2 heads * 16
  constexpr std::uint64_t KV = 16;
  AddF32Tensor(ts, "token_embd.weight", {H, 8});
  AddF32Tensor(ts, "output_norm.weight", {H});
  AddF32Tensor(ts, "output.weight", {H, 8});
  for (int layer = 0; layer < 4; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    AddF32Tensor(ts, p + "attn_norm.weight", {H});
    AddF32Tensor(ts, p + "post_attention_norm.weight", {H});
    const bool attn = ((layer + 1) % 4) == 0;
    if (attn) {
      AddF32Tensor(ts, p + "attn_q.weight", {H, 2 * ATTN});
      AddF32Tensor(ts, p + "attn_k.weight", {H, KV});
      AddF32Tensor(ts, p + "attn_v.weight", {H, KV});
      AddF32Tensor(ts, p + "attn_output.weight", {ATTN, H});
      AddF32Tensor(ts, p + "attn_q_norm.weight", {16});
      AddF32Tensor(ts, p + "attn_k_norm.weight", {16});
    } else {
      AddF32Tensor(ts, p + "attn_qkv.weight", {H, QKV});
      AddF32Tensor(ts, p + "attn_gate.weight", {H, INNER});
      AddF32Tensor(ts, p + "ssm_a", {1});
      AddF32Tensor(ts, p + "ssm_conv1d.weight", {QKV * 4});
      AddF32Tensor(ts, p + "ssm_dt.bias", {1});
      AddF32Tensor(ts, p + "ssm_alpha.weight", {H, 1});
      AddF32Tensor(ts, p + "ssm_beta.weight", {H, 1});
      AddF32Tensor(ts, p + "ssm_norm.weight", {128});
      AddF32Tensor(ts, p + "ssm_out.weight", {INNER, H});
    }
    AddF32Tensor(ts, p + "ffn_gate_inp.weight", {H, E});
    AddFp4Tensor(ts, p + "ffn_gate_exps.weight", {H, FF, E}, 100);
    AddFp4Tensor(ts, p + "ffn_up_exps.weight", {H, FF, E}, up_type);
    AddFp4Tensor(ts, p + "ffn_down_exps.weight", {FF, H, E}, 100);
    AddF32Tensor(ts, p + "ffn_gate_inp_shexp.weight", {H});
    AddFp4Tensor(ts, p + "ffn_gate_shexp.weight", {H, SH}, 101);
    AddFp4Tensor(ts, p + "ffn_up_shexp.weight", {H, SH}, up_shared_type);
    AddFp4Tensor(ts, p + "ffn_down_shexp.weight", {SH, H}, 101);
  }
}

}  // namespace

int main() {
  using superroc::core::GgmlType;
  using superroc::models::KatExpertRowBytes;
  using superroc::models::KatExpertSlice;

  Expect(KatExpertRowBytes(GgmlType::kF32, 32) == 128, "F32 stride k*4");
  Expect(KatExpertRowBytes(GgmlType::kF16, 32) == 64, "F16 stride k*2");
  Expect(KatExpertRowBytes(GgmlType::kBF16, 32) == 64, "BF16 stride k*2");
  Expect(KatExpertRowBytes(GgmlType::kQ8_0, 31) == 0,
         "misaligned quant stride is 0");

  // A 0 stride must abort, not hand back a null slice.
  const pid_t child = fork();
  Expect(child >= 0, "fork");
  if (child == 0) {
    struct rlimit lim{};
    lim.rlim_cur = 0;
    lim.rlim_max = 0;
    setrlimit(RLIMIT_CORE, &lim);
    const int sink = open("/dev/null", O_WRONLY);
    if (sink >= 0) {
      dup2(sink, 2);
    }
    superroc::models::QwenTensorRef empty;
    empty.type = GgmlType::kBF16;
    empty.num_elements = 64;
    empty.data = nullptr;
    KatExpertSlice(empty, 0, 4, 8);
    _exit(0);
  }
  int status = 0;
  Expect(waitpid(child, &status, 0) == child, "wait");
  Expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
         "null BF16 slice aborts");

  {
    std::vector<Kv> kv;
    std::vector<Tensor> ts;
    BaseKv(kv, 0, 0, 8, 0);
    AddTrunk(ts, false, true);
    constexpr auto fp5 = GgmlType::kQ5_0_ROCMFP5;
    ts.push_back({"output.weight",
                  {32, 64},
                  static_cast<std::uint32_t>(fp5),
                  std::vector<std::uint8_t>(
                      superroc::quant::EncodedSizeBytes(fp5, 32 * 64))});
    char path[] = "/tmp/qwen-output-fp5-XXXXXX";
    const int fd = mkstemp(path);
    Expect(fd >= 0, "create output test file");
    close(fd);
    const auto valid = BindFile(WriteGguf(kv, ts), path);
    ts.back().dims = {64, 32};
    const auto invalid = BindFile(WriteGguf(kv, ts), path);
    unlink(path);
    Expect(valid.empty(), "dense FP5 output: " + valid);
    Expect(invalid.find("Tensor shape mismatch for output.weight") !=
               std::string::npos,
           "wrong FP5 output width: " + invalid);
  }

  const char* cap_path = "/tmp/lkat-bf16-cap.gguf";
  const char* used_path = "/tmp/lkat-bf16-used.gguf";
  const char* legal_path = "/tmp/lkat-bf16-legal.gguf";
  const char* ok_path = "/tmp/lkat-bf16-ok.gguf";
  const char* swap_path = "/tmp/lkat-bf16-swap.gguf";
  const char* mixed_path = "/tmp/lkat-bf16-mixed-fp4.gguf";

  {
    std::vector<Kv> kv;
    BaseKv(kv, 300, 8, 8, 8);
    const auto err = BindFile(WriteGguf(kv, {}), cap_path);
    Expect(err.find("expert_count > 256") != std::string::npos,
           "cap 300: " + err);
  }
  {
    std::vector<Kv> kv;
    BaseKv(kv, 16, 9, 8, 8);
    const auto err = BindFile(WriteGguf(kv, {}), used_path);
    Expect(err.find("expert_used_count > 8") != std::string::npos,
           "cap used 9: " + err);
  }
  {
    std::vector<Kv> kv;
    BaseKv(kv, 256, 8, 8, 8);
    const auto err = BindFile(WriteGguf(kv, {}), legal_path);
    Expect(err.find("refuses expert_count") == std::string::npos,
           "256/8 must not trip the cap: " + err);
    Expect(err.find("Missing required Qwen tensor") != std::string::npos,
           "256/8 fails later on a missing tensor: " + err);
  }

  std::string ok_error;
  {
    std::vector<Kv> kv;
    std::vector<Tensor> ts;
    BaseKv(kv, 2, 1, 8, 8);
    AddTrunk(ts, false);
    const int fd = open(ok_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    Expect(fd >= 0, "open ok");
    const auto bytes = WriteGguf(kv, ts);
    std::size_t off = 0;
    while (off < bytes.size()) {
      const ssize_t n = write(fd, bytes.data() + off, bytes.size() - off);
      Expect(n > 0, "write ok");
      off += static_cast<std::size_t>(n);
    }
    close(fd);
    auto reader = superroc::core::GgufReader::OpenFile(ok_path, &ok_error);
    Expect(reader != nullptr, "open ok gguf: " + ok_error);
    // A qwen35moe trunk whose experts are neither ROCmFP4 nor the K-quant
    // allowlist is refused at bind (BF16 is neither), so the BF16
    // slice stride is checked on a hand-made ref instead of a bound layer.
    auto weights =
        superroc::models::QwenModelWeights::LoadFromGguf(*reader, &ok_error);
    Expect(!weights.has_value() &&
               ok_error.find("qwen35moe experts: unsupported type mix") !=
                   std::string::npos,
           "bf16 trunk experts refused at bind: " + ok_error);
    const auto* gate = reader->FindTensor("blk.0.ffn_gate_exps.weight");
    Expect(gate != nullptr && gate->dimensions.size() == 3 &&
               gate->dimensions[0] == 32 && gate->dimensions[1] == 8 &&
               gate->dimensions[2] == 2,
           "synthetic gate dims");
    std::vector<std::uint16_t> slab(2 * 8 * 32, 0x3f80);  // two BF16 experts
    superroc::models::QwenTensorRef ref;
    ref.type = GgmlType::kBF16;
    ref.data = slab.data();
    ref.num_elements = slab.size();
    const auto s0 = KatExpertSlice(ref, 0, 8, 32);
    const auto s1 = KatExpertSlice(ref, 1, 8, 32);
    const auto delta = static_cast<const std::uint8_t*>(s1.data) -
                       static_cast<const std::uint8_t*>(s0.data);
    Expect(delta == 8 * 32 * 2, "expert 1 is one BF16 slab past expert 0");
    Expect(s0.data != s1.data, "experts do not alias");
    std::cout << "KAT_BF16 bind=refused(J7) delta_bytes=" << delta << "\n";
  }

  {
    std::vector<Kv> kv;
    std::vector<Tensor> ts;
    BaseKv(kv, 2, 1, 8, 8);
    AddTrunk(ts, true);
    const auto err = BindFile(WriteGguf(kv, ts), swap_path);
    Expect(err.find("dimension mismatch") != std::string::npos &&
               err.find("ffn_gate_exps") != std::string::npos,
           "swapped dims refused: " + err);
  }

  // One reader layout per layer: a trunk or a shared expert that mixes the two
  // ROCmFP4 types is refused by name; one type each binds.
  for (const auto& [up, up_shared, part] :
       {std::tuple<std::uint32_t, std::uint32_t, const char*>{
            101, 101,
            "gate=Q4_0_ROCMFP4 up=Q4_0_ROCMFP4_FAST down=Q4_0_ROCMFP4 "},
        {100, 100, "shexp=Q4_0_ROCMFP4_FAST/Q4_0_ROCMFP4/Q4_0_ROCMFP4_FAST"},
        {100, 101, ""}}) {
    std::vector<Kv> kv;
    std::vector<Tensor> ts;
    BaseKv(kv, 2, 1, 32, 32);
    AddMixedFp4Trunk(ts, up, up_shared);
    const auto err = BindFile(WriteGguf(kv, ts), mixed_path);
    const bool mix = err.find("qwen35moe experts: unsupported type mix") !=
                     std::string::npos;
    Expect(mix == (*part != '\0') && err.find(part) != std::string::npos,
           "ROCmFP4 types of one layer: " + err);
  }

  unlink(cap_path);
  unlink(used_path);
  unlink(legal_path);
  unlink(ok_path);
  unlink(swap_path);
  unlink(mixed_path);
  std::cout << "KAT_BF16 PASS stride_f32=128 stride_f16=64 stride_bf16=64 "
               "null_slice=abort cap300=refused used9=refused legal256=allowed "
               "bf16_experts=refused dims_swapped=refused mixed_fp4=refused\n";
  return 0;
}
