// Synthetic flint bind: stock quant mix accepted, IQ2_XXS refused.
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/state.hpp"

void PutU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  o.insert(o.end(), p, p + 4);
}
void PutU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  o.insert(o.end(), p, p + 8);
}
void PutF32(std::vector<std::uint8_t>& o, float v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  o.insert(o.end(), p, p + 4);
}
void PutStr(std::vector<std::uint8_t>& o, const std::string& s) {
  PutU64(o, s.size());
  o.insert(o.end(), s.begin(), s.end());
}
struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type = 0;
  std::vector<std::uint8_t> raw;
};
struct Kv {
  std::string key;
  int kind = 0;
  std::uint32_t u = 0;
  float f = 0;
  std::string s;
  std::vector<std::uint32_t> arr;
};
void AddU32(std::vector<Kv>& kv, const std::string& k, std::uint32_t v) {
  Kv it;
  it.key = k;
  it.kind = 0;
  it.u = v;
  kv.push_back(it);
}
void AddF32(std::vector<Kv>& kv, const std::string& k, float v) {
  Kv it;
  it.key = k;
  it.kind = 1;
  it.f = v;
  kv.push_back(it);
}
void AddStr(std::vector<Kv>& kv, const std::string& k, const std::string& v) {
  Kv it;
  it.key = k;
  it.kind = 2;
  it.s = v;
  kv.push_back(it);
}
void AddU32Arr(std::vector<Kv>& kv, const std::string& k,
               std::vector<std::uint32_t> v) {
  Kv it;
  it.key = k;
  it.kind = 3;
  it.arr = std::move(v);
  kv.push_back(it);
}
std::uint64_t NElem(const std::vector<std::uint64_t>& d) {
  std::uint64_t n = 1;
  for (auto v : d)
    n *= v;
  return n;
}
std::size_t QBytes(std::uint32_t type, std::uint64_t elems) {
  std::size_t qk = 0;
  std::size_t qb = 0;
  if (type == 8) {
    qk = 32;
    qb = 34;
  } else if (type == 12) {
    qk = 256;
    qb = 144;
  } else if (type == 16) {
    qk = 256;
    qb = 66;
  } else {
    return 0;
  }
  if (elems % qk != 0)
    return 0;
  return static_cast<std::size_t>(elems / qk * qb);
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
void AddQTensor(std::vector<Tensor>& ts, const std::string& name,
                std::vector<std::uint64_t> dims, std::uint32_t type) {
  Tensor t;
  t.name = name;
  t.dims = std::move(dims);
  t.type = type;
  t.raw.assign(QBytes(type, NElem(t.dims)), 0);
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
    if (item.kind == 2) {
      PutU32(o, 8);
      PutStr(o, item.s);
    } else if (item.kind == 1) {
      PutU32(o, 6);
      PutF32(o, item.f);
    } else if (item.kind == 3) {
      PutU32(o, 9);
      PutU32(o, 4);
      PutU64(o, item.arr.size());
      for (auto v : item.arr)
        PutU32(o, v);
    } else {
      PutU32(o, 4);
      PutU32(o, item.u);
    }
  }
  std::uint64_t run = 0;
  std::vector<std::uint64_t> offs(ts.size());
  for (std::size_t i = 0; i < ts.size(); ++i) {
    offs[i] = run;
    run += (ts[i].raw.size() + kAlign - 1) / kAlign * kAlign;
  }
  for (std::size_t i = 0; i < ts.size(); ++i) {
    PutStr(o, ts[i].name);
    PutU32(o, static_cast<std::uint32_t>(ts[i].dims.size()));
    for (auto d : ts[i].dims)
      PutU64(o, d);
    PutU32(o, ts[i].type);
    PutU64(o, offs[i]);
  }
  while (o.size() % kAlign)
    o.push_back(0);
  for (const auto& t : ts) {
    o.insert(o.end(), t.raw.begin(), t.raw.end());
    while (o.size() % kAlign)
      o.push_back(0);
  }
  return o;
}

void BaseKv(std::vector<Kv>& kv) {
  AddStr(kv, "general.architecture", "flint");
  AddU32(kv, "general.alignment", 32);
  AddU32(kv, "flint.block_count", 4);
  AddU32(kv, "flint.embedding_length", 256);
  AddU32(kv, "flint.feed_forward_length", 512);
  AddU32(kv, "flint.expert_count", 4);
  AddU32(kv, "flint.expert_used_count", 2);
  AddU32(kv, "flint.expert_feed_forward_length", 256);
  AddU32(kv, "flint.expert_shared_feed_forward_length", 128);
  AddU32(kv, "flint.attention.head_count", 4);
  AddU32(kv, "flint.attention.head_count_kv", 2);
  AddU32(kv, "flint.attention.key_length", 64);
  AddU32(kv, "flint.context_length", 128);
  AddU32(kv, "flint.rope.dimension_count", 64);
  AddF32(kv, "flint.rope.freq_base", 10000.0F);
  AddF32(kv, "flint.attention.layer_norm_rms_epsilon", 1e-5F);
  AddU32(kv, "flint.attention.sliding_window", 513);
  AddU32(kv, "flint.leading_dense_block_count", 1);
  AddU32(kv, "flint.expert_gating_func", 2);
  AddU32Arr(kv, "flint.attention.sliding_window_pattern", {0, 1, 0, 1});
}

void AddTensors(std::vector<Tensor>& ts, bool bad) {
  constexpr std::uint64_t H = 256;
  constexpr std::uint64_t V = 32;
  constexpr std::uint64_t A = 256;
  constexpr std::uint64_t Kv = 128;
  constexpr std::uint64_t I = 512;
  constexpr std::uint64_t F = 256;
  constexpr std::uint64_t S = 128;
  constexpr std::uint64_t E = 4;
  AddQTensor(ts, "token_embd.weight", {H, V}, 8);
  AddF32Tensor(ts, "output_norm.weight", {H});
  AddQTensor(ts, "output.weight", {H, V}, 8);
  for (int layer = 0; layer < 4; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    AddF32Tensor(ts, p + "attn_norm.weight", {H});
    AddF32Tensor(ts, p + "ffn_norm.weight", {H});
    AddQTensor(ts, p + "attn_q.weight", {H, A}, 8);
    AddQTensor(ts, p + "attn_k.weight", {H, Kv}, 8);
    AddQTensor(ts, p + "attn_v.weight", {H, Kv}, 8);
    AddQTensor(ts, p + "attn_output.weight", {A, H}, 8);
    AddF32Tensor(ts, p + "attn_q_norm.weight", {64});
    AddF32Tensor(ts, p + "attn_k_norm.weight", {64});
    AddF32Tensor(ts, p + "attn_sinks", {4});
    if (layer < 1) {
      AddQTensor(ts, p + "ffn_gate.weight", {H, I}, 12);
      AddQTensor(ts, p + "ffn_up.weight", {H, I}, 12);
      AddQTensor(ts, p + "ffn_down.weight", {I, H}, 12);
    } else {
      AddF32Tensor(ts, p + "ffn_gate_inp.weight", {H, E});
      AddF32Tensor(ts, p + "exp_probs_b.bias", {E});
      std::uint32_t gtype = 12;
      if (bad)
        gtype = 16;
      AddQTensor(ts, p + "ffn_gate_exps.weight", {H, F, E}, gtype);
      AddQTensor(ts, p + "ffn_up_exps.weight", {H, F, E}, gtype);
      AddQTensor(ts, p + "ffn_down_exps.weight", {F, H, E}, gtype);
      AddQTensor(ts, p + "ffn_gate_shexp.weight", {H, S}, 8);
      AddQTensor(ts, p + "ffn_up_shexp.weight", {H, S}, 8);
      AddQTensor(ts, p + "ffn_down_shexp.weight", {S, H}, 8);
    }
  }
}

std::string BindBytes(const std::vector<std::uint8_t>& bytes,
                      const char* path) {
  FILE* f = std::fopen(path, "wb");
  if (f == nullptr)
    return "open failed";
  std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::fclose(f);
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr)
    return "open: " + error;
  auto weights =
      superroc::models::QwenModelWeights::LoadFromGguf(*reader, &error);
  if (!weights.has_value())
    return error;
  return "";
}

int main() {
  std::vector<Kv> kv;
  BaseKv(kv);
  std::vector<Tensor> ts;
  AddTensors(ts, false);
  const std::string ok =
      BindBytes(WriteGguf(kv, ts), "/tmp/flint-stock-ok.gguf");
  if (!ok.empty()) {
    std::cerr << "FAIL stock accepted: " << ok << "\n";
    return 1;
  }
  std::cout << "PASS stock accepted\n";
  // Other people's files: one number for the layer pattern, BF16 routers.
  std::vector<Kv> period = kv;
  for (auto& item : period) {
    if (item.key == "flint.attention.sliding_window_pattern") {
      item.kind = 0;
      item.u = 4;
    }
  }
  std::vector<Tensor> half = ts;
  for (auto& tensor : half) {
    if (tensor.name.ends_with(".ffn_gate_inp.weight")) {
      tensor.type = 30;  // BF16
      tensor.raw.assign(tensor.raw.size() / 2, 0);
      tensor.raw[0] = 0x80;  // 1.0 = 0x3f80
      tensor.raw[1] = 0x3f;
    }
  }
  const char* const other = "/tmp/flint-stock-other.gguf";
  const std::string loaded = BindBytes(WriteGguf(period, half), other);
  if (!loaded.empty()) {
    std::cerr << "FAIL period and BF16 router: " << loaded << "\n";
    return 1;
  }
  {
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenFile(other, &error);
    const auto* router = reader->FindTensor("blk.1.ffn_gate_inp.weight");
    const auto* values = static_cast<const float*>(router->data);
    if (router->type != superroc::core::GgmlType::kF32 || values[0] != 1.0F ||
        values[1] != 0.0F ||
        reader->SlidingWindowPattern("flint.attention.sliding_window_pattern",
                                     5) !=
            std::vector<std::uint64_t>{1, 1, 1, 0, 1}) {
      std::cerr << "FAIL router values or layer pattern\n";
      return 1;
    }
  }
  std::remove(other);
  std::cout << "PASS period and BF16 router\n";
  std::vector<Tensor> bad_ts;
  AddTensors(bad_ts, true);
  const std::string err =
      BindBytes(WriteGguf(kv, bad_ts), "/tmp/flint-stock-bad.gguf");
  if (err.empty()) {
    std::cerr << "FAIL bad accepted\n";
    return 1;
  }
  const bool names_tensor =
      err.find("ffn_gate_exps.weight") != std::string::npos;
  const bool names_type = err.find("IQ2_XXS") != std::string::npos;
  if (!names_tensor || !names_type) {
    std::cerr << "FAIL bad message: " << err << "\n";
    return 1;
  }
  std::cout << "PASS bad refused: " << err << "\n";
  std::remove("/tmp/flint-stock-ok.gguf");
  std::remove("/tmp/flint-stock-bad.gguf");
  std::cout << "PASS flint_stock_bind\n";
  return 0;
}
