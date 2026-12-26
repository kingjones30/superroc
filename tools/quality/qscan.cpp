// Quality scan: per-tensor quantization error without a forward pass.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "tools/superroc-quant/rocmfp4_encode.hpp"
#include "tools/superroc-quant/vendored_quantize.hpp"

namespace {

std::string Trim(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) ++a;
  std::size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

std::string ClassOf(const std::string& name) {
  std::string n = std::regex_replace(
      name, std::regex(R"(blk\.\d+\.)"), "");
  if (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0)
    n.resize(n.size() - 7);
  else if (n.size() > 5 && n.compare(n.size() - 5, 5, ".bias") == 0)
    n.resize(n.size() - 5);
  return n;
}

superroc::core::GgmlType TypeFromName(const std::string& s) {
  using T = superroc::core::GgmlType;
  if (s == "Q4_0_ROCMFP4" || s == "100") return T::kQ4_0_ROCMFP4;
  if (s == "Q4_0_ROCMFP4_FAST" || s == "101") return T::kQ4_0_ROCMFP4_FAST;
  if (s == "Q5_K" || s == "13") return T::kQ5_K;
  if (s == "Q6_K" || s == "14") return T::kQ6_K;
  if (s == "Q8_0" || s == "8") return T::kQ8_0;
  if (s == "Q4_K" || s == "12") return T::kQ4_K;
  if (s == "BF16") return T::kBF16;
  if (s == "F32") return T::kF32;
  if (s == "F16") return T::kF16;
  return T::kF32;
}

std::string TypeToName(superroc::core::GgmlType t) {
  using T = superroc::core::GgmlType;
  switch (t) {
    case T::kQ4_0_ROCMFP4: return "Q4_0_ROCMFP4";
    case T::kQ4_0_ROCMFP4_FAST: return "Q4_0_ROCMFP4_FAST";
    case T::kQ5_K: return "Q5_K";
    case T::kQ6_K: return "Q6_K";
    case T::kQ8_0: return "Q8_0";
    case T::kQ4_K: return "Q4_K";
    case T::kBF16: return "BF16";
    case T::kF32: return "F32";
    case T::kF16: return "F16";
    default: return "UNK";
  }
}

// Encode one row of F32 to type dst, mirroring superroc_quant_main EncodeRow
// (same headers, no logic change).
bool EncodeRow(superroc::core::GgmlType dst, const float* x, uint8_t* out,
               int64_t k) {
  using T = superroc::core::GgmlType;
  namespace gqt = superroc::quant_tool;
  switch (dst) {
    case T::kQ4_0_ROCMFP4:
      gqt::QuantizeRowRocmFp4Ex(x, (gqt::block_rocmfp4*)out, k, nullptr,
                                false);
      return true;
    case T::kQ4_0_ROCMFP4_FAST:
      gqt::QuantizeRowRocmFp4FastEx(x, (gqt::block_rocmfp4_fast*)out, k,
                                    nullptr, false);
      return true;
    case T::kQ8_0:
      ::quantize_row_q8_0_ref(x, (::block_q8_0*)out, k);
      return true;
    case T::kQ5_K:
      ::quantize_row_q5_K_ref(x, (::block_q5_K*)out, k);
      return true;
    case T::kQ6_K:
      ::quantize_row_q6_K_ref(x, (::block_q6_K*)out, k);
      return true;
    default:
      return false;
  }
}

struct TensorResult {
  std::string name;
  std::size_t elements = 0;
  double mean = 0.0;
  double kurtosis = 0.0;
  std::map<std::string, double> rel_err;
  std::map<std::string, double> max_block;
};

int ScanMain(const std::string& gguf, const std::string& trace,
             const std::string& out) {
  auto reader = superroc::core::GgufReader::OpenFile(gguf);
  if (!reader) {
    std::cerr << "cannot open " << gguf << "\n";
    return 2;
  }
  // Parse trace for per-tensor STRIX_LEAN destination types.
  std::unordered_map<std::string, superroc::core::GgmlType> dst4;
  {
    std::ifstream t(trace);
    if (!t) {
      std::cerr << "cannot open trace " << trace << "\n";
      return 2;
    }
    std::string line;
    while (std::getline(t, line)) {
      line = Trim(line);
      if (line.empty()) continue;
      // NAME SRC -> DST ... bytes
      auto parts = std::vector<std::string>{};
      std::string cur;
      for (char c : line) {
        if (c == ' ' || c == '\t') {
          if (!cur.empty()) {
            parts.push_back(cur);
            cur.clear();
          }
        } else
          cur.push_back(c);
      }
      if (!cur.empty()) parts.push_back(cur);
      if (parts.size() < 4) continue;
      for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
        if (parts[i + 1] == "->") {
          dst4[parts[i - 1][0] ? parts[0] : parts[0]] =
              TypeFromName(parts[i + 2]);
          break;
        }
      }
    }
  }
  std::vector<TensorResult> results;
  for (const auto& ten : reader->GetTensors()) {
    const std::string name(ten.name);
    int last = -1;
    for (std::size_t i = 0; i < ten.dimensions.size(); ++i)
      if (ten.dimensions[i] > 1) last = (int)i;
    std::size_t ndims = last >= 0 ? (std::size_t)(last + 1) : 0;
    if (ten.dimensions.size() == 1) ndims = 1;
    if (ndims < 2) continue;
    if (ten.type != superroc::core::GgmlType::kBF16 &&
        ten.type != superroc::core::GgmlType::kF32 &&
        ten.type != superroc::core::GgmlType::kF16)
      continue;
    const std::size_t n = (std::size_t)ten.ElementCount();
    if (n == 0 || ten.dimensions.empty()) continue;
    const std::uint64_t ne0 = ten.dimensions[0];
    if (ne0 == 0 || n % ne0 != 0) continue;
    const std::size_t nrows = n / (std::size_t)ne0;
    std::vector<float> w(n);
    if (ten.type == superroc::core::GgmlType::kF32) {
      std::memcpy(w.data(), ten.data, n * 4);
    } else {
      superroc::quant::Dequantize(ten.type, ten.data, w.data(), n);
    }
    double mean = 0.0;
    for (float v : w) mean += v;
    mean /= (double)n;
    double var = 0.0, m4 = 0.0, norm2 = 0.0;
    for (float v : w) {
      double d = (double)v - mean;
      var += d * d;
      m4 += d * d * d * d;
      norm2 += (double)v * (double)v;
    }
    var /= (double)n;
    m4 /= (double)n;
    double kurt = var > 0 ? m4 / (var * var) : 0.0;
    double norm = std::sqrt(norm2);
    TensorResult r;
    r.name = name;
    r.elements = n;
    r.mean = mean;
    r.kurtosis = kurt;
    auto it = dst4.find(name);
    superroc::core::GgmlType t4 =
        superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
    if (it != dst4.end()) t4 = it->second;
    std::vector<superroc::core::GgmlType> eval = {
        t4, superroc::core::GgmlType::kQ8_0,
        superroc::core::GgmlType::kQ6_K};
    for (auto tt : eval) {
      if (tt == ten.type) {
        r.rel_err[TypeToName(tt)] = 0.0;
        r.max_block[TypeToName(tt)] = 0.0;
        continue;
      }
      if (tt != superroc::core::GgmlType::kQ4_0_ROCMFP4 &&
          tt != superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST &&
          tt != superroc::core::GgmlType::kQ8_0 &&
          tt != superroc::core::GgmlType::kQ5_K &&
          tt != superroc::core::GgmlType::kQ6_K)
        continue;
      const std::size_t rowb =
          superroc::quant::QuantizedRowBytes(tt, (std::size_t)ne0);
      if (rowb == 0) continue;
      std::vector<uint8_t> enc(rowb * nrows);
      std::vector<float> dec(n);
      bool ok = true;
      for (std::size_t rr = 0; rr < nrows; ++rr) {
        if (!EncodeRow(tt, w.data() + rr * ne0,
                       enc.data() + rr * rowb, (int64_t)ne0)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      double se = 0.0, worst = 0.0;
      std::vector<float> rowd(ne0);
      for (std::size_t rr = 0; rr < nrows; ++rr) {
        superroc::quant::Dequantize(
            tt, enc.data() + rr * rowb, rowd.data(), (std::size_t)ne0);
        double rse = 0.0, rn2 = 0.0;
        for (std::size_t i = 0; i < (std::size_t)ne0; ++i) {
          double d = (double)w[rr * ne0 + i] - (double)rowd[i];
          rse += d * d;
          rn2 += (double)w[rr * ne0 + i] * (double)w[rr * ne0 + i];
          se += d * d;
        }
        double rrel = rn2 > 0 ? std::sqrt(rse) / std::sqrt(rn2) : 0.0;
        worst = std::max(worst, rrel);
      }
      double rel = norm > 0 ? std::sqrt(se) / norm : 0.0;
      r.rel_err[TypeToName(tt)] = rel;
      r.max_block[TypeToName(tt)] = worst;
    }
    results.push_back(std::move(r));
  }
  // Aggregate per class with proxy sum rel_err^2 * elements (4-bit type).
  std::map<std::string, double> proxy;
  std::map<std::string, std::size_t> celem;
  for (const auto& r : results) {
    std::string cls = ClassOf(r.name);
    auto it = dst4.find(r.name);
    std::string t4n = "Q4_0_ROCMFP4_FAST";
    if (it != dst4.end()) t4n = TypeToName(it->second);
    auto fe = r.rel_err.find(t4n);
    double rel = fe != r.rel_err.end() ? fe->second : 0.0;
    proxy[cls] += rel * rel * (double)r.elements;
    celem[cls] += r.elements;
  }
  std::ofstream o(out);
  o << "{\n  \"tensors\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    o << "    {\"name\": \"" << r.name << "\", \"elements\": " << r.elements
      << ", \"kurtosis\": " << r.kurtosis << ", \"rel_err\": {";
    bool first = true;
    for (auto& kv : r.rel_err) {
      if (!first) o << ", ";
      o << "\"" << kv.first << "\": " << kv.second;
      first = false;
    }
    o << "}, \"max_block_err\": {";
    first = true;
    for (auto& kv : r.max_block) {
      if (!first) o << ", ";
      o << "\"" << kv.first << "\": " << kv.second;
      first = false;
    }
    o << "}}";
    if (i + 1 < results.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n  \"classes\": [\n";
  std::size_t ci = 0;
  for (auto& kv : proxy) {
    o << "    {\"class\": \"" << kv.first << "\", \"proxy\": " << kv.second
      << ", \"elements\": " << celem[kv.first] << "}";
    if (++ci < proxy.size()) o << ",";
    o << "\n";
  }
  o << "  ]\n}\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: qscan REAL.gguf TRACE.txt OUT.json\n";
    return 2;
  }
  return ScanMain(argv[1], argv[2], argv[3]);
}

