// hy4_dump_weights: dequantise tensors of a GGUF to float32 files.
//
// hy4_dump_weights MODEL.gguf OUTDIR PREFIX [PREFIX...]
// For every tensor whose name starts with a PREFIX, writes
// OUTDIR/<name>.f32 (float32, GGUF element order, dimensions[0] is one
// row) and one OUTDIR/manifest.jsonl line {"name":...,"dims":[...],
// "type":N}. Unpacking is the engine's own: superroc::quant::Dequantize
// (src/core/quant/ggml_gemm.hpp) plus DequantizeROCMFP5 for type 141.
// An unsupported type refuses the whole run; nothing is silently
// skipped. Used by the Goal 1 layer comparison (our weights through
// the reference code).
// --pack-experts writes *_exps.* tensors as raw packed bytes
// (<name>.raw, manifest carries "packed":true) instead of float32:
// full expert stacks in float32 do not fit the disk they are read on.
// --expert-list FILE (one expert index a line) instead writes only
// those experts of *_exps.* tensors as float32 slices in list order
// (manifest carries "experts":[...]): the layer comparison routes
// only a few hundred experts and needs them exact.
// --skip-experts records *_exps.* tensors in the manifest only
// ("skipped":true, no data file) for a first pass over the rest.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"

namespace {

int Usage(const char* program) {
  std::cerr << "usage: " << program
            << " MODEL.gguf OUTDIR [--pack-experts] [--expert-list FILE]"
               " [--skip-experts] PREFIX [PREFIX...]\n";
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    return Usage(argv[0]);
  }
  const std::string model_path = argv[1];
  const std::string out_dir = argv[2];
  bool pack_experts = false;
  bool skip_experts = false;
  std::vector<std::uint32_t> expert_list;
  std::vector<std::string> prefixes;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--pack-experts") {
      pack_experts = true;
    } else if (arg == "--skip-experts") {
      skip_experts = true;
    } else if (arg == "--expert-list" && i + 1 < argc) {
      std::ifstream in(argv[++i]);
      std::uint32_t e = 0;
      bool ok = static_cast<bool>(in);
      while (ok && (in >> e)) {
        expert_list.push_back(e);
      }
      if (!ok || expert_list.empty()) {
        std::cerr << "hy4_dump_weights: bad expert list\n";
        return 1;
      }
    } else {
      prefixes.emplace_back(argv[i]);
    }
  }
  if (prefixes.empty() ||
      (pack_experts && (!expert_list.empty() || skip_experts)) ||
      (skip_experts && !expert_list.empty())) {
    return Usage(argv[0]);
  }

  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (reader == nullptr) {
    std::cerr << "hy4_dump_weights: open failed: " << error << '\n';
    return 1;
  }
  std::ofstream manifest(out_dir + "/manifest.jsonl",
                         std::ios::binary | std::ios::trunc);
  if (!manifest) {
    std::cerr << "hy4_dump_weights: cannot write manifest in " << out_dir
              << '\n';
    return 1;
  }

  std::size_t written = 0;
  for (const auto& tensor : reader->GetTensors()) {
    bool wanted = false;
    for (const std::string& prefix : prefixes) {
      if (tensor.name.starts_with(prefix)) {
        wanted = true;
        break;
      }
    }
    if (!wanted) {
      continue;
    }
    const std::uint64_t elements = tensor.ElementCount();
    if (tensor.dimensions.empty() || tensor.data == nullptr || elements == 0) {
      std::cerr << "hy4_dump_weights: unusable tensor " << tensor.name << '\n';
      return 1;
    }
    if (skip_experts && tensor.name.find("_exps.") != std::string_view::npos) {
      manifest << "{\"name\":\"" << tensor.name << "\",\"dims\":[";
      for (std::size_t d = 0; d < tensor.dimensions.size(); ++d) {
        manifest << (d != 0 ? "," : "") << tensor.dimensions[d];
      }
      manifest << "],\"type\":" << static_cast<int>(tensor.type)
               << ",\"skipped\":true}\n";
      ++written;
      continue;
    }
    if (pack_experts && tensor.name.find("_exps.") != std::string_view::npos) {
      const std::string path =
          out_dir + "/" + std::string(tensor.name) + ".raw";
      std::ofstream raw(path, std::ios::binary | std::ios::trunc);
      if (!raw) {
        std::cerr << "hy4_dump_weights: cannot write " << path << '\n';
        return 1;
      }
      raw.write(static_cast<const char*>(tensor.data),
                static_cast<std::streamsize>(tensor.size_bytes));
      if (!raw) {
        std::cerr << "hy4_dump_weights: write failed " << path << '\n';
        return 1;
      }
      manifest << "{\"name\":\"" << tensor.name << "\",\"dims\":[";
      for (std::size_t d = 0; d < tensor.dimensions.size(); ++d) {
        manifest << (d != 0 ? "," : "") << tensor.dimensions[d];
      }
      manifest << "],\"type\":" << static_cast<int>(tensor.type)
               << ",\"packed\":true}\n";
      ++written;
      continue;
    }
    if (!expert_list.empty() &&
        tensor.name.find("_exps.") != std::string_view::npos) {
      if (tensor.dimensions.size() != 3) {
        std::cerr << "hy4_dump_weights: expert tensor is not 3-D: "
                  << tensor.name << '\n';
        return 1;
      }
      const std::size_t k = static_cast<std::size_t>(tensor.dimensions[0]);
      const std::size_t per_expert =
          static_cast<std::size_t>(tensor.dimensions[1]);
      const std::size_t experts =
          static_cast<std::size_t>(tensor.dimensions[2]);
      const std::size_t rows = static_cast<std::size_t>(elements / k);
      const std::size_t row_bytes = tensor.size_bytes / rows;
      const auto* src = static_cast<const std::uint8_t*>(tensor.data);
      std::vector<float> all;
      all.reserve(expert_list.size() * per_expert * k);
      std::vector<float> row(k);
      for (const std::uint32_t e : expert_list) {
        if (e >= experts) {
          std::cerr << "hy4_dump_weights: expert " << e << " out of range "
                    << tensor.name << '\n';
          return 1;
        }
        for (std::size_t r = 0; r < per_expert; ++r) {
          const std::size_t at =
              (static_cast<std::size_t>(e) * per_expert + r) * row_bytes;
          if (tensor.type == superroc::core::GgmlType::kQ5_0_ROCMFP5) {
            superroc::quant::DequantizeROCMFP5(src + at, row.data(), k);
          } else if (superroc::quant::IsSupported(tensor.type)) {
            superroc::quant::Dequantize(tensor.type, src + at, row.data(), k);
          } else {
            std::cerr << "hy4_dump_weights: unsupported type "
                      << static_cast<int>(tensor.type) << " for " << tensor.name
                      << '\n';
            return 1;
          }
          all.insert(all.end(), row.begin(), row.end());
        }
      }
      const std::string path =
          out_dir + "/" + std::string(tensor.name) + ".f32";
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      if (!out) {
        std::cerr << "hy4_dump_weights: cannot write " << path << '\n';
        return 1;
      }
      out.write(reinterpret_cast<const char*>(all.data()),
                static_cast<std::streamsize>(all.size() * sizeof(float)));
      if (!out) {
        std::cerr << "hy4_dump_weights: write failed " << path << '\n';
        return 1;
      }
      manifest << "{\"name\":\"" << tensor.name << "\",\"dims\":[";
      for (std::size_t d = 0; d < tensor.dimensions.size(); ++d) {
        manifest << (d != 0 ? "," : "") << tensor.dimensions[d];
      }
      manifest << "],\"type\":" << static_cast<int>(tensor.type)
               << ",\"experts\":[";
      for (std::size_t i = 0; i < expert_list.size(); ++i) {
        manifest << (i != 0 ? "," : "") << expert_list[i];
      }
      manifest << "]}\n";
      ++written;
      continue;
    }
    const std::size_t k = static_cast<std::size_t>(tensor.dimensions[0]);
    if (elements % k != 0) {
      std::cerr << "hy4_dump_weights: row does not divide tensor "
                << tensor.name << '\n';
      return 1;
    }
    const std::size_t rows = static_cast<std::size_t>(elements / k);
    const std::size_t row_bytes = tensor.size_bytes / rows;
    std::vector<float> row(k);
    std::vector<float> all(static_cast<std::size_t>(elements));
    const auto* src = static_cast<const std::uint8_t*>(tensor.data);
    for (std::size_t r = 0; r < rows; ++r) {
      if (tensor.type == superroc::core::GgmlType::kQ5_0_ROCMFP5) {
        superroc::quant::DequantizeROCMFP5(src + r * row_bytes, row.data(), k);
      } else if (superroc::quant::IsSupported(tensor.type)) {
        superroc::quant::Dequantize(tensor.type, src + r * row_bytes,
                                    row.data(), k);
      } else {
        std::cerr << "hy4_dump_weights: unsupported type "
                  << static_cast<int>(tensor.type) << " for " << tensor.name
                  << '\n';
        return 1;
      }
      std::memcpy(all.data() + r * k, row.data(), k * sizeof(float));
    }
    const std::string path = out_dir + "/" + std::string(tensor.name) + ".f32";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::cerr << "hy4_dump_weights: cannot write " << path << '\n';
      return 1;
    }
    out.write(reinterpret_cast<const char*>(all.data()),
              static_cast<std::streamsize>(all.size() * sizeof(float)));
    if (!out) {
      std::cerr << "hy4_dump_weights: write failed " << path << '\n';
      return 1;
    }
    manifest << "{\"name\":\"" << tensor.name << "\",\"dims\":[";
    for (std::size_t d = 0; d < tensor.dimensions.size(); ++d) {
      manifest << (d != 0 ? "," : "") << tensor.dimensions[d];
    }
    manifest << "],\"type\":" << static_cast<int>(tensor.type) << "}\n";
    ++written;
  }
  std::cout << "hy4_dump_weights: " << written << " tensor(s)\n";
  return written != 0 ? 0 : 1;
}
