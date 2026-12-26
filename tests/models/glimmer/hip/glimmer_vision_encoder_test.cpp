// Super ROC HIP Muse-Glimmer vision encoder vs a plain-f32 numpy oracle of the
// same weights: flat cosine >= 0.9999 and per-token minimum cosine >= 0.999 on
// the final embedding and on layer outputs 0/12/25/49. The f32 weight mode and
// the optional f16 weight mode (SUPERROC_GLIMMER_VISION_WEIGHTS) are gated;
// bf16 is reported for information only.
//
// Inputs (skip with 77 when unset or missing):
//   SUPERROC_GLIMMER_VISION_MMPROJ  projector GGUF
//   SUPERROC_GLIMMER_VISION_REF     directory holding the oracle's .npy files
//                                    (pixels, sp_perm, inv_perm, ds_perm,
//                                    pos_w, pos_h, sp_mask, after_posemb,
//                                    pre_ln, layer_out-N, emb)
// Exit 0 pass, 1 fail, 77 skip.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "src/models/glimmer/vision/encoder.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL glimmer_vision_encoder_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

namespace vision = superroc::models::glimmer::vision;
namespace fs = std::filesystem;

constexpr int kSkip = 77;

std::string EnvOr(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' ? std::string(value) : fallback;
}

struct NpyArray {
  bool floats{true};
  std::vector<std::size_t> shape;
  std::vector<float> f32;
  std::vector<std::int32_t> i32;

  [[nodiscard]] std::size_t Size() const {
    std::size_t size = 1;
    for (const auto dimension : shape)
      size *= dimension;
    return size;
  }
  [[nodiscard]] std::size_t Rows() const {
    return shape.size() == 2 ? shape[0] : 0;
  }
  [[nodiscard]] std::size_t Columns() const {
    return shape.size() == 2 ? shape[1] : 0;
  }
  [[nodiscard]] const float* Floats() const { return f32.data(); }
  [[nodiscard]] const std::int32_t* Ints() const { return i32.data(); }
};

bool LoadNpy(const fs::path& path, NpyArray* out) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    return false;
  std::string bytes((std::istreambuf_iterator<char>(file)),
                    std::istreambuf_iterator<char>());
  if (bytes.size() < 12 || bytes.compare(0, 6, "\x93NUMPY") != 0)
    return false;
  const unsigned major = static_cast<unsigned char>(bytes[6]);
  std::size_t header_start = 10;
  std::uint32_t header_length = 0;
  if (major == 1) {
    header_length = static_cast<unsigned char>(bytes[8]) |
                    (static_cast<unsigned char>(bytes[9]) << 8);
  } else {
    header_start = 12;
    std::memcpy(&header_length, bytes.data() + 8, 4);
  }
  if (header_start + header_length > bytes.size())
    return false;
  const std::string header = bytes.substr(header_start, header_length);
  const auto descr_at = header.find("'descr'");
  const auto shape_at = header.find("'shape'");
  if (descr_at == std::string::npos || shape_at == std::string::npos)
    return false;
  const auto quote = header.find('\'', descr_at + 7);
  const auto quote_end = header.find('\'', quote + 1);
  if (quote == std::string::npos || quote_end == std::string::npos)
    return false;
  const std::string descr = header.substr(quote + 1, quote_end - quote - 1);
  if (descr == "<f4")
    out->floats = true;
  else if (descr == "<i4")
    out->floats = false;
  else
    return false;
  const auto open = header.find('(', shape_at);
  const auto close = header.find(')', open);
  if (open == std::string::npos || close == std::string::npos)
    return false;
  out->shape.clear();
  std::size_t cursor = open + 1;
  while (cursor < close) {
    while (cursor < close && (header[cursor] == ' ' || header[cursor] == ','))
      ++cursor;
    if (cursor >= close)
      break;
    std::size_t value = 0;
    while (cursor < close && header[cursor] >= '0' && header[cursor] <= '9') {
      value = value * 10 + static_cast<std::size_t>(header[cursor] - '0');
      ++cursor;
    }
    out->shape.push_back(value);
  }
  const std::size_t data_start = header_start + header_length;
  const std::size_t count = out->Size();
  if (data_start + count * 4 > bytes.size())
    return false;
  if (out->floats) {
    out->f32.resize(count);
    std::memcpy(out->f32.data(), bytes.data() + data_start, count * 4);
  } else {
    out->i32.resize(count);
    std::memcpy(out->i32.data(), bytes.data() + data_start, count * 4);
  }
  return true;
}

struct Metric {
  double flat_cosine{0.0};
  double min_token_cosine{0.0};
  double max_abs_diff{0.0};
  bool finite{true};
};

Metric Compare(const std::vector<float>& got, const NpyArray& reference) {
  Metric metric;
  const std::size_t rows = reference.Rows();
  const std::size_t columns = reference.Columns();
  if (rows == 0 || columns == 0 || got.size() != rows * columns) {
    metric.finite = false;
    return metric;
  }
  double dot = 0.0;
  double got_norm = 0.0;
  double ref_norm = 0.0;
  double minimum = 1.0;
  for (std::size_t row = 0; row < rows; ++row) {
    double row_dot = 0.0;
    double row_got = 0.0;
    double row_ref = 0.0;
    for (std::size_t column = 0; column < columns; ++column) {
      const double a = got[row * columns + column];
      const double b = reference.Floats()[row * columns + column];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        metric.finite = false;
        return metric;
      }
      row_dot += a * b;
      row_got += a * a;
      row_ref += b * b;
      metric.max_abs_diff =
          std::max(metric.max_abs_diff, OrInf(std::fabs(a - b)));
    }
    const double cosine =
        row_dot / (std::sqrt(row_got) * std::sqrt(row_ref) + 1e-30);
    minimum = std::min(minimum, cosine);
    dot += row_dot;
    got_norm += row_got;
    ref_norm += row_ref;
  }
  metric.flat_cosine =
      dot / (std::sqrt(got_norm) * std::sqrt(ref_norm) + 1e-30);
  metric.min_token_cosine = minimum;
  return metric;
}

bool Passes(const Metric& metric, const char* name, bool gate) {
  // Pin the precision: the BLAS stack may leave std::cout at two digits.
  std::cout << std::setprecision(8) << "  " << name
            << ": flat_cos=" << metric.flat_cosine
            << " min_token_cos=" << metric.min_token_cosine
            << " max_abs_diff=" << metric.max_abs_diff;
  if (!gate) {
    std::cout << " (info)\n";
    return true;
  }
  const bool pass = metric.finite && metric.flat_cosine >= 0.9999 &&
                    metric.min_token_cosine >= 0.999;
  std::cout << (pass ? " PASS\n" : " FAIL (need flat>=0.9999, min>=0.999)\n");
  return pass;
}

// SUPERROC_GLIMMER_VISION_DUMP=DIR also writes every stage the f32 run
// observed as DIR/<stage>.npy ([n] float32) for offline comparison.
void SaveNpy(const fs::path& path, const float* data, std::size_t count) {
  const std::string header =
      "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
      std::to_string(count) + ",), }";
  std::string padded = header;
  padded.resize(header.size() + (64 - (10 + header.size() + 1) % 64), ' ');
  padded += '\n';
  std::ofstream file(path, std::ios::binary);
  file.write("\x93NUMPY\x01\x00", 8);
  const unsigned char size[2] = {
      static_cast<unsigned char>(padded.size() & 0xFF),
      static_cast<unsigned char>(padded.size() >> 8)};
  file.write(reinterpret_cast<const char*>(size), 2);
  file.write(padded.data(), static_cast<std::streamsize>(padded.size()));
  file.write(reinterpret_cast<const char*>(data),
             static_cast<std::streamsize>(count * sizeof(float)));
}

struct Inputs {
  NpyArray pixels, sp_perm, inv_perm, ds_perm, pos_w, pos_h, sp_mask;
};

struct References {
  NpyArray emb, after_posemb, pre_ln;
  std::map<int, NpyArray> layers;
};

}  // namespace

int main() {
  const std::string mmproj = EnvOr("SUPERROC_GLIMMER_VISION_MMPROJ", "");
  const std::string refdir = EnvOr("SUPERROC_GLIMMER_VISION_REF", "");
  const std::string dumpdir = EnvOr("SUPERROC_GLIMMER_VISION_DUMP", "");
  if (mmproj.empty() || refdir.empty()) {
    std::cerr
        << "SKIP glimmer_vision_encoder_test: set "
           "SUPERROC_GLIMMER_VISION_MMPROJ and SUPERROC_GLIMMER_VISION_REF\n";
    return kSkip;
  }
  if (!fs::is_regular_file(mmproj)) {
    std::cerr << "SKIP projector missing: " << mmproj << '\n';
    return kSkip;
  }
  const auto load = [&](const std::string& name) -> NpyArray {
    NpyArray array;
    if (!LoadNpy(fs::path(refdir) / (name + ".npy"), &array)) {
      std::cerr << "SKIP missing reference " << refdir << "/" << name
                << ".npy\n";
      std::exit(kSkip);
    }
    return array;
  };

  Inputs in;
  in.pixels = load("pixels");
  in.sp_perm = load("sp_perm");
  in.inv_perm = load("inv_perm");
  in.ds_perm = load("ds_perm");
  in.pos_w = load("pos_w");
  in.pos_h = load("pos_h");
  in.sp_mask = load("sp_mask");
  References ref;
  ref.emb = load("emb");
  ref.after_posemb = load("after_posemb");
  ref.pre_ln = load("pre_ln");
  for (const int layer : {0, 12, 25, 49})
    ref.layers.emplace(layer, load("layer_out-" + std::to_string(layer)));

  if (in.pixels.shape.size() != 3) {
    std::cerr << "FAIL pixels must be [3,H,W]\n";
    return 1;
  }
  std::cout << "glimmer_vision_encoder_test: projector " << mmproj << "\n";
  std::cout << "  reference " << refdir << "\n";

  // One encode per weight mode; each mode uploads its own copy of the tower.
  const auto run = [&](const std::string& mode, bool gate, bool dump) -> bool {
    if (setenv("SUPERROC_GLIMMER_VISION_WEIGHTS", mode.c_str(), 1) != 0) {
      std::cerr << "FAIL cannot set SUPERROC_GLIMMER_VISION_WEIGHTS\n";
      std::exit(1);
    }
    std::map<std::string, std::vector<float>> stages;
    const auto observer = [&](std::string_view stage,
                              std::span<const float> data) {
      stages.emplace(std::string(stage),
                     std::vector<float>(data.begin(), data.end()));
    };
    std::cout << "weight mode " << mode << ":\n";
    try {
      auto encoder = vision::Encoder::Open(mmproj, 6656);
      encoder->Upload();
      std::cout << "  resident weights " << encoder->ResidentBytes() / (1 << 20)
                << " MiB\n";
      vision::EncodeInputs inputs;
      inputs.pixels =
          std::span<const float>(in.pixels.Floats(), in.pixels.Size());
      inputs.width = static_cast<std::uint32_t>(in.pixels.shape[2]);
      inputs.height = static_cast<std::uint32_t>(in.pixels.shape[1]);
      inputs.sp_perm =
          std::span<const std::int32_t>(in.sp_perm.Ints(), in.sp_perm.Size());
      inputs.inv_perm =
          std::span<const std::int32_t>(in.inv_perm.Ints(), in.inv_perm.Size());
      inputs.ds_perm =
          std::span<const std::int32_t>(in.ds_perm.Ints(), in.ds_perm.Size());
      inputs.pos_w =
          std::span<const std::int32_t>(in.pos_w.Ints(), in.pos_w.Size());
      inputs.pos_h =
          std::span<const std::int32_t>(in.pos_h.Ints(), in.pos_h.Size());
      inputs.sp_mask =
          std::span<const float>(in.sp_mask.Floats(), in.sp_mask.Size());
      const auto embedding = encoder->Encode(inputs, observer);
      if (!embedding) {
        std::cerr << "FAIL encoder returned no embedding\n";
        std::exit(1);
      }
    } catch (const std::exception& error) {
      std::cerr << "FAIL encoder threw: " << error.what() << '\n';
      std::exit(1);
    }
    bool pass = true;
    const auto require_stage =
        [&](const std::string& name) -> const std::vector<float>& {
      const auto it = stages.find(name);
      if (it == stages.end()) {
        std::cerr << "FAIL observer did not report " << name << '\n';
        std::exit(1);
      }
      return it->second;
    };
    std::cout << "HIP vs plain-f32 numpy oracle"
              << (gate ? " (gate):\n" : " (information):\n");
    pass = Passes(Compare(require_stage("embedding"), ref.emb), "embedding",
                  gate) &&
           pass;
    for (const auto& [layer, reference] : ref.layers) {
      const std::string name = "layer" + std::to_string(layer);
      pass =
          Passes(Compare(require_stage(name), reference), name.c_str(), gate) &&
          pass;
    }
    std::cout << "HIP vs plain-f32 numpy oracle (diagnostic):\n";
    Passes(Compare(require_stage("after_posemb"), ref.after_posemb),
           "after_posemb", false);
    Passes(Compare(require_stage("pre_ln"), ref.pre_ln), "pre_ln", false);
    if (dump && !dumpdir.empty()) {
      fs::create_directories(dumpdir);
      for (const auto& [stage, data] : stages) {
        SaveNpy(fs::path(dumpdir) / (stage + ".npy"), data.data(), data.size());
      }
      std::cout << "dumped " << stages.size() << " stages to " << dumpdir
                << "\n";
    }
    return pass;
  };

  bool pass = run("f32", true, true);
  pass = run("f16", true, false) && pass;
  (void)run("bf16", false, false);
  (void)setenv("SUPERROC_GLIMMER_VISION_WEIGHTS", "f32", 1);
  std::cout << (pass ? "PASS glimmer_vision_encoder_test\n"
                     : "FAIL glimmer_vision_encoder_test\n");
  return pass ? 0 : 1;
}

#endif  // ENGINE_ENABLE_HIP
