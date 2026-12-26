// Inkling 2 vision tower. Gate:
//   e_llama = rel L2(ref-Q8, ref-F16)
//   e_ours  = rel L2(our Q8 tower, ref-F16)
//   e_f16   = rel L2(our F16 tower, ref-F16)
// PASS when e_ours <= 1.25 * e_llama, e_f16 <= 1e-2, and the token count
// matches the reference. rel L2(a, b) = ||a-b|| / ||b||, b the reference.
//   SUPERROC_INK_MMPROJ       Q8_0 mmproj
//   SUPERROC_INK_MMPROJ_F16   F16 mmproj
//   SUPERROC_INK_IMAGE        test image
//   SUPERROC_INK_VISREF       ref-Q8 (int32 n_tokens, int32 width, f32)
//   SUPERROC_INK_VISREF_F16   ref-F16, same layout
//   SUPERROC_INK_VIS_OUT      optional dir; writes our-q8.bin and our-f16.bin
//   SUPERROC_INK_VIS_STAGE    optional dir of per-layer bins (diagnostic)
// Unset path variables use the default paths. Exit 0 pass, 1 fail.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/inkling2/vision/encoder.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_vision_test built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;
using superroc::models::inkling2::vision::Encoder;

namespace {

std::string EnvOr(const char* key, const char* fallback) {
  const char* value = std::getenv(key);
  if (value != nullptr && value[0] != '\0')
    return value;
  return fallback;
}

bool Fail(const std::string& message) {
  std::cerr << "FAIL " << message << "\n";
  return false;
}

struct Ref {
  std::int32_t n_tokens = 0;
  std::int32_t width = 0;
  std::vector<float> data;
};

Ref LoadRef(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  Ref ref;
  in.read(reinterpret_cast<char*>(&ref.n_tokens), sizeof(ref.n_tokens));
  in.read(reinterpret_cast<char*>(&ref.width), sizeof(ref.width));
  if (!in || ref.n_tokens <= 0 || ref.width <= 0)
    throw std::runtime_error("bad ref header " + path.string());
  ref.data.assign(static_cast<std::size_t>(ref.n_tokens) * ref.width, 0.F);
  in.read(reinterpret_cast<char*>(ref.data.data()),
          static_cast<std::streamsize>(ref.data.size() * sizeof(float)));
  if (!in)
    throw std::runtime_error("short ref body " + path.string());
  return ref;
}

struct Diff {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double sum_left = 0.0;
  double sum_right = 0.0;
};

// ||left - right|| / ||right||. right is the reference.
Diff RelL2(const std::vector<float>& left, const std::vector<float>& right) {
  if (left.size() != right.size() || left.empty())
    throw std::runtime_error("rel L2 size mismatch");
  Diff diff;
  double err2 = 0.0;
  double ref2 = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    const double a = left[i];
    const double b = right[i];
    if (!std::isfinite(a) || !std::isfinite(b))
      throw std::runtime_error("non-finite at " + std::to_string(i));
    const double d = a - b;
    diff.sum_left += a;
    diff.sum_right += b;
    err2 += d * d;
    ref2 += b * b;
    diff.max_abs = std::max(diff.max_abs, OrInf(std::abs(d)));
  }
  diff.rel_l2 = std::sqrt(err2) / std::sqrt(ref2);
  return diff;
}

void WriteBin(const fs::path& path, std::int32_t n_tokens, std::int32_t width,
              const std::vector<float>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&n_tokens), sizeof(n_tokens));
  out.write(reinterpret_cast<const char*>(&width), sizeof(width));
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!out)
    throw std::runtime_error("write failed " + path.string());
}

void ReportStages() {
  const char* stage_dir = std::getenv("SUPERROC_INK_VIS_STAGE");
  if (stage_dir == nullptr || stage_dir[0] == '\0')
    return;
  std::vector<std::string> stage_names = {
      "layer_inp_normed-0", "Qcur-0",        "Kcur-0", "Vcur-0",
      "kqv_out-0",          "pixel_shuffle", "ffn_up", "ffn_gelu_erf"};
  for (int layer = 0; layer < 23; ++layer)
    stage_names.push_back("layer_out-" + std::to_string(layer));
  for (const std::string& name : stage_names) {
    const fs::path ref_bin = fs::path(stage_dir) / ("ref-" + name + ".bin");
    const fs::path our_bin = fs::path(stage_dir) / ("our-" + name + ".bin");
    std::ifstream ref_in(ref_bin, std::ios::binary);
    std::ifstream our_in(our_bin, std::ios::binary);
    if (!ref_in || !our_in)
      continue;
    ref_in.seekg(0, std::ios::end);
    our_in.seekg(0, std::ios::end);
    const auto ref_bytes = static_cast<std::size_t>(ref_in.tellg());
    const auto our_bytes = static_cast<std::size_t>(our_in.tellg());
    if (ref_bytes != our_bytes || ref_bytes % sizeof(float) != 0) {
      std::cout << "STAGE-REL " << name << " size_mismatch ref=" << ref_bytes
                << " our=" << our_bytes << "\n";
      continue;
    }
    const auto n = ref_bytes / sizeof(float);
    ref_in.seekg(0);
    our_in.seekg(0);
    std::vector<float> rv(n), ov(n);
    ref_in.read(reinterpret_cast<char*>(rv.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
    our_in.read(reinterpret_cast<char*>(ov.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
    const Diff diff = RelL2(ov, rv);
    std::cout << "STAGE-REL " << name << " rel_l2=" << diff.rel_l2
              << " max_abs=" << diff.max_abs << "\n";
  }
}

Encoder::Output EncodeFile(const fs::path& projector,
                           const superroc::core::Image& image) {
  std::string error;
  const auto encoder = Encoder::Open(projector, &error);
  if (!encoder)
    throw std::runtime_error("open " + projector.string() + ": " + error);
  if (encoder->OutputWidth() != 2304)
    throw std::runtime_error("width " + std::to_string(encoder->OutputWidth()));
  if (encoder->TokensFor(static_cast<int>(image.height),
                         static_cast<int>(image.width)) != 144)
    throw std::runtime_error("TokensFor");
  auto output = encoder->Encode(image, &error);
  if (output.data.empty())
    throw std::runtime_error("encode " + projector.string() + ": " + error);
  return output;
}

}  // namespace

int main() {
  try {
    const fs::path q8 = EnvOr("SUPERROC_INK_MMPROJ", "");
    const fs::path f16 = EnvOr("SUPERROC_INK_MMPROJ_F16", "");
    const fs::path image_path = EnvOr("SUPERROC_INK_IMAGE", "");
    const fs::path ref_q8_path = EnvOr("SUPERROC_INK_VISREF", "");
    const fs::path ref_f16_path = EnvOr("SUPERROC_INK_VISREF_F16", "");

    for (const fs::path& path :
         {q8, f16, image_path, ref_q8_path, ref_f16_path}) {
      if (!fs::is_regular_file(path)) {
        std::cout << "SKIP missing " << path << "\n";
        return 77;
      }
    }

    const Ref ref_q8 = LoadRef(ref_q8_path);
    const Ref ref_f16 = LoadRef(ref_f16_path);
    if (ref_q8.n_tokens != 144 || ref_q8.width != 2304 ||
        ref_f16.n_tokens != 144 || ref_f16.width != 2304 ||
        ref_q8.data.size() != ref_f16.data.size()) {
      return Fail("ref shape") ? 0 : 1;
    }

    const auto bytes = superroc::core::ReadImageFile(image_path);
    const auto image = superroc::core::DecodeImage(bytes);
    if (image.width != 448 || image.height != 448) {
      return Fail("image " + std::to_string(image.width) + "x" +
                  std::to_string(image.height))
                 ? 0
                 : 1;
    }

    const auto out_q8 = EncodeFile(q8, image);
    const auto out_f16 = EncodeFile(f16, image);
    if (out_q8.n_tokens != 144 || out_q8.width != 2304 ||
        out_f16.n_tokens != 144 || out_f16.width != 2304 ||
        out_q8.data.size() != ref_f16.data.size() ||
        out_f16.data.size() != ref_f16.data.size()) {
      return Fail("shape ours q8 " + std::to_string(out_q8.n_tokens) + "x" +
                  std::to_string(out_q8.width) + " f16 " +
                  std::to_string(out_f16.n_tokens) + "x" +
                  std::to_string(out_f16.width))
                 ? 0
                 : 1;
    }

    const char* out_dir = std::getenv("SUPERROC_INK_VIS_OUT");
    if (out_dir != nullptr && out_dir[0] != '\0') {
      fs::create_directories(out_dir);
      WriteBin(fs::path(out_dir) / "our-q8.bin", out_q8.n_tokens, out_q8.width,
               out_q8.data);
      WriteBin(fs::path(out_dir) / "our-f16.bin", out_f16.n_tokens,
               out_f16.width, out_f16.data);
    }

    ReportStages();

    const Diff e_llama = RelL2(ref_q8.data, ref_f16.data);
    const Diff e_ours = RelL2(out_q8.data, ref_f16.data);
    const Diff e_f16 = RelL2(out_f16.data, ref_f16.data);
    const double limit = 1.25 * e_llama.rel_l2;

    std::cout.setf(std::ios::fixed);
    std::cout.precision(9);
    std::cout << "INKVIS-V2B n_tokens=" << out_q8.n_tokens
              << " width=" << out_q8.width << " e_llama=" << e_llama.rel_l2
              << " e_ours=" << e_ours.rel_l2
              << " ratio=" << (e_ours.rel_l2 / e_llama.rel_l2)
              << " limit=" << limit << " e_f16=" << e_f16.rel_l2
              << " sum_ref_q8=" << e_llama.sum_left
              << " sum_ref_f16=" << e_llama.sum_right
              << " sum_ours_q8=" << e_ours.sum_left
              << " sum_ours_f16=" << e_f16.sum_left
              << " max_abs_ours=" << e_ours.max_abs
              << " max_abs_f16=" << e_f16.max_abs << "\n";

    if (!(e_ours.rel_l2 <= limit))
      return Fail("e_ours above 1.25 * e_llama") ? 0 : 1;
    if (!(e_f16.rel_l2 <= 1e-2))
      return Fail("e_f16 above 1e-2") ? 0 : 1;
    std::cout << "PASS\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}

#endif
