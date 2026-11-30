// Runs the Ling-3.2-air vision path (decode -> dynamic-size resize -> tower) on one
// image. With SUPERROC_LING3_VISION_DUMP set to a file prefix, the tower writes the
// resized RGB, the normalized CHW tensor the patch conv receives, and the output rows,
// so each stage can be compared with llama.cpp's mtmd dump for the same image.
//
// Usage: ling3_vision_dump <mmproj.gguf> <image> <prefix>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/ling3/vision_tower.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace vis = superroc::models::ling3::vision;

namespace {

std::uint64_t Fnv1a(const void* data, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

bool WriteFloats(const std::string& path, const std::vector<float>& v) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
  return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <mmproj.gguf> <image> <prefix>\n", argv[0]);
    return 2;
  }
  const std::string mmproj = argv[1];
  const std::string image_path = argv[2];
  const std::string prefix = argv[3];

  try {
    const std::vector<std::uint8_t> bytes = superroc::core::ReadImageFile(image_path);
    const superroc::core::Image decoded = superroc::core::DecodeImage(bytes);
    const superroc::core::Image resized =
        superroc::models::qwen::vision::ResizeImage(decoded);
    std::printf("SOURCE %ux%u RESIZED %ux%u\n", decoded.width, decoded.height,
                resized.width, resized.height);
    if (resized.pixels.size() !=
        static_cast<std::size_t>(resized.width) * resized.height * 3) {
      std::fprintf(stderr, "ERR: resized pixel size %zu\n", resized.pixels.size());
      return 1;
    }
    if (resized.width % 32 != 0 || resized.height % 32 != 0) {
      std::fprintf(stderr, "ERR: resized size is not a multiple of 32\n");
      return 1;
    }

    std::string error;
    auto tower = vis::VisionTower::Open(mmproj, &error);
    if (!tower) {
      std::fprintf(stderr, "ERR: %s\n", error.c_str());
      return 1;
    }
    std::vector<float> emb = tower->Encode(resized.pixels.data(),
                                          static_cast<int>(resized.height),
                                          static_cast<int>(resized.width), &error);
    if (emb.empty()) {
      std::fprintf(stderr, "ERR: encode: %s\n", error.c_str());
      return 1;
    }
    const int n_embd = tower->OutputWidth();
    const std::size_t n_out = emb.size() / static_cast<std::size_t>(n_embd);
    std::printf("RGB fnv %016llx EMB %zu rows x %d fnv %016llx\n",
                static_cast<unsigned long long>(
                    Fnv1a(resized.pixels.data(), resized.pixels.size())),
                n_out, n_embd,
                static_cast<unsigned long long>(Fnv1a(emb.data(), emb.size() * sizeof(float))));

    if (!WriteFloats(prefix + ".embd_from_tool.f32", emb)) {
      std::fprintf(stderr, "ERR: write\n");
      return 1;
    }
    std::FILE* meta = std::fopen((prefix + ".tool_meta.txt").c_str(), "w");
    if (meta != nullptr) {
      std::fprintf(meta, "source_nx %u\nsource_ny %u\n", decoded.width, decoded.height);
      std::fprintf(meta, "preproc_nx %u\npreproc_ny %u\n", resized.width, resized.height);
      std::fprintf(meta, "patch_grid_x %u\npatch_grid_y %u\n", resized.width / 16,
                   resized.height / 16);
      std::fprintf(meta, "merge_grid_x %u\nmerge_grid_y %u\n", resized.width / 32,
                   resized.height / 32);
      std::fprintf(meta, "n_tokens %zu\nn_embd %d\n", n_out, n_embd);
      std::fprintf(meta, "rgb_fnv1a %016llx\n",
                   static_cast<unsigned long long>(
                       Fnv1a(resized.pixels.data(), resized.pixels.size())));
      std::fprintf(meta, "embd_fnv1a %016llx\n",
                   static_cast<unsigned long long>(
                       Fnv1a(emb.data(), emb.size() * sizeof(float))));
      std::fclose(meta);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERR: %s\n", e.what());
    return 1;
  }
}
