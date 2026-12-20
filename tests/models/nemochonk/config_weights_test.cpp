// The nemochonk config and weight binding, on the model file named on the
// command line. Skips (77) without one.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/weights.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::core::GgufReader;
  using superroc::models::nemochonk::NemoChonkFfnKind;
  using superroc::models::nemochonk::NemoChonkMixerKind;
  using superroc::models::nemochonk::ParseNemoChonkConfig;

  if (argc < 2) {
    std::cerr << "usage: config_weights_test <model.gguf>\n";
    return 77;
  }

  std::string error;
  const auto reader = GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::cerr << "open failed: " << error << '\n';
    return EXIT_FAILURE;
  }

  const auto config = ParseNemoChonkConfig(*reader, &error);
  if (!config.has_value()) {
    std::cerr << "config failed: " << error << '\n';
    return EXIT_FAILURE;
  }

  Check(config->block_count == 41, "block_count 41 (40 trunk + MTP)");
  Check(config->trunk_block_count == 40, "trunk_block_count 40");
  Check(config->nextn_predict_layers == 1, "nextn_predict_layers 1");
  Check(config->IsMtp(40), "block 40 is the MTP block");
  Check(!config->IsMtp(39), "block 39 is a trunk block");

  std::uint32_t gdp = 0;
  std::uint32_t dsa = 0;
  std::uint32_t moe = 0;
  std::uint32_t dense = 0;
  std::uint32_t no_ffn = 0;
  for (std::uint32_t block = 0; block < config->trunk_block_count; ++block) {
    const auto* layer = config->Layer(block);
    if (layer == nullptr) {
      continue;
    }
    if (layer->mixer == NemoChonkMixerKind::kGdp) {
      ++gdp;
    } else {
      ++dsa;
    }
    switch (layer->ffn) {
      case NemoChonkFfnKind::kMoe:
        ++moe;
        break;
      case NemoChonkFfnKind::kDense:
        ++dense;
        break;
      case NemoChonkFfnKind::kNone:
        ++no_ffn;
        break;
    }
  }

  std::cout << "trunk: gdp " << gdp << ", dsa " << dsa << ", moe " << moe
            << ", dense " << dense << ", none " << no_ffn
            << "; MTP block " << config->trunk_block_count << '\n';
  Check(gdp == 32, "32 GDP trunk layers");
  Check(dsa == 8, "8 DSA trunk layers");
  Check(moe == 28, "28 MoE trunk layers");
  Check(dense == 4, "4 dense trunk layers");
  Check(no_ffn == 8, "8 trunk layers without FFN");

  const auto weights =
      superroc::models::nemochonk::Weights::Bind(*reader, *config, &error);
  if (!weights.has_value()) {
    std::cerr << "bind failed: " << error << '\n';
    return EXIT_FAILURE;
  }
  Check(weights->bound_tensors == reader->GetTensorCount(),
        "every tensor bound once (" + std::to_string(weights->bound_tensors) +
            " of " + std::to_string(reader->GetTensorCount()) + ")");
  Check(weights->bound_tensors == 1075, "1075 tensors");

  // One block of each kind, by the fields its kind must fill.
  Check(weights->layers.size() > 40, "41 layer weight sets");
  if (weights->layers.size() > 40) {
    Check(!weights->layers[0].gdp.attn_q.empty() &&
              !weights->layers[0].mlp.ffn_up.empty() &&
              weights->layers[0].mlp.ffn_up_exps.empty(),
          "block 0 is GDP + dense");
    Check(!weights->layers[2].gdp.attn_q.empty() &&
              weights->layers[2].mlp.ffn_norm.empty(),
          "block 2 is GDP without FFN");
    Check(!weights->layers[3].dsa.attn_q.empty() &&
              !weights->layers[3].mlp.ffn_up_exps.empty() &&
              weights->layers[3].mlp.ffn_up.empty(),
          "block 3 is DSA + MoE");
    const auto& mtp = weights->layers[40];
    Check(mtp.mtp && !mtp.nextn_eh_proj.empty() &&
              mtp.attn_hc.read.empty() && !mtp.dsa.attn_q.empty() &&
              !mtp.mlp.ffn_up_exps.empty(),
          "block 40 is the MTP block");
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "config_weights_test: ALL OK\n";
  return EXIT_SUCCESS;
}
