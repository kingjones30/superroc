// QwenDFlashWeights::LoadFromGguf against a wider target: the feature
// encoder's input is n_target_layers x dflash.target_hidden_size, which the
// GGUF may declare when the target's per-position state is wider than the
// draft hidden size (Raon-1-mini: 4 hyper-connection streams x 2560 = 10240).
// Qwen drafters keep the key absent and must load exactly as before.
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/dflash_weights.hpp"

namespace {

constexpr int kSkipped = 77;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

void PutU32(std::vector<std::uint8_t>& o, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    o.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
}

void PutU64(std::vector<std::uint8_t>& o, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    o.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
}

void PutStr(std::vector<std::uint8_t>& o, std::string_view s) {
  PutU64(o, s.size());
  o.insert(o.end(), s.begin(), s.end());
}

void PutKey(std::vector<std::uint8_t>& o, std::string_view key) {
  PutStr(o, key);
}

void AddStr(std::vector<std::uint8_t>& o, std::string_view key,
            std::string_view value) {
  PutKey(o, key);
  PutU32(o, 8);
  PutStr(o, value);
}

void AddU32(std::vector<std::uint8_t>& o, std::string_view key,
            std::uint32_t value) {
  PutKey(o, key);
  PutU32(o, 4);
  PutU32(o, value);
}

void AddF32(std::vector<std::uint8_t>& o, std::string_view key, float value) {
  PutKey(o, key);
  PutU32(o, 6);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  PutU32(o, bits);
}

void AddBool(std::vector<std::uint8_t>& o, std::string_view key, bool value) {
  PutKey(o, key);
  PutU32(o, 7);
  o.push_back(value ? 1 : 0);
}

void AddU32Array(std::vector<std::uint8_t>& o, std::string_view key,
                 const std::vector<std::uint32_t>& values) {
  PutKey(o, key);
  PutU32(o, 9);
  PutU32(o, 4);
  PutU64(o, values.size());
  for (auto v : values) {
    PutU32(o, v);
  }
}

void AddBoolArray(std::vector<std::uint8_t>& o, std::string_view key,
                  const std::vector<bool>& values) {
  PutKey(o, key);
  PutU32(o, 9);
  PutU32(o, 7);
  PutU64(o, values.size());
  for (const bool v : values) {
    o.push_back(v ? 1 : 0);
  }
}

// Extra keys and tensors of a drafter for a target that normalizes its token
// embedding and caps its selector scores (the Inkling 2 DFlash-2 layout).
struct DrafterExtras {
  bool embedding_norm{false};
  // 0: no softcap keys; 1: cap after correction; 2: cap before correction;
  // 3 and 4: the same two written as a word in selector_softcap_mode.
  int softcap_mode{0};
  bool sample_from_anchor{false};
  // Empty: no sliding_window_pattern key.
  std::vector<bool> window_pattern;
  std::vector<std::uint32_t> target_layers{2};
  // 0 keeps the synthetic vocabulary of 16.
  std::uint32_t vocab{0};
};

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::vector<std::uint8_t> raw;
};

Tensor F32Tensor(std::string name, std::vector<std::uint64_t> dims) {
  Tensor t;
  t.name = std::move(name);
  t.dims = std::move(dims);
  std::uint64_t n = 1;
  for (auto d : t.dims) {
    n *= d;
  }
  t.raw.assign(static_cast<std::size_t>(n) * 4, 0);
  return t;
}

std::vector<std::uint8_t> WriteGguf(const std::vector<std::uint8_t>& kv,
                                    std::uint64_t kv_count,
                                    const std::vector<Tensor>& ts) {
  constexpr std::uint32_t kAlign = 32;
  std::vector<std::uint8_t> o;
  o.push_back('G');
  o.push_back('G');
  o.push_back('U');
  o.push_back('F');
  PutU32(o, 3);
  PutU64(o, ts.size());
  PutU64(o, kv_count);
  o.insert(o.end(), kv.begin(), kv.end());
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
    PutU32(o, 0);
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

// Minimal dflash2-style drafter: one selector, one layer, one target tap.
// fc_in is the fc.weight input width (n_taps * target_hidden_size), and
// key_value is what dflash.target_hidden_size declares when the key is present.
std::vector<std::uint8_t> SyntheticDrafter(bool with_target_hidden_key,
                                           std::uint32_t fc_in,
                                           std::uint32_t key_value,
                                           const DrafterExtras& extras = {}) {
  constexpr std::uint32_t kHidden = 32;
  constexpr std::uint32_t kFf = 64;
  constexpr std::uint32_t kHeads = 2;
  constexpr std::uint32_t kKv = 1;
  constexpr std::uint32_t kHeadDim = 16;
  constexpr std::uint32_t kVocab = 16;
  const std::uint32_t vocab = extras.vocab == 0 ? kVocab : extras.vocab;
  constexpr std::uint32_t kRank = 8;
  constexpr std::uint32_t kTopK = 4;
  constexpr std::uint32_t kConvK = 2;
  constexpr std::uint32_t kConvG = 16;
  constexpr std::uint32_t kBlock = 4;
  constexpr std::uint32_t kWindow = 32;
  const std::uint32_t groups = kHidden / kConvG;
  const std::uint32_t dynamic = 2U * kConvK * groups;
  const std::uint32_t attn = kHeads * kHeadDim;
  const std::uint32_t kv = kKv * kHeadDim;

  std::vector<std::uint8_t> kv_bytes;
  std::uint64_t kv_count = 0;
  const auto add = [&](auto fn) {
    fn();
    ++kv_count;
  };
  add([&] { AddStr(kv_bytes, "general.architecture", "dflash"); });
  add([&] { AddU32(kv_bytes, "dflash.embedding_length", kHidden); });
  add([&] { AddU32(kv_bytes, "dflash.feed_forward_length", kFf); });
  add([&] { AddU32(kv_bytes, "dflash.attention.head_count", kHeads); });
  add([&] { AddU32(kv_bytes, "dflash.attention.head_count_kv", kKv); });
  add([&] { AddU32(kv_bytes, "dflash.attention.key_length", kHeadDim); });
  add([&] { AddU32(kv_bytes, "dflash.rope.dimension_count", kHeadDim); });
  add([&] { AddU32(kv_bytes, "dflash.context_length", 128); });
  add([&] { AddU32(kv_bytes, "dflash.block_count", 1); });
  add([&] { AddF32(kv_bytes, "dflash.rope.freq_base", 10000.0F); });
  add([&] { AddU32(kv_bytes, "dflash.block_size", kBlock); });
  add([&] { AddU32(kv_bytes, "dflash.conv_kernel_size", kConvK); });
  add([&] { AddU32(kv_bytes, "dflash.conv_group_size", kConvG); });
  add([&] { AddU32(kv_bytes, "dflash.selector_rank", kRank); });
  add([&] { AddU32(kv_bytes, "dflash.selector_top_k", kTopK); });
  add([&] { AddU32(kv_bytes, "dflash.attention.sliding_window", kWindow); });
  add([&] { AddU32(kv_bytes, "tokenizer.ggml.mask_token_id", 1); });
  add([&] { AddBool(kv_bytes, "dflash.attention.causal", false); });
  add([&] {
    AddU32Array(kv_bytes, "dflash.target_layers", extras.target_layers);
  });
  if (extras.softcap_mode != 0) {
    add([&] { AddF32(kv_bytes, "dflash.final_logit_softcapping", 30.0F); });
    add([&] {
      if (extras.softcap_mode <= 2) {
        AddBool(kv_bytes, "dflash.selector_softcap_after_correction",
                extras.softcap_mode == 1);
      } else {
        AddStr(kv_bytes, "dflash.selector_softcap_mode",
               extras.softcap_mode == 3 ? "after_correction"
                                        : "before_correction");
      }
    });
  }
  if (extras.sample_from_anchor) {
    add([&] { AddBool(kv_bytes, "dflash.sample_from_anchor", true); });
  }
  if (!extras.window_pattern.empty()) {
    add([&] {
      AddBoolArray(kv_bytes, "dflash.attention.sliding_window_pattern",
                   extras.window_pattern);
    });
  }
  if (with_target_hidden_key) {
    add([&] { AddU32(kv_bytes, "dflash.target_hidden_size", key_value); });
  }

  std::vector<Tensor> ts;
  ts.push_back(F32Tensor("selector_predecessor.weight", {kRank, vocab}));
  ts.push_back(F32Tensor("selector_successor.weight", {kRank, vocab}));
  ts.push_back(F32Tensor("selector_hidden.weight", {kHidden, kRank}));
  ts.push_back(F32Tensor("fc.weight", {fc_in, kHidden}));
  ts.push_back(F32Tensor("enc.output_norm.weight", {kHidden}));
  ts.push_back(F32Tensor("output_norm.weight", {kHidden}));
  if (extras.embedding_norm) {
    ts.push_back(F32Tensor("token_embd_norm.weight", {kHidden}));
  }
  ts.push_back(F32Tensor("blk.0.attn_norm.weight", {kHidden}));
  ts.push_back(F32Tensor("blk.0.attn_q.weight", {kHidden, attn}));
  ts.push_back(F32Tensor("blk.0.attn_k.weight", {kHidden, kv}));
  ts.push_back(F32Tensor("blk.0.attn_v.weight", {kHidden, kv}));
  ts.push_back(F32Tensor("blk.0.attn_output.weight", {attn, kHidden}));
  ts.push_back(F32Tensor("blk.0.attn_q_norm.weight", {kHeadDim}));
  ts.push_back(F32Tensor("blk.0.attn_k_norm.weight", {kHeadDim}));
  ts.push_back(F32Tensor("blk.0.ffn_norm.weight", {kHidden}));
  ts.push_back(F32Tensor("blk.0.ffn_gate.weight", {kHidden, kFf}));
  ts.push_back(F32Tensor("blk.0.ffn_up.weight", {kHidden, kFf}));
  ts.push_back(F32Tensor("blk.0.ffn_down.weight", {kFf, kHidden}));
  ts.push_back(F32Tensor("blk.0.attn_conv_base", {kHidden, kConvK, 2}));
  ts.push_back(F32Tensor("blk.0.attn_conv_proj.weight", {kHidden, dynamic}));
  ts.push_back(F32Tensor("blk.0.ffn_conv_base", {kHidden, kConvK, 2}));
  ts.push_back(F32Tensor("blk.0.ffn_conv_proj.weight", {kHidden, dynamic}));
  return WriteGguf(kv_bytes, kv_count, ts);
}

std::optional<superroc::speculative::QwenDFlashWeights> LoadSynth(
    const std::vector<std::uint8_t>& bytes, std::string& error) {
  const auto path = (std::filesystem::temp_directory_path() /
                     "raon1-dflash-loader-synth.gguf")
                        .string();
  {
    std::ofstream out(path, std::ios::binary);
    Expect(out.good(), "open synth gguf");
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    Expect(out.good(), "write synth gguf");
  }
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  Expect(reader != nullptr, "open synth reader: " + error);
  auto weights =
      superroc::speculative::QwenDFlashWeights::LoadFromGguf(*reader, &error);
  std::filesystem::remove(path);
  return weights;
}

// The key sets the encoder input width; without it the draft hidden size and
// the old fc.weight size are required, unchanged.
void TestTargetHiddenSizing() {
  std::string error;
  auto wide = LoadSynth(SyntheticDrafter(true, 64, 64), error);
  Expect(wide.has_value(), "target_hidden_size drafter must load: " + error);
  Expect(wide->dflash_config.target_hidden_size == 64,
         "dflash.target_hidden_size is read");
  Expect(wide->fc_projection.num_elements == 64 * 32,
         "fc.weight binds at n_taps * target_hidden_size x hidden");
  std::cout << "PASS target_hidden_size 64 loads fc.weight [64, 32]"
            << " (taps " << wide->dflash_config.target_layer_ids.size()
            << ")\n";

  error.clear();
  auto narrow = LoadSynth(SyntheticDrafter(false, 32, 0), error);
  Expect(narrow.has_value(), "no key keeps the old fc.weight size: " + error);
  Expect(narrow->dflash_config.target_hidden_size == 32,
         "without the key the target width is the draft hidden size");
  Expect(narrow->fc_projection.num_elements == 32 * 32,
         "old fc.weight size still binds");
  std::cout << "PASS no key loads fc.weight [32, 32] and defaults"
            << " target_hidden_size to hidden\n";

  error.clear();
  auto mismatched = LoadSynth(SyntheticDrafter(false, 64, 0), error);
  Expect(!mismatched.has_value(),
         "a wider fc.weight without the key must be rejected");
  Expect(error.find("fc.weight") != std::string::npos,
         "the mismatch names fc.weight: " + error);
  std::cout << "PASS wider fc.weight without the key fails: " << error << "\n";

  error.clear();
  auto zero = LoadSynth(SyntheticDrafter(true, 32, 0), error);
  Expect(!zero.has_value(), "a zero dflash.target_hidden_size is rejected");
  Expect(error.find("target_hidden_size") != std::string::npos,
         "the zero-width error names the key: " + error);
  std::cout << "PASS zero target_hidden_size fails: " << error << "\n";
}

// The Inkling 2 DFlash-2 keys: the target's embedding norm binds, the
// after-correction cap is read, a before-correction cap is refused, the
// stored tap ids survive beside the selector path's N - 1 rewrite, and the
// sliding-window pattern is recorded. Files without the keys load as before.
void TestEmbeddingNormSoftcapAndTaps() {
  std::string error;
  DrafterExtras ink;
  ink.embedding_norm = true;
  ink.softcap_mode = 1;
  ink.window_pattern = {true};
  ink.target_layers = {5, 23, 41, 48};
  auto loaded = LoadSynth(SyntheticDrafter(false, 4 * 32, 0, ink), error);
  Expect(loaded.has_value(), "Inkling-style drafter must load: " + error);
  const auto& df = loaded->dflash_config;
  Expect(!loaded->embedding_norm.empty() &&
             loaded->embedding_norm.num_elements == 32,
         "token_embd_norm.weight binds as the embedding norm");
  Expect(df.selector_softcap == 30.0F, "after-correction cap 30 is read");
  Expect(df.every_layer_windowed, "an all-true pattern windows every layer");
  Expect(
      df.stored_target_layer_ids == std::vector<std::uint32_t>({5, 23, 41, 48}),
      "stored tap ids are kept as written");
  Expect(df.target_layer_ids == std::vector<std::uint32_t>({4, 22, 40, 47}),
         "the selector path still rewrites N to N - 1");
  std::cout << "PASS embedding norm, cap 30, stored taps 5,23,41,48\n";

  error.clear();
  DrafterExtras before = ink;
  before.softcap_mode = 2;
  auto early = LoadSynth(SyntheticDrafter(false, 4 * 32, 0, before), error);
  Expect(early.has_value(), "a before-correction cap still loads: " + error);
  Expect(early->dflash_config.softcap_before_correction &&
             early->dflash_config.selector_softcap == 0.0F,
         "a before-correction cap is recorded, not applied");
  std::cout << "PASS before-correction cap is recorded and not applied\n";

  for (const int mode : {3, 4}) {
    error.clear();
    DrafterExtras word = ink;
    word.softcap_mode = mode;
    auto named = LoadSynth(SyntheticDrafter(false, 4 * 32, 0, word), error);
    Expect(named.has_value(), "a cap named by a word loads: " + error);
    Expect(
        named->dflash_config.selector_softcap == (mode == 3 ? 30.0F : 0.0F) &&
            named->dflash_config.softcap_before_correction == (mode == 4),
        "selector_softcap_mode says the same as the flag");
  }
  std::cout << "PASS selector_softcap_mode is read like the flag\n";

  error.clear();
  DrafterExtras mixed = ink;
  mixed.window_pattern = {false};
  auto partial = LoadSynth(SyntheticDrafter(false, 4 * 32, 0, mixed), error);
  Expect(partial.has_value(), "a mixed pattern still loads: " + error);
  Expect(!partial->dflash_config.every_layer_windowed,
         "a false entry is recorded");
  std::cout << "PASS window pattern with a false entry is recorded\n";

  error.clear();
  auto plain = LoadSynth(SyntheticDrafter(false, 32, 0), error);
  Expect(plain.has_value(), "plain drafter must load: " + error);
  Expect(plain->embedding_norm.empty(), "no norm without the tensor");
  Expect(plain->dflash_config.selector_softcap == 0.0F,
         "no cap without the keys");
  Expect(plain->dflash_config.every_layer_windowed,
         "no pattern key windows every layer");
  std::cout << "PASS plain drafter keeps no norm and no cap\n";

  error.clear();
  DrafterExtras capture_ids;
  capture_ids.target_layers = {0, 2};
  auto capture =
      LoadSynth(SyntheticDrafter(false, 2 * 32, 0, capture_ids), error);
  Expect(capture.has_value(), "a tap list containing 0 must load: " + error);
  Expect(capture->dflash_config.stored_target_layer_ids ==
             std::vector<std::uint32_t>({0, 2}),
         "stored ids keep the embedding-row tap");
  Expect(capture->dflash_config.target_layer_ids ==
             std::vector<std::uint32_t>({0, 2}),
         "a tap list containing 0 is kept as stored");
  std::cout << "PASS tap list 0,2 stays 0,2\n";
}

superroc::core::ModelConfig InklingTarget() {
  superroc::core::ModelConfig target;
  target.inkling2 = true;
  target.hidden_size = 32;
  target.vocab_size = 24;
  target.vocab_size_unpadded = 16;
  target.num_layers = 24;
  target.loop_start = 6;
  target.loop_end = 18;
  target.loop_count = 3;
  return target;
}

// BindInklingTarget: the stored ids become the capture ids (Inkling's 48 loop
// slots plus the final-norm row 48), and every mismatch is a load error.
void TestBindInklingTarget() {
  DrafterExtras ink;
  ink.embedding_norm = true;
  ink.softcap_mode = 1;
  ink.window_pattern = {true};
  ink.target_layers = {5, 23, 41, 48};
  const auto load = [&](const DrafterExtras& extras) {
    std::string error;
    auto weights = LoadSynth(SyntheticDrafter(false, 4 * 32, 0, extras), error);
    Expect(weights.has_value(), "synthetic drafter loads: " + error);
    return *weights;
  };
  const auto target = InklingTarget();
  Expect(target.LoopSlotCount() == 48, "the test target has 48 loop slots");
  std::string error;
  auto good = load(ink);
  Expect(good.BindInklingTarget(target, &error), "bind: " + error);
  Expect(good.dflash_config.target_layer_ids ==
             std::vector<std::uint32_t>({5, 23, 41, 48}),
         "an Inkling target captures the stored ids");
  std::cout << "PASS Inkling bind keeps taps 5,23,41,48\n";

  const auto refused = [&](const char* what, auto weights,
                           superroc::core::ModelConfig config) {
    std::string message;
    Expect(!weights.BindInklingTarget(config, &message),
           std::string(what) + " must be refused");
    std::cout << "PASS " << what << " refused: " << message << "\n";
  };
  auto wide_vocab = target;
  wide_vocab.vocab_size_unpadded = 20;
  refused("an unpadded vocabulary mismatch", load(ink), wide_vocab);
  DrafterExtras padded = ink;
  padded.vocab = target.vocab_size;
  error.clear();
  auto padded_weights = load(padded);
  Expect(padded_weights.BindInklingTarget(target, &error),
         "a draft vocabulary equal to the padded target vocabulary binds: " +
             error);
  std::cout << "PASS padded draft vocabulary binds\n";
  DrafterExtras neither = ink;
  neither.vocab = 18;
  refused("a draft vocabulary matching neither width", load(neither), target);
  auto plain_target = target;
  plain_target.inkling2 = false;
  refused("a non-Inkling target", load(ink), plain_target);
  auto wide_hidden = target;
  wide_hidden.hidden_size = 64;
  refused("a hidden size mismatch", load(ink), wide_hidden);
  auto eps = target;
  eps.norm_eps_pre = 1e-5F;
  refused("an epsilon mismatch", load(ink), eps);
  DrafterExtras no_norm = ink;
  no_norm.embedding_norm = false;
  error.clear();
  auto raw_embed = load(no_norm);
  Expect(raw_embed.BindInklingTarget(target, &error),
         "a drafter without token_embd_norm binds: " + error);
  Expect(
      raw_embed.embedding_norm.empty() && raw_embed.embedding_norm_from_target,
      "without a copy in the file the target's norm is asked for");
  Expect(!good.embedding_norm.empty() && !good.embedding_norm_from_target,
         "the file's own copy is kept");
  std::cout << "PASS missing token_embd_norm takes the target's\n";
  DrafterExtras anchor = no_norm;
  anchor.sample_from_anchor = true;
  DrafterExtras embedding_tap = no_norm;
  embedding_tap.target_layers = {0, 23, 41, 48};
  for (const auto& extras : {anchor, embedding_tap}) {
    error.clear();
    auto raw_rows = load(extras);
    Expect(raw_rows.BindInklingTarget(target, &error),
           "a drafter of the raw token table binds: " + error);
    Expect(
        raw_rows.embedding_norm.empty() && !raw_rows.embedding_norm_from_target,
        "a drafter of the raw token table keeps raw rows");
  }
  std::cout << "PASS a drafter of the raw token table stays raw\n";
  // The switch overrules the file in both directions; a word it does not know
  // is refused.
  for (const auto& extras : {ink, no_norm, anchor}) {
    for (const bool from_target : {true, false}) {
      (void)::setenv("SUPERROC_DFLASH_TOKEN_ROWS",
                     from_target ? "target" : "raw", 1);
      error.clear();
      auto chosen = load(extras);
      Expect(chosen.BindInklingTarget(target, &error),
             "switch binds: " + error);
      Expect(chosen.embedding_norm.empty() && chosen.token_rows_by_switch &&
                 chosen.embedding_norm_from_target == from_target,
             "SUPERROC_DFLASH_TOKEN_ROWS chooses the rows");
    }
  }
  (void)::setenv("SUPERROC_DFLASH_TOKEN_ROWS", "normalised", 1);
  refused("an unknown SUPERROC_DFLASH_TOKEN_ROWS", load(ink), target);
  (void)::unsetenv("SUPERROC_DFLASH_TOKEN_ROWS");
  std::cout << "PASS SUPERROC_DFLASH_TOKEN_ROWS overrules the file\n";
  DrafterExtras before = ink;
  before.softcap_mode = 2;
  refused("a before-correction cap", load(before), target);
  DrafterExtras mixed = ink;
  mixed.window_pattern = {false};
  refused("a layer without the window", load(mixed), target);
  DrafterExtras short_pattern = ink;
  short_pattern.window_pattern = {true, true};
  refused("a pattern of the wrong length", load(short_pattern), target);
  DrafterExtras past = ink;
  past.target_layers = {5, 23, 41, 49};
  refused("a tap past the final-norm row", load(past), target);
}

// GGUF header walk (the reader has no key enumeration): prints every
// dflash.* key and the mask token straight from the file.
std::uint8_t ReadU8(std::istream& in) {
  char c = 0;
  in.read(&c, 1);
  return static_cast<std::uint8_t>(c);
}

std::uint32_t ReadU32(std::istream& in) {
  std::uint8_t b[4] = {};
  in.read(reinterpret_cast<char*>(b), 4);
  return static_cast<std::uint32_t>(b[0]) |
         (static_cast<std::uint32_t>(b[1]) << 8) |
         (static_cast<std::uint32_t>(b[2]) << 16) |
         (static_cast<std::uint32_t>(b[3]) << 24);
}

std::uint64_t ReadU64(std::istream& in) {
  const auto lo = static_cast<std::uint64_t>(ReadU32(in));
  const auto hi = static_cast<std::uint64_t>(ReadU32(in));
  return lo | (hi << 32);
}

std::string ReadGgufString(std::istream& in) {
  const auto n = ReadU64(in);
  Expect(n < (std::uint64_t{1} << 26), "GGUF string length is sane");
  std::string s(static_cast<std::size_t>(n), '\0');
  in.read(s.data(), static_cast<std::streamsize>(n));
  return s;
}

std::streamsize FixedMetaSize(std::uint32_t type) {
  switch (type) {
    case 0:
    case 1:
    case 7:
      return 1;
    case 2:
    case 3:
      return 2;
    case 4:
    case 5:
    case 6:
      return 4;
    case 10:
    case 11:
    case 12:
      return 8;
    default:
      return -1;
  }
}

void SkipMetaValue(std::istream& in, std::uint32_t type);

std::string ReadMetaValue(std::istream& in, std::uint32_t type) {
  char buf[64];
  switch (type) {
    case 0:
      return std::to_string(ReadU8(in));
    case 1:
      return std::to_string(static_cast<std::int8_t>(ReadU8(in)));
    case 2: {
      const auto b = static_cast<std::uint16_t>(ReadU8(in));
      return std::to_string(b | (static_cast<std::uint16_t>(ReadU8(in)) << 8));
    }
    case 3: {
      const auto b = static_cast<std::uint16_t>(ReadU8(in));
      const auto v = static_cast<std::uint16_t>(
          b | (static_cast<std::uint16_t>(ReadU8(in)) << 8));
      return std::to_string(static_cast<std::int16_t>(v));
    }
    case 4:
      return std::to_string(ReadU32(in));
    case 5: {
      const auto v = ReadU32(in);
      return std::to_string(static_cast<std::int32_t>(v));
    }
    case 6: {
      const auto bits = ReadU32(in);
      float value = 0.0F;
      std::memcpy(&value, &bits, 4);
      std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(value));
      return buf;
    }
    case 7:
      return ReadU8(in) != 0 ? "true" : "false";
    case 8:
      return ReadGgufString(in);
    case 10:
      return std::to_string(ReadU64(in));
    case 11:
      return std::to_string(static_cast<std::int64_t>(ReadU64(in)));
    case 12: {
      const auto bits = ReadU64(in);
      double value = 0.0;
      std::memcpy(&value, &bits, 8);
      std::snprintf(buf, sizeof(buf), "%g", value);
      return buf;
    }
    case 9: {
      const auto elem_type = ReadU32(in);
      const auto count = ReadU64(in);
      std::string out = "[";
      for (std::uint64_t i = 0; i < count; ++i) {
        if (i < 16) {
          if (i != 0) {
            out += ", ";
          }
          out += ReadMetaValue(in, elem_type);
        } else {
          SkipMetaValue(in, elem_type);
        }
      }
      if (count > 16) {
        out += ", ...";
      }
      return out + "]";
    }
    default:
      throw std::runtime_error("GGUF metadata type " + std::to_string(type));
  }
}

void SkipMetaValue(std::istream& in, std::uint32_t type) {
  const auto fixed = FixedMetaSize(type);
  if (fixed > 0) {
    in.ignore(fixed);
    return;
  }
  if (type == 8) {
    const auto n = ReadU64(in);
    in.ignore(static_cast<std::streamsize>(n));
    return;
  }
  if (type == 9) {
    const auto elem_type = ReadU32(in);
    const auto count = ReadU64(in);
    const auto elem_size = FixedMetaSize(elem_type);
    if (elem_size > 0) {
      in.ignore(elem_size * static_cast<std::streamsize>(count));
      return;
    }
    for (std::uint64_t i = 0; i < count; ++i) {
      SkipMetaValue(in, elem_type);
    }
    return;
  }
  throw std::runtime_error("GGUF metadata type " + std::to_string(type));
}

// Prints every dflash.* key in file order and returns how many there are.
std::size_t PrintDflashKeys(const char* path) {
  std::ifstream in(path, std::ios::binary);
  Expect(in.good(), std::string("open ") + path);
  char magic[4] = {};
  in.read(magic, 4);
  Expect(std::memcmp(magic, "GGUF", 4) == 0, "GGUF magic");
  const auto version = ReadU32(in);
  Expect(version == 3, "GGUF version 3");
  (void)ReadU64(in);  // tensor count
  const auto kv_count = ReadU64(in);
  std::size_t dflash_keys = 0;
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    const auto key = ReadGgufString(in);
    const auto type = ReadU32(in);
    const bool wanted =
        key.rfind("dflash.", 0) == 0 || key == "tokenizer.ggml.mask_token_id";
    if (wanted) {
      std::cout << "KEY " << key << " = " << ReadMetaValue(in, type) << "\n";
    } else {
      SkipMetaValue(in, type);
    }
    if (key.rfind("dflash.", 0) == 0) {
      ++dflash_keys;
    }
  }
  return dflash_keys;
}

void TestRealRaonDrafter(const char* path) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  Expect(reader != nullptr, "open Raon drafter: " + error);

  // Every tensor: name, type, shape.
  const auto tensors = reader->GetTensors();
  std::cout << "TENSORS " << tensors.size() << " in " << path << "\n";
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    std::cout << "  " << std::setw(2) << i << ' ' << tensors[i].name << ' '
              << superroc::core::ToString(tensors[i].type) << " [";
    for (std::size_t d = 0; d < tensors[i].dimensions.size(); ++d) {
      if (d != 0) {
        std::cout << ", ";
      }
      std::cout << tensors[i].dimensions[d];
    }
    std::cout << "]\n";
  }

  // The drafter's own metadata keys, straight from the file header.
  const auto dflash_keys = PrintDflashKeys(path);
  Expect(dflash_keys == 20, "the Raon drafter carries 20 dflash.* keys");
  Expect(reader->GetMetadataUint32("tokenizer.ggml.mask_token_id") == 259839,
         "tokenizer.ggml.mask_token_id 259839 is in the metadata");
  Expect(reader->FindMetadata("dflash.target_hidden_size") != nullptr,
         "dflash.target_hidden_size is in the metadata");

  auto weights =
      superroc::speculative::QwenDFlashWeights::LoadFromGguf(*reader, &error);
  Expect(weights.has_value(), "Raon drafter LoadFromGguf: " + error);
  const auto& cfg = weights->config;
  const auto& df = weights->dflash_config;

  Expect(cfg.hidden_size == 2560, "hidden 2560");
  Expect(cfg.intermediate_size == 8192, "ffn 8192");
  Expect(cfg.num_attention_heads == 20, "20 heads");
  Expect(cfg.num_key_value_heads == 5, "5 kv heads");
  Expect(cfg.head_dim == 128, "head_dim 128");
  Expect(cfg.num_layers == 5, "5 draft blocks");
  Expect(cfg.vocab_size == 259840, "vocab from selector_predecessor");
  Expect(cfg.norm_eps_pre > 9.9e-6F && cfg.norm_eps_pre < 1.01e-5F,
         "rms epsilon 1e-5");

  Expect(df.block_size == 8, "block_size 8");
  Expect(df.mask_token_id == 259839, "mask token 259839");
  Expect(df.conv_kernel_size == 2 && df.conv_group_size == 16,
         "conv 2 taps / group 16");
  Expect(df.selector_rank == 256 && df.selector_top_k == 16,
         "selector 256 / top-16");
  Expect(df.sliding_window == 2048, "sliding window 2048");
  Expect(df.has_selector, "has_selector");
  Expect(df.has_dynamic_conv, "has_dynamic_conv");
  Expect(!df.has_confidence_head, "no confidence head");

  Expect(df.target_hidden_size == 10240,
         "target_hidden_size 10240 (4 streams x 2560)");
  const std::vector<std::uint32_t> expected_taps = {1, 6, 11, 16, 21};
  Expect(df.target_layer_ids == expected_taps,
         "GGUF taps 2,7,12,17,22 normalize to layer-output ids 1,6,11,16,21");

  const std::size_t taps = df.target_layer_ids.size();
  Expect(weights->fc_projection.num_elements ==
             taps * static_cast<std::size_t>(df.target_hidden_size) *
                 cfg.hidden_size,
         "fc.weight = 5 x 10240 x 2560 elements");
  Expect(weights->fc_projection.num_elements == 131072000,
         "fc.weight has 131,072,000 elements");
  Expect(weights->fc_norm.num_elements == 2560, "enc.output_norm 2560");
  Expect(weights->output_norm.num_elements == 2560, "output_norm 2560");
  Expect(weights->selector_hidden.num_elements == 2560 * 256,
         "selector_hidden [2560, 256]");
  Expect(weights->selector_predecessor.num_elements == 256 * 259840,
         "selector_predecessor [256, 259840]");
  Expect(weights->layers.size() == 5, "5 layer weight sets");
  for (const auto& layer : weights->layers) {
    Expect(layer.attention_conv_projection.num_elements == 640 * 2560,
           "attn_conv_proj [2560, 640]");
    Expect(layer.ffn_conv_projection.num_elements == 640 * 2560,
           "ffn_conv_proj [2560, 640]");
    Expect(layer.attention_conv_base.num_elements == 2560 * 2 * 2,
           "attn_conv_base [2560, 2, 2]");
  }

  std::cout << "PASS Raon drafter loaded: hidden " << cfg.hidden_size
            << " layers " << df.num_layers << " block " << df.block_size
            << " taps";
  for (const auto tap : df.target_layer_ids) {
    std::cout << ' ' << tap;
  }
  std::cout << " target_hidden " << df.target_hidden_size << " fc ["
            << weights->fc_projection.num_elements / cfg.hidden_size << ", "
            << cfg.hidden_size << "] vocab " << cfg.vocab_size << "\n";
}

}  // namespace

int main() {
  try {
    TestTargetHiddenSizing();
    TestEmbeddingNormSoftcapAndTaps();
    TestBindInklingTarget();
    const char* path = superroc::core::GetEnv("SUPERROC_RAON1_DFLASH_MODEL");
    if (path == nullptr || path[0] == '\0') {
      path = "/mnt/models/raon1mini/dflash-raon-1-mini-Q8_0.gguf";
    }
    if (access(path, R_OK) != 0) {
      std::cout << "SKIP real Raon drafter file missing: " << path << "\n";
      return kSkipped;
    }
    TestRealRaonDrafter(path);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}
