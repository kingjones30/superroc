// Draft k = 2..7 tokens at every captured position and score the
// greedy prefix against the target's own sequence. k = 8 is one past the
// block (anchor + 7 masks); the call is attempted once and the refusal is
// recorded. The forward is the host DraftBlock. Exit 77 if a path is missing.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"

namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kGoldMagic = 0x444C4F47U;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_accept_test: " << msg << "\n";
  std::exit(1);
}

std::string ArgOrEnv(int argc, char** argv, int index, const char* env_key) {
  if (argc > index && argv[index] != nullptr && argv[index][0] != '\0') {
    return argv[index];
  }
  if (const char* env = std::getenv(env_key);
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

struct Gold {
  std::string id;
  std::uint32_t prompt_len = 0;
  std::uint32_t gen_len = 0;
  std::vector<std::uint32_t> ids;
};

Gold ReadGold(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail("cannot open " + path.string());
  }
  std::uint32_t magic = 0;
  std::uint32_t prompt_len = 0;
  std::uint32_t gen_len = 0;
  std::uint32_t id_len = 0;
  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&prompt_len), sizeof(prompt_len));
  in.read(reinterpret_cast<char*>(&gen_len), sizeof(gen_len));
  in.read(reinterpret_cast<char*>(&id_len), sizeof(id_len));
  if (!in || magic != kGoldMagic || id_len > 256) {
    Fail("bad gold header " + path.string());
  }
  Gold gold;
  gold.prompt_len = prompt_len;
  gold.gen_len = gen_len;
  gold.id.assign(id_len, '\0');
  in.read(gold.id.data(), static_cast<std::streamsize>(id_len));
  gold.ids.resize(static_cast<std::size_t>(prompt_len) + gen_len);
  in.read(
      reinterpret_cast<char*>(gold.ids.data()),
      static_cast<std::streamsize>(gold.ids.size() * sizeof(std::uint32_t)));
  if (!in) {
    Fail("gold truncated " + path.string());
  }
  return gold;
}

struct Acc {
  std::uint64_t blocks = 0;
  std::uint64_t accepted = 0;
};

std::uint32_t Prefix(const std::uint32_t* proposed, const std::uint32_t* gold,
                     std::uint32_t k) {
  std::uint32_t n = 0;
  for (std::uint32_t i = 0; i < k; ++i) {
    if (proposed[i] != gold[i]) {
      break;
    }
    ++n;
  }
  return n;
}

std::uint32_t EnvU32(const char* key, std::uint32_t fallback) {
  const char* env = std::getenv(key);
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  return static_cast<std::uint32_t>(std::strtoul(env, nullptr, 10));
}

// Llama.cpp taps.bin: last write of int32 pos + float32[4*hidden] wins.
bool LoadLlamaTapsBin(const fs::path& path, std::uint32_t hidden,
                      std::uint32_t n_taps,
                      std::unordered_map<std::int32_t, std::vector<float>>* out,
                      std::uint32_t* n_rec, std::string* error_msg) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open taps override " + path.string();
    }
    return false;
  }
  const std::uint32_t nfloat = hidden * n_taps;
  std::uint32_t rec = 0;
  while (true) {
    std::int32_t pos = 0;
    in.read(reinterpret_cast<char*>(&pos), sizeof(pos));
    if (in.eof() && in.gcount() == 0) {
      break;
    }
    std::vector<float> row(nfloat);
    in.read(reinterpret_cast<char*>(row.data()),
            static_cast<std::streamsize>(nfloat * sizeof(float)));
    if (!in) {
      if (error_msg != nullptr) {
        *error_msg = "taps override truncated at record " + std::to_string(rec);
      }
      return false;
    }
    (*out)[pos] = std::move(row);
    ++rec;
  }
  if (n_rec != nullptr) {
    *n_rec = rec;
  }
  return true;
}

bool LoadIdsText(const fs::path& path, std::vector<std::uint32_t>* out,
                 std::string* error_msg) {
  std::ifstream in(path);
  if (!in) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open gold ids " + path.string();
    }
    return false;
  }
  out->clear();
  std::uint32_t id = 0;
  while (in >> id) {
    out->push_back(id);
  }
  if (out->empty()) {
    if (error_msg != nullptr) {
      *error_msg = "gold ids file is empty " + path.string();
    }
    return false;
  }
  return true;
}

void PrintRow(std::ostream& out, const char* slice, std::uint32_t k,
              const Acc& acc) {
  out << "INKDSP row slice=" << slice << " k=" << k;
  if (acc.blocks == 0) {
    out << " blocks=0 mean_accepted=na acceptance_rate=na"
        << " tokens_per_target_pass=na\n";
    return;
  }
  const double blocks = static_cast<double>(acc.blocks);
  const double accepted = static_cast<double>(acc.accepted);
  out << " blocks=" << acc.blocks << " accepted_sum=" << acc.accepted
      << " mean_accepted=" << (accepted / blocks)
      << " acceptance_rate=" << (accepted / (blocks * static_cast<double>(k)))
      << " tokens_per_target_pass=" << ((accepted + blocks) / blocks) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  const std::string tap_dir = ArgOrEnv(argc, argv, 3, "SUPERROC_INK_TAP_DUMP");
  const std::string out_path =
      ArgOrEnv(argc, argv, 4, "SUPERROC_INK_ACCEPT_OUT");
  if (draft_path.empty() || target_path.empty() || tap_dir.empty() ||
      out_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_accept_test: need drafter, target, "
                 "taps, out\n";
    return 77;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path) ||
      !fs::is_directory(tap_dir)) {
    std::cerr << "SKIP inkling2_dspark_accept_test: a path is missing\n";
    return 77;
  }

  std::string error;
  const auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_reader == nullptr) {
    Fail("open drafter: " + error);
  }
  error.clear();
  const auto target_reader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (target_reader == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft =
      superroc::models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!draft.has_value()) {
    Fail("load drafter: " + error);
  }
  error.clear();
  auto head = superroc::models::InkDsparkTargetHead::Bind(
      *target_reader, draft->config, &error);
  if (!head.has_value()) {
    Fail("bind target head: " + error);
  }

  fs::path pos_path(out_path);
  pos_path.replace_extension();
  pos_path += "-pos.txt";
  std::ofstream pos_out(pos_path);
  std::ofstream summary(out_path);
  if (!pos_out || !summary) {
    Fail("cannot write acceptance output");
  }
  pos_out << "seq pos0 prompt_len future";
  for (int j = 0; j < 7; ++j) {
    pos_out << " prop" << j;
  }
  for (int j = 0; j < 7; ++j) {
    pos_out << " gold" << j;
  }
  pos_out << "\n";

  Acc all[9];
  Acc greedy[9];
  Acc window[9];
  Acc per_prompt[3][9];
  std::uint64_t n_override_inject = 0;
  std::uint64_t n_ours_inject = 0;
  std::uint32_t override_nrec = 0;
  std::unordered_map<std::int32_t, std::vector<float>> override_rows;
  double block_seconds = 0;
  std::uint64_t block_count = 0;
  double first_seconds = -1;
  double warm_seconds = -1;
  double inject_seconds = 0;
  std::string k8_error;
  bool tried_k8 = false;

  summary << "forward=CPU\n";
  summary << "k8_note=block_size 8 is the anchor plus 7 mask rows; DraftBlock"
             " refuses n_new >= 8\n";
  summary << "mean_accepted=accepted_sum/blocks\n";
  summary << "acceptance_rate=accepted_sum/(blocks*k)\n";
  summary << "tokens_per_target_pass=(accepted_sum+blocks)/blocks\n";
  summary << "d10_harness=id_last=gold.ids[pos0]; proposal j vs "
             "gold.ids[pos0+1+j]\n";
  summary << "greedy_slice=pos0 >= prompt_len (the window is the target's"
             " own generated tokens)\n";
  summary << "all_slice=every position with k following tokens in"
             " prompt+generated\n";

  const std::string taps_override =
      ArgOrEnv(argc, argv, 5, "SUPERROC_INK_TAPS_OVERRIDE");
  const std::string gold_ids_path =
      ArgOrEnv(argc, argv, 6, "SUPERROC_INK_GOLD_IDS");
  const std::uint32_t pos0_lo = EnvU32("SUPERROC_INK_POS0_LO", 0);
  const std::uint32_t pos0_hi =
      EnvU32("SUPERROC_INK_POS0_HI", std::numeric_limits<std::uint32_t>::max());

  std::uint32_t seq_begin = 0;
  std::uint32_t seq_end = 3;
  if (const char* seq_env = std::getenv("SUPERROC_INK_SEQ");
      seq_env != nullptr && seq_env[0] != '\0') {
    seq_begin = static_cast<std::uint32_t>(std::atoi(seq_env));
    seq_end = seq_begin + 1U;
  }
  if (!taps_override.empty() || !gold_ids_path.empty()) {
    seq_begin = 0;
    seq_end = 1;
  }
  summary << "seq_begin=" << seq_begin << " seq_end=" << seq_end << "\n";
  summary << "taps_override="
          << (taps_override.empty() ? std::string("none") : taps_override)
          << "\n";
  summary << "gold_ids="
          << (gold_ids_path.empty() ? std::string("ours") : gold_ids_path)
          << "\n";
  summary << "pos0_lo=" << pos0_lo << " pos0_hi=" << pos0_hi << "\n";
  if (!taps_override.empty()) {
    if (!fs::is_regular_file(taps_override)) {
      Fail("taps override is not a file " + taps_override);
    }
    error.clear();
    if (!LoadLlamaTapsBin(taps_override, draft->config.hidden, 4,
                          &override_rows, &override_nrec, &error)) {
      Fail(error);
    }
    summary << "taps_override_nrec=" << override_nrec
            << " unique=" << override_rows.size() << "\n";
  }
  if (!gold_ids_path.empty() && !fs::is_regular_file(gold_ids_path)) {
    Fail("gold ids is not a file " + gold_ids_path);
  }

  FILE* blocks_dump = nullptr;
  if (const char* dump_dir = std::getenv("SUPERROC_INK_DSP_DUMP");
      dump_dir != nullptr && dump_dir[0] != '\0') {
    fs::create_directories(dump_dir);
    const fs::path blocks_path = fs::path(dump_dir) / "blocks.txt";
    blocks_dump = std::fopen(blocks_path.c_str(), "w");
    if (blocks_dump == nullptr) {
      Fail("cannot open " + blocks_path.string());
    }
    std::fprintf(blocks_dump, "# pos0 id_last drafting n ids...\n");
  }

  for (std::uint32_t s = seq_begin; s < seq_end && s < 3U; ++s) {
    char name[32];
    std::snprintf(name, sizeof(name), "seq%03u.inkt", s);
    const fs::path tap_path = fs::path(tap_dir) / name;
    std::snprintf(name, sizeof(name), "seq%03u.gold", s);
    Gold gold = ReadGold(fs::path(tap_dir) / name);
    if (!gold_ids_path.empty()) {
      if (!LoadIdsText(gold_ids_path, &gold.ids, &error)) {
        Fail(error);
      }
      if (gold.ids.size() < gold.prompt_len) {
        Fail("gold ids shorter than prompt_len");
      }
      gold.gen_len =
          static_cast<std::uint32_t>(gold.ids.size()) - gold.prompt_len;
    }
    std::vector<superroc::models::InkDsparkTapRecord> records;
    if (!superroc::models::LoadInkDsparkTapFile(tap_path, draft->config.hidden,
                                                4, &records, &error)) {
      Fail(error);
    }
    if (records.size() + 1 != gold.ids.size()) {
      Fail("tap length " + std::to_string(records.size()) + " gold " +
           std::to_string(gold.ids.size()));
    }
    if (gold_ids_path.empty()) {
      for (std::size_t i = 0; i < records.size(); ++i) {
        if (records[i].token_id != gold.ids[i]) {
          Fail("tap token disagrees with gold at " + std::to_string(i));
        }
      }
    }
    superroc::models::InkDsparkSession session(*draft, *head);
    std::cout << "INKDSP accept seq=" << s << " id=" << gold.id
              << " prompt=" << gold.prompt_len << " gen=" << gold.gen_len
              << " taps=" << records.size() << "\n";
    std::cout.flush();

    for (std::uint32_t i = 0; i < records.size(); ++i) {
      float anchor_sum = 0;
      const float* tap_ptr = records[i].taps.data();
      if (!override_rows.empty()) {
        const auto it = override_rows.find(static_cast<std::int32_t>(i));
        if (it == override_rows.end()) {
          Fail("taps override missing position " + std::to_string(i));
        }
        tap_ptr = it->second.data();
        ++n_override_inject;
      } else {
        ++n_ours_inject;
      }
      const auto ti = std::chrono::steady_clock::now();
      if (!session.Inject(i, tap_ptr, &anchor_sum, &error)) {
        Fail(error);
      }
      inject_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ti)
              .count();
      const std::uint32_t pos0 = i + 1U;
      // llama.cpp: id_last is the token at pos0; proposal j is the token at
      // pos0+1+j. Skip the block when pos0+1+j for k=2 runs past the gold.
      if (pos0 + 3U > gold.ids.size()) {
        continue;
      }
      if (pos0 < pos0_lo || pos0 > pos0_hi) {
        continue;
      }
      std::uint32_t ids[8] = {};
      superroc::models::InkDsparkBlockStats stats;
      if (!tried_k8) {
        tried_k8 = true;
        std::string err8;
        const bool ok8 =
            session.DraftBlock(pos0, gold.ids[i + 1U], 8, ids, &stats, &err8);
        if (ok8) {
          Fail("n_new=8 was accepted");
        }
        k8_error = err8;
      }
      const auto tb = std::chrono::steady_clock::now();
      if (!session.DraftBlock(pos0, gold.ids[i + 1U], 7, ids, &stats, &error)) {
        Fail(error);
      }
      if (blocks_dump != nullptr) {
        std::fprintf(blocks_dump,
                     "pos0=%u id_last=%u drafting=1 n=7 ids=", pos0,
                     gold.ids[i + 1U]);
        for (std::uint32_t j = 0; j < 7; ++j) {
          if (j != 0U) {
            std::fputc(',', blocks_dump);
          }
          std::fprintf(blocks_dump, "%u", ids[j]);
        }
        std::fputc('\n', blocks_dump);
        std::fflush(blocks_dump);
      }
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tb)
              .count();
      block_seconds += sec;
      if (first_seconds < 0) {
        first_seconds = sec;
      }
      if (block_count == 8) {
        warm_seconds = sec;
      }
      ++block_count;
      const std::uint32_t future =
          static_cast<std::uint32_t>(gold.ids.size()) - (pos0 + 1U);
      pos_out << s << " " << pos0 << " " << gold.prompt_len << " " << future;
      for (std::uint32_t j = 0; j < 7; ++j) {
        pos_out << " " << ids[j];
      }
      for (std::uint32_t j = 0; j < 7; ++j) {
        if (j < future) {
          pos_out << " " << gold.ids[pos0 + 1U + j];
        } else {
          pos_out << " -1";
        }
      }
      pos_out << "\n";
      for (std::uint32_t k = 2; k <= 7; ++k) {
        if (future < k) {
          continue;
        }
        const std::uint32_t got = Prefix(ids, gold.ids.data() + pos0 + 1U, k);
        all[k].blocks += 1;
        all[k].accepted += got;
        window[k].blocks += 1;
        window[k].accepted += got;
        if (pos0 >= gold.prompt_len) {
          greedy[k].blocks += 1;
          greedy[k].accepted += got;
          per_prompt[s][k].blocks += 1;
          per_prompt[s][k].accepted += got;
        }
      }
      if (block_count % 32U == 0U) {
        std::cout << "INKDSP progress seq=" << s << " pos0=" << pos0
                  << " blocks=" << block_count << " last_seconds=" << sec
                  << "\n";
        std::cout.flush();
      }
    }
  }

  summary << "k8_error=" << k8_error << "\n";
  summary << "n_override_inject=" << n_override_inject << "\n";
  summary << "n_ours_inject=" << n_ours_inject << "\n";
  summary << "block_count=" << block_count << "\n";
  summary << "first_block_seconds=" << first_seconds << "\n";
  summary << "warm_block_seconds=" << warm_seconds << " warm_index=8\n";
  summary << "mean_block_seconds="
          << (block_count == 0
                  ? 0
                  : block_seconds / static_cast<double>(block_count))
          << "\n";
  summary << "inject_seconds=" << inject_seconds << "\n";
  summary << "block_seconds=" << block_seconds << "\n";
  for (std::uint32_t k = 2; k <= 8; ++k) {
    PrintRow(summary, "window", k, window[k]);
    PrintRow(summary, "greedy", k, greedy[k]);
    PrintRow(summary, "all", k, all[k]);
    PrintRow(std::cout, "window", k, window[k]);
    PrintRow(std::cout, "greedy", k, greedy[k]);
    PrintRow(std::cout, "all", k, all[k]);
  }
  for (std::uint32_t s = 0; s < 3; ++s) {
    for (std::uint32_t k = 2; k <= 7; ++k) {
      PrintRow(summary, (std::string("seq") + std::to_string(s)).c_str(), k,
               per_prompt[s][k]);
    }
  }
  if (blocks_dump != nullptr) {
    std::fclose(blocks_dump);
  }
  summary << "INKDSP-ACCEPT-OK\n";
  std::cout << "INKDSP timing forward=CPU first_block_seconds=" << first_seconds
            << " warm_block_seconds=" << warm_seconds << " mean_block_seconds="
            << (block_count == 0
                    ? 0
                    : block_seconds / static_cast<double>(block_count))
            << " blocks=" << block_count << " k8_error=" << k8_error << "\n";
  std::cout << "INKDSP-ACCEPT-OK\n";
  return 0;
}
