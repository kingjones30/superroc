#include "src/cli/serve/bundle.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <regex>
#include <set>

#include "src/core/gguf_reader.hpp"
#include "src/core/loom_gguf.hpp"
#include "src/core/speculative/draft_capabilities.hpp"

namespace superroc::cli {
namespace {

namespace fs = std::filesystem;
using core::GgufReader;

bool IsLoomSpec(const std::string& s) {
  return s.size() >= core::loom_gguf::kPrefix.size() &&
         s.compare(0, core::loom_gguf::kPrefix.size(),
                   core::loom_gguf::kPrefix) == 0;
}

std::optional<std::uint64_t> MetaU64(const GgufReader& reader,
                                     const std::string& key) {
  if (const auto v32 = reader.GetMetadataUint32(key))
    return static_cast<std::uint64_t>(*v32);
  return reader.GetMetadataUint64(key);
}

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string StripDflashSuffix(const std::string& arch) {
  if (EndsWith(arch, "_dflash2"))
    return arch.substr(0, arch.size() - 8);
  if (EndsWith(arch, "dflash2"))
    return arch.substr(0, arch.size() - 7);
  return {};
}

int FileTypeRank(const std::optional<std::uint32_t>& ft) {
  if (!ft.has_value())
    return 3;
  if (*ft == 7)
    return 0;
  if (*ft == 32)
    return 1;
  if (*ft == 1)
    return 2;
  return 3;
}

std::string Lower(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

struct Pick {
  std::string path;
  std::optional<std::uint32_t> file_type;
  std::string file;
};

bool PickLess(const Pick& a, const Pick& b) {
  const int ra = FileTypeRank(a.file_type);
  const int rb = FileTypeRank(b.file_type);
  if (ra != rb)
    return ra < rb;
  return a.file < b.file;
}

/// NemoChonk's image encoder reads its weight matrices in these types only.
bool HasFloatWeights(const GgufReader& tower) {
  return std::ranges::all_of(tower.GetTensors(), [](const auto& tensor) {
    return tensor.type == core::GgmlType::kF32 ||
           tensor.type == core::GgmlType::kF16 ||
           tensor.type == core::GgmlType::kBF16;
  });
}

}  // namespace

bool BundleCompanionsAuto(const std::string& model_spec,
                          const std::optional<std::string>& flag,
                          std::string* error) {
  if (flag.has_value()) {
    if (*flag == "auto")
      return true;
    if (*flag == "off")
      return false;
    if (error != nullptr)
      *error = "--companions must be auto or off";
    return false;
  }
  return IsLoomSpec(model_spec);
}

void FilterBundleForUserFlags(Bundle* bundle, bool has_drafter_flag,
                              bool has_tower_flag) {
  if (bundle == nullptr)
    return;
  if (has_drafter_flag &&
      (!bundle->mtp_model.empty() || !bundle->dflash_model.empty() ||
       !bundle->dspark_model.empty())) {
    bundle->notes.push_back(
        "drafter not added: --speculative/--dflash-model/--dspark-model/"
        "--mtp-model/--draft-tokens present");
    bundle->mtp_model.clear();
    bundle->dflash_model.clear();
    bundle->dspark_model.clear();
  }
  if (has_tower_flag && !bundle->mmproj.empty()) {
    bundle->notes.push_back("tower not added: --mmproj present");
    bundle->mmproj.clear();
  }
}

std::string BundleHint(const Bundle& bundle) {
  std::string path;
  if (!bundle.mtp_model.empty())
    path = bundle.mtp_model;
  else if (!bundle.dflash_model.empty())
    path = bundle.dflash_model;
  else if (!bundle.dspark_model.empty())
    path = bundle.dspark_model;
  else
    return {};
  const std::string name = fs::path(path).filename().string();
  return "found drafter " + name +
         " next to the model. Add --companions auto to use it.";
}

std::string BundleTargetPath(const std::string& model_spec) {
  if (IsLoomSpec(model_spec)) {
    try {
      const auto package = core::loom_gguf::ResolvePackage(model_spec);
      if (!package.target.empty())
        return package.target.front().string();
    } catch (const std::exception&) {
      return {};
    }
    return {};
  }
  return model_spec;
}

Bundle FindBundle(const std::string& model_spec, std::string* error) {
  Bundle out;
  if (model_spec.empty()) {
    if (error != nullptr)
      *error = "missing --model";
    return out;
  }
  std::vector<fs::path> candidates;
  std::string declared_mtp;
  if (IsLoomSpec(model_spec)) {
    core::loom_gguf::Package package;
    try {
      package = core::loom_gguf::ResolvePackage(model_spec);
    } catch (const std::exception& e) {
      if (error != nullptr)
        *error = std::string("loom-gguf: ") + e.what();
      return out;
    }
    candidates = package.companions;
    if (!package.mtp.empty())
      declared_mtp = package.mtp.front().string();
  } else {
    const fs::path model_path(model_spec);
    fs::path dir;
    std::error_code ec;
    if (fs::is_directory(model_path, ec)) {
      dir = model_path;
    } else {
      dir = model_path.parent_path();
      if (dir.empty())
        dir = fs::current_path(ec);
    }
    std::vector<fs::path> scan_dirs;
    scan_dirs.push_back(dir);
    scan_dirs.push_back(dir / "MTP");
    const std::string dirname = dir.filename().string();
    static const std::regex quant_re(
        "(^|[-_])(UD-)?(I?Q[0-9]|BF16|F16|MXFP4|NVFP4)", std::regex::icase);
    if (std::regex_search(dirname, quant_re)) {
      const fs::path parent = dir.parent_path();
      if (!parent.empty()) {
        scan_dirs.push_back(parent);
        scan_dirs.push_back(parent / "MTP");
      }
    }
    // Target shards to skip: the target itself plus its split siblings.
    std::string split_prefix;
    std::string split_total;
    bool have_split = false;
    {
      static const std::regex split_re("^(.*)-([0-9]+)-of-([0-9]+)\\.gguf$",
                                       std::regex::icase);
      std::smatch m;
      const std::string base = model_path.filename().string();
      if (std::regex_match(base, m, split_re) && m.size() == 4) {
        split_prefix = m[1].str();
        split_total = m[3].str();
        have_split = true;
      }
    }
    std::set<fs::path> visited;
    for (const fs::path& raw : scan_dirs) {
      if (candidates.size() >= 256)
        break;
      std::error_code dec;
      if (!fs::is_directory(raw, dec))
        continue;
      const fs::path canon = fs::weakly_canonical(raw, dec);
      if (dec)
        continue;
      if (!visited.insert(canon).second)
        continue;
      fs::directory_iterator it(raw, dec);
      if (dec)
        continue;
      const fs::directory_iterator end;
      for (; it != end; ++it) {
        if (candidates.size() >= 256)
          break;
        std::error_code fec;
        const fs::path p = it->path();
        if (!fs::is_regular_file(p, fec))
          continue;
        if (Lower(p.extension().string()) != ".gguf")
          continue;
        bool same = false;
        {
          std::error_code eec;
          same = fs::equivalent(p, model_path, eec) && !eec;
        }
        if (same)
          continue;
        if (have_split) {
          static const std::regex split_re("^(.*)-([0-9]+)-of-([0-9]+)\\.gguf$",
                                           std::regex::icase);
          std::smatch m;
          const std::string base = p.filename().string();
          if (std::regex_match(base, m, split_re) && m.size() == 4 &&
              m[1].str() == split_prefix && m[3].str() == split_total)
            continue;
        }
        std::error_code aec;
        candidates.push_back(fs::absolute(p, aec));
        if (aec)
          candidates.back() = p;
      }
    }
  }
  std::string target_err;
  auto target = GgufReader::OpenFile(fs::path(model_spec), &target_err,
                                     GgufReader::FileRole::kMetadata);
  if (target == nullptr) {
    if (error != nullptr)
      *error = target_err.empty() ? "cannot read the model" : target_err;
    return out;
  }
  const std::string target_arch(
      target->GetMetadataString("general.architecture").value_or(""));
  if (target_arch.empty()) {
    if (error != nullptr)
      *error = "target has no general.architecture";
    return out;
  }
  const auto target_embed = MetaU64(*target, target_arch + ".embedding_length");
  const auto target_block = MetaU64(*target, target_arch + ".block_count");
  const std::size_t target_tensors =
      static_cast<std::size_t>(target->GetTensorCount());
  const std::size_t target_tokens =
      target->GetMetadataStringArray("tokenizer.ggml.tokens").size();

  std::vector<Pick> mtp_cands;
  std::vector<Pick> dflash_cands;
  std::vector<Pick> dspark_cands;
  std::vector<Pick> tower_cands;
  for (const fs::path& cand_path : candidates) {
    const std::string cand_str = cand_path.string();
    const std::string cand_file = cand_path.filename().string();
    std::string open_err;
    auto reader = GgufReader::OpenFile(cand_path, &open_err,
                                       GgufReader::FileRole::kMetadata);
    if (reader == nullptr) {
      out.notes.push_back("skipped " + cand_file + ": unreadable" +
                          (open_err.empty() ? "" : ": " + open_err));
      continue;
    }
    const std::string arch(
        reader->GetMetadataString("general.architecture").value_or(""));
    if (arch.empty()) {
      out.notes.push_back("skipped " + cand_file + ": no general.architecture");
      continue;
    }
    const auto file_type = reader->GetMetadataUint32("general.file_type");
    const Pick pick{cand_str, file_type, cand_file};
    if (arch == "clip") {
      const auto proj = MetaU64(*reader, "clip.vision.projection_dim");
      if (proj.has_value()) {
        if (!target_embed.has_value() || *proj != *target_embed) {
          out.notes.push_back("skipped " + cand_file +
                              ": clip.vision.projection_dim mismatch");
          continue;
        }
      }
      if (target_arch == "nemochonk" && !HasFloatWeights(*reader)) {
        out.notes.push_back("skipped " + cand_file +
                            ": NemoChonk needs a BF16, F16 or F32 projector");
        continue;
      }
      tower_cands.push_back(pick);
      continue;
    }
    // The drafters the DFlash-2 and DSpark loaders read: `qwen3_dflash2`
    // (stock) and `dflash` (the publisher's own DFlash-2, and the Inkling
    // DSpark sidecar). Neither needs new drafter code, only the bundle entry.
    const bool stock_dflash2 = EndsWith(arch, "dflash2");
    if (stock_dflash2 || arch == "dflash") {
      const std::string prefix =
          stock_dflash2 ? StripDflashSuffix(arch) : std::string("dflash");
      if (prefix.empty()) {
        out.notes.push_back("skipped " + cand_file + ": bad dflash2 arch");
        continue;
      }
      const bool is_dspark =
          arch == "dflash" &&
          (reader->GetMetadataBool("dflash.has_markov_context")
               .value_or(false) ||
           reader->HasTensor("dspark_fuse.weight"));
      if (is_dspark) {
        if (!speculative::DraftCapabilitiesFor(target_arch).dspark) {
          out.notes.push_back("skipped " + cand_file +
                              ": target has no DSpark drafting");
          continue;
        }
        dspark_cands.push_back(pick);
        continue;
      }
      const auto cand_embed = MetaU64(*reader, prefix + ".embedding_length");
      if (!cand_embed.has_value() || !target_embed.has_value() ||
          *cand_embed != *target_embed) {
        out.notes.push_back("skipped " + cand_file +
                            ": embedding_length mismatch");
        continue;
      }
      dflash_cands.push_back(pick);
      continue;
    }
    if (arch == target_arch) {
      const auto nextn = MetaU64(*reader, arch + ".nextn_predict_layers");
      if (!nextn.has_value() || *nextn < 1) {
        out.notes.push_back("skipped " + cand_file + ": not a drafter");
        continue;
      }
      const auto cand_block = MetaU64(*reader, arch + ".block_count");
      const std::size_t cand_tensors =
          static_cast<std::size_t>(reader->GetTensorCount());
      const bool deeper = cand_block.has_value() && target_block.has_value() &&
                          *cand_block > *target_block;
      const bool smaller =
          target_tensors > 0 && cand_tensors * 2 < target_tensors;
      if (!deeper && !smaller) {
        out.notes.push_back("skipped " + cand_file + ": not an MTP sidecar");
        continue;
      }
      const auto cand_embed = MetaU64(*reader, arch + ".embedding_length");
      if (!cand_embed.has_value() || !target_embed.has_value() ||
          *cand_embed != *target_embed) {
        out.notes.push_back("skipped " + cand_file +
                            ": embedding_length mismatch");
        continue;
      }
      const std::size_t cand_tokens =
          reader->GetMetadataStringArray("tokenizer.ggml.tokens").size();
      if (target_tokens > 0 && cand_tokens > 0 &&
          target_tokens != cand_tokens) {
        out.notes.push_back("skipped " + cand_file + ": token count mismatch");
        continue;
      }
      mtp_cands.push_back(pick);
      continue;
    }
    out.notes.push_back("skipped " + cand_file + ": not a drafter or tower");
  }

  auto choose = [&](std::vector<Pick>& v, const char* kind) -> Pick* {
    if (v.empty())
      return nullptr;
    std::sort(v.begin(), v.end(), PickLess);
    if (v.size() > 1) {
      std::string ft = v.front().file_type.has_value()
                           ? std::to_string(*v.front().file_type)
                           : std::string("unknown");
      out.notes.push_back("chose " + v.front().file + " among " +
                          std::to_string(v.size()) + " " + kind +
                          " (file_type " + ft + ")");
      for (std::size_t i = 1; i < v.size(); ++i)
        out.notes.push_back("skipped " + v[i].file + ": preferred " +
                            v.front().file);
    }
    return &v.front();
  };

  Pick* tower = choose(tower_cands, "towers");
  Pick* mtp = choose(mtp_cands, "drafters");
  Pick* dflash = choose(dflash_cands, "drafters");
  Pick* dspark = choose(dspark_cands, "drafters");
  if (tower != nullptr)
    out.mmproj = tower->path;
  if (!declared_mtp.empty()) {
    // The card names this file as the MTP drafter of the target. It wins over
    // a sidecar the directory scan found, and a DFlash-2 drafter stays beside
    // it only on qwen4exp, which drafts with both.
    out.mtp_model = declared_mtp;
    if (mtp != nullptr && mtp->path != declared_mtp)
      out.notes.push_back("chose declared MTP sidecar " +
                          fs::path(declared_mtp).filename().string());
    if (dflash != nullptr) {
      if (target_arch == "qwen4exp") {
        out.dflash_model = dflash->path;
      } else {
        out.notes.push_back("skipped " + dflash->file +
                            ": MTP drafter preferred");
      }
    }
    if (dspark != nullptr)
      out.notes.push_back("skipped " + dspark->file +
                          ": MTP drafter preferred");
    return out;
  }
  // A qwen4exp target with both sidecars drafts with both
  // (--speculative dflash2+mtp); every other family keeps the MTP-preferred
  // rule.
  if (mtp != nullptr && dflash != nullptr && target_arch == "qwen4exp") {
    out.mtp_model = mtp->path;
    out.dflash_model = dflash->path;
  } else if (mtp != nullptr) {
    out.mtp_model = mtp->path;
    for (const Pick& p : dflash_cands)
      out.notes.push_back("skipped " + p.file + ": MTP drafter preferred");
    for (const Pick& p : dspark_cands)
      out.notes.push_back("skipped " + p.file + ": MTP drafter preferred");
  } else if (dflash != nullptr) {
    out.dflash_model = dflash->path;
    for (const Pick& p : dspark_cands)
      out.notes.push_back("skipped " + p.file + ": DFlash-2 drafter preferred");
  } else if (dspark != nullptr) {
    out.dspark_model = dspark->path;
  }
  return out;
}

}  // namespace superroc::cli
