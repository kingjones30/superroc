#include "src/cli/logits/write.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <system_error>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"

namespace superroc::cli::logits {
namespace {

std::string WindowBin(std::int64_t w) {
  return "window-" + std::to_string(w) + ".bin";
}

std::string WindowIds(std::int64_t w) {
  return "window-" + std::to_string(w) + ".ids.json";
}

void WriteLe32(std::ostream& out, float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(float) == 4);
  std::memcpy(&bits, &value, 4);
  const unsigned char bytes[4] = {
      static_cast<unsigned char>(bits),
      static_cast<unsigned char>(bits >> 8),
      static_cast<unsigned char>(bits >> 16),
      static_cast<unsigned char>(bits >> 24),
  };
  out.write(reinterpret_cast<const char*>(bytes), 4);
}

json::Value IdsJson(const std::vector<std::int32_t>& ids) {
  json::Value array = json::Value::array();
  for (const std::int32_t id : ids) {
    array.push_back(id);
  }
  return array;
}

}  // namespace

bool WriteRowBytes(std::ostream& out, std::span<const float> row) {
  if constexpr (std::endian::native == std::endian::little) {
    out.write(reinterpret_cast<const char*>(row.data()),
              static_cast<std::streamsize>(row.size_bytes()));
  } else {
    for (const float value : row) {
      WriteLe32(out, value);
    }
  }
  return static_cast<bool>(out);
}

bool FiniteRow(std::span<const float> row) {
  for (const float value : row) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

std::size_t RowsFor(std::size_t ids, bool all_rows) {
  if (ids == 0) {
    return 0;
  }
  return all_rows ? ids : ids - 1;
}

std::uint64_t BytesNeeded(const std::vector<Text>& texts, std::size_t vocab,
                          bool all_rows) {
  std::uint64_t bytes = 0;
  for (const Text& text : texts) {
    bytes += static_cast<std::uint64_t>(RowsFor(text.ids.size(), all_rows)) *
             static_cast<std::uint64_t>(vocab) * 4U;
  }
  return bytes;
}

int PrepareOutDir(const std::filesystem::path& dir,
                  const std::vector<Text>& texts, std::string* error) {
  std::error_code ec;
  if (std::filesystem::exists(dir, ec) &&
      !std::filesystem::is_directory(dir, ec)) {
    *error = "'" + dir.string() + "' is not a directory";
    return 2;
  }
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    *error = "cannot create '" + dir.string() + "'";
    return 2;
  }
  auto exists = [&](const std::string& name) {
    return std::filesystem::exists(dir / name);
  };
  if (exists("manifest.json") || exists("manifest.json.tmp")) {
    *error = "manifest.json already exists";
    return 2;
  }
  for (const Text& text : texts) {
    if (exists(WindowBin(text.w)) || exists(WindowIds(text.w))) {
      *error = WindowBin(text.w) + " already exists";
      return 2;
    }
  }
  return 0;
}

int CheckFreeSpace(const std::filesystem::path& dir, std::uint64_t needed,
                   std::string* error) {
  std::error_code ec;
  const auto space = std::filesystem::space(dir, ec);
  if (ec) {
    *error = "cannot read free space of '" + dir.string() + "'";
    return 2;
  }
  if (space.available < needed) {
    *error = "not enough free space in '" + dir.string() + "'";
    return 2;
  }
  return 0;
}

int WriteLogits(const std::filesystem::path& dir,
                const std::vector<Text>& texts, bool all_rows,
                RowSource* source, const ManifestInfo& info, std::ostream& err,
                std::string* error) {
  json::Value manifest = json::Value::object();
  manifest["version"] = info.version;
  if (!info.commit.empty() && info.commit != "unknown") {
    manifest["commit"] = info.commit;
  }
  manifest["model"] = info.model;
  manifest["file_size"] = info.file_size;
  manifest["architecture"] = info.architecture;
  manifest["vocabulary"] = info.vocabulary;
  manifest["path"] = info.path;
  manifest["recipe"] = info.recipe;
  manifest["overlay"] = info.overlay;
  json::Value env = json::Value::object();
  for (const auto& kv : info.env) {
    env[kv.first] = kv.second;
  }
  manifest["env"] = std::move(env);
  manifest["device"] = info.device;
  json::Value windows = json::Value::array();

  const std::size_t vocab =
      source != nullptr ? source->vocab() : info.vocabulary;

  for (const Text& text : texts) {
    const std::size_t want = RowsFor(text.ids.size(), all_rows);
    const auto ids_path = dir / WindowIds(text.w);
    {
      std::ofstream ids_out(ids_path, std::ios::binary | std::ios::trunc);
      if (!ids_out) {
        *error = "cannot write " + ids_path.string();
        return 1;
      }
      ids_out << IdsJson(text.ids).dump() << '\n';
      if (!ids_out) {
        *error = "cannot write " + ids_path.string();
        return 1;
      }
    }

    const auto bin_path = dir / WindowBin(text.w);
    std::ofstream bin(bin_path, std::ios::binary | std::ios::trunc);
    if (!bin) {
      *error = "cannot write " + bin_path.string();
      return 1;
    }

    std::size_t got = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (want > 0) {
      if (source == nullptr) {
        *error = "no row source";
        return 1;
      }
      const std::span<const std::int32_t> feed(
          text.ids.data(), all_rows ? text.ids.size() : text.ids.size() - 1);
      std::string run_error;
      const bool ran = source->Run(
          feed, info.path == "reply",
          [&](std::span<const float> logits) {
            if (logits.size() < vocab) {
              run_error = "short logit row";
              return false;
            }
            const std::span<const float> row = logits.first(vocab);
            if (!FiniteRow(row)) {
              run_error = "text " + std::to_string(text.w) + " row " +
                          std::to_string(got) + " is not finite";
              return false;
            }
            if (!WriteRowBytes(bin, row)) {
              run_error = "write failed";
              return false;
            }
            ++got;
            return got <= want;
          },
          &run_error);
      if (!ran || got != want) {
        *error = run_error.empty() ? "row source failed" : run_error;
        return 1;
      }
    }
    bin.close();
    if (!bin) {
      *error = "write failed";
      return 1;
    }
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    const double tok_s =
        ms > 0.0 ? (1000.0 * static_cast<double>(want) / ms) : 0.0;
    err << text.w << " " << want << " " << ms << " " << tok_s << "\n";

    json::Value one = json::Value::object();
    one["w"] = text.w;
    one["ids"] = static_cast<std::uint64_t>(text.ids.size());
    one["rows"] = static_cast<std::uint64_t>(want);
    one["sha256"] = crypto::Sha256FileHex(bin_path);
    one["milliseconds"] = ms;
    windows.push_back(std::move(one));
  }

  manifest["texts"] = std::move(windows);
  const auto tmp = dir / "manifest.json.tmp";
  const auto dest = dir / "manifest.json";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      *error = "cannot write manifest";
      return 1;
    }
    out << manifest.dump() << '\n';
    if (!out) {
      *error = "cannot write manifest";
      return 1;
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp, dest, ec);
  if (ec) {
    *error = "cannot rename manifest";
    return 1;
  }
  return 0;
}

}  // namespace superroc::cli::logits
