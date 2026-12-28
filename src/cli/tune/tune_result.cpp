// The parts of `superroc tune` that need no GPU: the table of choices, the
// rule that decides, the file that keeps the result, and its use at start.
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/cli/serve/recipe.hpp"
#include "src/cli/tune/tune.hpp"
#include "src/core/amd/target.hpp"
#include "src/core/env.hpp"
#include "src/core/hip/gpu_iommu.hpp"
#include "src/core/json.hpp"

namespace superroc::cli {
namespace {

constexpr std::string_view kSchema = "superroc-tune/1";
constexpr std::uintmax_t kMaxFileBytes = 1U << 20;
constexpr double kLeastGain = 0.01;
constexpr double kSpreads = 3.0;

double Median(std::vector<double> values) {
  if (values.empty()) {
    return 0;
  }
  std::sort(values.begin(), values.end());
  const std::size_t half = values.size() / 2;
  return values.size() % 2 != 0 ? values[half]
                                : (values[half - 1] + values[half]) / 2;
}

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.pop_back();
  }
  return text;
}

std::uint64_t Property(const std::string& properties, std::string_view key) {
  std::istringstream lines(properties);
  std::string name;
  std::uint64_t value = 0;
  while (lines >> name >> value) {
    if (name == key) {
      return value;
    }
  }
  return 0;
}

std::string Hex(std::uint64_t value) {
  char text[17];
  const auto end = std::to_chars(text, text + sizeof(text), value, 16).ptr;
  return {text, end};
}

const TuneChoice* FindChoice(std::string_view env) {
  for (const TuneChoice& choice : TuneChoices()) {
    if (choice.env == env) {
      return &choice;
    }
  }
  return nullptr;
}

std::string PercentText(double gain) {
  char text[32];
  std::snprintf(text, sizeof(text), "%+.1f %%", gain * 100);
  return text;
}

}  // namespace

const std::vector<TuneChoice>& TuneChoices() {
  static const std::vector<TuneChoice> choices = {
      // Two row tiles of the widest product fetch the activations once: worth
      // it where the memory is the limit, not on a chip with a low power limit.
      {"shared fetch of the down product",
       "muse-glimmer",
       "SUPERROC_FP4_DOWN_PAIRS",
       {"1"},
       "",
       "",
       "fp4_regw_pairs_test"},
      // The lane kernel reads the weights in many places at once, which costs
      // more where an IOMMU stands before the GPU.
      {"widest product of the lane kernel",
       "qwen35",
       "SUPERROC_QWEN_FP4_LANE",
       {"1", "6144"},
       "1",
       "6144",
       "qwen_fp4_lane_test"},
      // How many token tiles walk the weights together (default 4,4,8).
      {"launch order of the lane kernel",
       "qwen35",
       "SUPERROC_QWEN_FP4_LANE_ORDER",
       {"4,4,4", "8,8,8"},
       "",
       "",
       "qwen_fp4_lane_test"},
  };
  return choices;
}

std::string TuneModelId(const ModelHeaderFacts& facts, std::uintmax_t bytes) {
  std::string arch;
  // A file name has at most 255 bytes.
  for (const char c : std::string_view(facts.arch).substr(0, 64)) {
    arch += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '-';
  }
  return arch + "-" + std::to_string(bytes) + "-" +
         LayoutIdText(facts.layout_id);
}

TuneMachine ReadTuneMachine(const std::filesystem::path& sys_root) {
  TuneMachine machine;
  machine.driver = ReadText(sys_root / "module" / "amdgpu" / "version");
  if (utsname name{}; machine.driver.empty() && ::uname(&name) == 0) {
    machine.driver = name.release;
  }
  const auto nodes = sys_root / "class" / "kfd" / "kfd" / "topology" / "nodes";
  std::error_code error;
  for (int node = 0;; ++node) {
    const auto file = nodes / std::to_string(node) / "properties";
    if (!std::filesystem::exists(file, error)) {
      return machine;
    }
    const std::string text = ReadText(file);
    // 110501 = gfx1151: the last two pairs of digits are single hex digits.
    const std::uint64_t version = Property(text, "gfx_target_version");
    if (version == 0) {
      continue;
    }
    const std::string gfx = "gfx" + std::to_string(version / 10000) +
                            Hex(version / 100 % 100) + Hex(version % 100);
    if (!superroc::amd::Matches(gfx)) {
      continue;
    }
    machine.gpu = gfx + " " + Hex(Property(text, "vendor_id")) + ":" +
                  Hex(Property(text, "device_id"));
    const std::uint64_t place = Property(text, "location_id");
    char bus[32];
    std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.%x",
                  static_cast<unsigned>(Property(text, "domain")),
                  static_cast<unsigned>(place >> 8 & 0xFF),
                  static_cast<unsigned>(place >> 3 & 0x1F),
                  static_cast<unsigned>(place & 7));
    machine.device = sys_root / "bus" / "pci" / "devices" / bus;
    switch (superroc::hip::ReadGpuIommu(machine.device)) {
      case superroc::hip::GpuIommu::kOff:
        machine.iommu = "off";
        break;
      case superroc::hip::GpuIommu::kOn:
        machine.iommu = "on";
        break;
      case superroc::hip::GpuIommu::kUnknown:
        break;
    }
    return machine;
  }
}

std::vector<TuneChoice> TuneChoicesFor(const ModelHeaderFacts& facts,
                                       std::string_view iommu) {
  std::vector<TuneChoice> out;
  if (std::none_of(facts.types.begin(), facts.types.end(),
                   [](const std::string& type) {
                     return type.starts_with("Q4_0_ROCMFP4");
                   })) {
    return out;
  }
  for (TuneChoice choice : TuneChoices()) {
    if (choice.family != facts.arch) {
      continue;
    }
    const std::string_view now =
        iommu == "off" ? choice.default_direct : choice.default_iommu;
    if (!now.empty()) {
      std::erase(choice.values, now);
    }
    if (!choice.values.empty()) {
      out.push_back(std::move(choice));
    }
  }
  return out;
}

TuneVerdict JudgeTune(const std::vector<TuneArm>& arms) {
  TuneVerdict verdict;
  verdict.gains.assign(arms.size(), 0.0);
  if (arms.empty() || arms[0].tok_s.size() < 2) {
    return verdict;
  }
  const std::vector<double>& base = arms[0].tok_s;
  const double middle = Median(base);
  double sum = 0;
  for (const double v : base) {
    sum += v;
  }
  const double mean = sum / static_cast<double>(base.size());
  if (!(middle > 0) || !(mean > 0)) {
    return verdict;
  }
  double squares = 0;
  for (const double v : base) {
    squares += (v - mean) * (v - mean);
  }
  verdict.spread =
      std::sqrt(squares / static_cast<double>(base.size() - 1)) / mean;
  double best = 0;
  for (std::size_t i = 1; i < arms.size(); ++i) {
    const double gain = Median(arms[i].tok_s) / middle - 1;
    verdict.gains[i] = gain;
    if (gain >= kLeastGain && gain > kSpreads * verdict.spread && gain > best) {
      best = gain;
      verdict.winner = i;
    }
  }
  return verdict;
}

std::optional<TuneResult> SweepTune(const std::vector<TuneChoice>& choices,
                                    double seconds, const TuneMeasure& measure,
                                    const std::function<double()>& clock) {
  TuneResult result;
  const double begin = clock();
  std::size_t runs = 0;
  for (const TuneChoice& choice : choices) {
    TuneMeasurement row;
    row.name = choice.name;
    row.env = choice.env;
    row.arms.emplace_back();
    for (const std::string_view value : choice.values) {
      row.arms.push_back({std::string(value), {}});
    }
    const std::size_t arms = row.arms.size();
    if (runs != 0) {
      const double spent = clock() - begin;
      const double each = spent / static_cast<double>(runs);
      if (spent + each * static_cast<double>(2 * arms) > seconds) {
        result.left_out.push_back(row.name);
        continue;
      }
    }
    for (std::size_t i = 0; i < 2 * arms; ++i) {
      TuneArm& arm = row.arms[i < arms ? i : 2 * arms - 1 - i];
      std::map<std::string, std::string> env = result.env;
      if (!arm.value.empty()) {
        env[row.env] = arm.value;
      }
      const std::vector<double> reads = measure(env);
      if (reads.empty()) {
        return std::nullopt;
      }
      arm.tok_s.insert(arm.tok_s.end(), reads.begin(), reads.end());
      ++runs;
    }
    row.winner = JudgeTune(row.arms).winner;
    if (row.winner != 0) {
      result.env[row.env] = row.arms[row.winner].value;
    }
    result.measured.push_back(std::move(row));
  }
  return result;
}

std::string TuneDirectory() {
  const char* cache = ::superroc::core::GetEnv("XDG_CACHE_HOME");
  const char* home = ::superroc::core::GetEnv("HOME");
  if (cache != nullptr && cache[0] != '\0') {
    return std::string(cache) + "/superroc/tune";
  }
  if (home != nullptr && home[0] != '\0') {
    return std::string(home) + "/.cache/superroc/tune";
  }
  return {};
}

std::string TunePath(const std::string& directory,
                     const std::string& model_id) {
  return directory.empty() ? std::string()
                           : directory + "/" + model_id + ".json";
}

std::string TuneJson(const TuneResult& result) {
  json::Value out = json::Value::object();
  out["schema"] = std::string(kSchema);
  json::Value key = json::Value::object();
  key["gpu"] = result.key.gpu;
  key["driver"] = result.key.driver;
  key["iommu"] = result.key.iommu;
  key["engine"] = result.key.engine;
  key["model"] = result.key.model;
  out["key"] = std::move(key);
  out["time"] = result.time;
  json::Value env = json::Value::object();
  for (const auto& [name, value] : result.env) {
    env[name] = value;
  }
  out["env"] = std::move(env);
  json::Value measured = json::Value::array();
  for (const TuneMeasurement& row : result.measured) {
    json::Value item = json::Value::object();
    item["name"] = row.name;
    item["env"] = row.env;
    item["winner"] = row.arms[row.winner].value;
    json::Value arms = json::Value::array();
    for (const TuneArm& arm : row.arms) {
      json::Value entry = json::Value::object();
      entry["value"] = arm.value;
      json::Value reads = json::Value::array();
      for (const double v : arm.tok_s) {
        reads.push_back(v);
      }
      entry["tok_s"] = std::move(reads);
      arms.push_back(std::move(entry));
    }
    item["arms"] = std::move(arms);
    measured.push_back(std::move(item));
  }
  out["measured"] = std::move(measured);
  json::Value left = json::Value::array();
  for (const std::string& name : result.left_out) {
    left.push_back(name);
  }
  out["left_out"] = std::move(left);
  return out.dump() + "\n";
}

std::optional<TuneResult> ParseTune(std::string_view text, std::string* error) {
  const auto refuse = [&](std::string why) {
    if (error != nullptr) {
      *error = std::move(why);
    }
    return std::optional<TuneResult>();
  };
  json::Value in;
  try {
    in = json::parse(text);
  } catch (const std::exception& e) {
    return refuse(e.what());
  }
  const json::Value* key = in.find("key");
  const json::Value* env = in.find("env");
  const json::Value* measured = in.find("measured");
  if (in.member_str("schema") != kSchema || key == nullptr || env == nullptr ||
      !env->is_object() || measured == nullptr || !measured->is_array()) {
    return refuse("not a " + std::string(kSchema) + " file");
  }
  TuneResult result;
  result.key = {key->member_str("gpu"), key->member_str("driver"),
                key->member_str("iommu"), key->member_str("engine"),
                key->member_str("model")};
  result.time = in.member_str("time");
  // The switches go into the environment of a server: only what this program
  // can have written gets there.
  for (const auto& [name, value] : env->members()) {
    const TuneChoice* choice = FindChoice(name);
    if (choice == nullptr || !value.is_string() ||
        std::find(choice->values.begin(), choice->values.end(), value.str()) ==
            choice->values.end()) {
      return refuse("it sets " + name + " to something that was not measured");
    }
    result.env[name] = value.str();
  }
  for (const json::Value& item : measured->items()) {
    TuneMeasurement row;
    row.name = item.member_str("name");
    row.env = item.member_str("env");
    const std::string winner = item.member_str("winner");
    const json::Value* arms = item.find("arms");
    if (arms == nullptr || arms->items().empty()) {
      return refuse("a measurement without its numbers");
    }
    for (const json::Value& entry : arms->items()) {
      TuneArm arm;
      arm.value = entry.member_str("value");
      if (const json::Value* reads = entry.find("tok_s")) {
        for (const json::Value& v : reads->items()) {
          arm.tok_s.push_back(v.as_double());
        }
      }
      if (arm.value == winner) {
        row.winner = row.arms.size();
      }
      row.arms.push_back(std::move(arm));
    }
    result.measured.push_back(std::move(row));
  }
  if (const json::Value* left = in.find("left_out")) {
    for (const json::Value& name : left->items()) {
      result.left_out.push_back(name.get_str());
    }
  }
  return result;
}

bool WriteTune(const std::string& path, const TuneResult& result,
               std::string* error) {
  const std::filesystem::path file(path);
  std::error_code code;
  std::filesystem::create_directories(file.parent_path(), code);
  const std::string part = path + ".part-" + std::to_string(::getpid());
  bool written = false;
  {
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    out << TuneJson(result);
    out.close();
    written = !out.fail();
  }
  if (written) {
    std::filesystem::rename(part, file, code);
    written = !code;
  }
  if (!written) {
    std::filesystem::remove(part, code);
    if (error != nullptr) {
      *error = "cannot write '" + path + "'";
    }
  }
  return written;
}

std::optional<TuneResult> ReadTune(const std::string& path,
                                   std::string* error) {
  std::error_code code;
  // Anything but a plain file, a pipe say, could block the start of a server.
  const bool plain = std::filesystem::is_regular_file(path, code);
  const auto bytes = plain ? std::filesystem::file_size(path, code) : 0;
  if (code || !plain || bytes > kMaxFileBytes) {
    if (error != nullptr) {
      *error = bytes > kMaxFileBytes ? "it is too large" : "it cannot be read";
    }
    return std::nullopt;
  }
  return ParseTune(ReadText(path), error);
}

std::string TuneKeyDifference(const TuneKey& stored, const TuneKey& now) {
  std::string out;
  const auto compare = [&out](std::string_view what, const std::string& then,
                              const std::string& today) {
    if (then != today) {
      out += (out.empty() ? "" : ", ") + std::string(what) + " " +
             (then.empty() ? "none" : then) + " -> " +
             (today.empty() ? "none" : today);
    }
  };
  compare("GPU", stored.gpu, now.gpu);
  compare("driver", stored.driver, now.driver);
  compare("IOMMU", stored.iommu, now.iommu);
  compare("engine", stored.engine, now.engine);
  compare("model", stored.model, now.model);
  return out;
}

std::string ApplyTune(const std::string& path, const TuneKey& now) {
  std::error_code code;
  if (path.empty() || !std::filesystem::exists(path, code)) {
    return {};
  }
  std::string error;
  const std::optional<TuneResult> result = ReadTune(path, &error);
  if (!result.has_value()) {
    return "[tune] ignored '" + path + "': " + error;
  }
  if (const std::string changed = TuneKeyDifference(result->key, now);
      !changed.empty()) {
    return "[tune] not used, it was measured before a change (" + changed +
           "); run `superroc tune` again";
  }
  std::string line;
  for (const auto& [name, value] : result->env) {
    if (::superroc::core::GetEnv(name) != nullptr) {
      line += "; kept " + name + " as it is set";
      continue;
    }
    ::setenv(name.c_str(), value.c_str(), 0);
    line += "; " + name + "=" + value;
    for (const TuneMeasurement& row : result->measured) {
      if (row.env == name) {
        line += " (" + PercentText(JudgeTune(row.arms).gains[row.winner]) + ")";
      }
    }
  }
  return "[tune] measured " + result->time +
         (line.empty() ? "; the defaults are the fastest here" : line);
}

namespace {
struct ModelPlace {
  std::string id;
  std::string path;
};
std::optional<ModelPlace> PlaceOf(const std::string& model_path) {
  std::error_code code;
  const auto bytes = std::filesystem::file_size(model_path, code);
  const auto facts = code ? std::nullopt : ReadModelHeaderFacts(model_path);
  if (!facts.has_value()) {
    return std::nullopt;
  }
  const std::string id = TuneModelId(*facts, bytes);
  return ModelPlace{id, TunePath(TuneDirectory(), id)};
}
}  // namespace

std::string ApplyTuneTo(const std::string& model_path,
                        std::string_view engine_version) {
  const auto place = PlaceOf(model_path);
  if (!place.has_value()) {
    return {};
  }
  const TuneMachine machine = ReadTuneMachine();
  return ApplyTune(place->path, {machine.gpu, machine.driver, machine.iommu,
                                 std::string(engine_version), place->id});
}

bool HasTune(const std::string& model_path) {
  const auto place = PlaceOf(model_path);
  std::error_code code;
  return place.has_value() && !place->path.empty() &&
         std::filesystem::exists(place->path, code);
}

}  // namespace superroc::cli
