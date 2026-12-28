// `superroc tune` without a GPU: the table of choices, the rule that decides,
// the order of the runs, the stored file and what it may set.
#include "src/cli/tune/tune.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "src/cli/serve/recipe.hpp"
#include "src/core/amd/target.hpp"
#include "src/core/env.hpp"
#include "src/core/model_family.hpp"

namespace {

namespace cli = superroc::cli;
namespace fs = std::filesystem;
using Env = std::map<std::string, std::string>;

int failures = 0;

void Check(bool condition, const std::string& what) {
  std::cout << (condition ? "PASS " : "FAIL ") << what << "\n";
  if (!condition) {
    ++failures;
  }
}

void TestTable() {
  std::set<std::string_view> switches;
  std::set<std::string_view> built_in;
  for (const auto& row : cli::AllFamilySwitches()) {
    built_in.insert(row.second.key);
  }
  for (const cli::TuneChoice& choice : cli::TuneChoices()) {
    const std::string name(choice.env);
    Check(switches.insert(choice.env).second, name + " stands there once");
    Check(built_in.count(choice.env) == 0,
          name + " is not a family switch as well");
    const auto* family = superroc::core::FindModelFamily(choice.family);
    Check(family != nullptr, name + " is for a family the engine knows");
    Check(!choice.same_bits_test.empty() && !choice.name.empty(),
          name + " names the test that compares the bits");
    std::set<std::string_view> values(choice.values.begin(),
                                      choice.values.end());
    Check(!values.empty() && values.size() == choice.values.size() &&
              values.count("") == 0,
          name + " has different values, none of them empty");
    for (const std::string_view v :
         {choice.default_direct, choice.default_iommu}) {
      Check(v.empty() || values.count(v) == 1,
            name + ": what the default amounts to is one of the values");
    }
  }
}

cli::ModelHeaderFacts Facts(const std::string& arch, const std::string& type) {
  cli::ModelHeaderFacts facts;
  facts.arch = arch;
  facts.types = {"F32", type};
  facts.layout_id = 0xAB;
  return facts;
}

void TestChoicesFor() {
  const auto fp4 = Facts("qwen35", "Q4_0_ROCMFP4_FAST");
  const auto lane = [&](std::string_view iommu) {
    for (const auto& choice : cli::TuneChoicesFor(fp4, iommu)) {
      if (choice.env == "SUPERROC_QWEN_FP4_LANE") {
        return std::string(choice.values.at(0)) +
               (choice.values.size() == 1 ? "" : " and more");
      }
    }
    return std::string("missing");
  };
  Check(lane("off") == "6144", "no IOMMU: every width is the default");
  Check(lane("on") == "1", "IOMMU: up to 6,144 columns is the default");
  Check(lane("unknown") == "1", "unknown counts as with an IOMMU");
  Check(cli::TuneChoicesFor(Facts("qwen35", "Q8_0"), "off").empty(),
        "nothing to choose without 4-bit ROCmFP4 tensors");
  Check(cli::TuneChoicesFor(Facts("inkling2_loop", "Q4_0_ROCMFP4"), "off")
            .empty(),
        "nothing to choose for another family");
  Check(cli::TuneModelId(Facts("a/../b", "F32"), 12) ==
            "a----b-12-00000000000000ab",
        "the model's id is a plain file name");
  Check(cli::TuneModelId(Facts(std::string(300, 'x'), "F32"), 12).size() < 120,
        "a long name in the header still fits a file name");
}

std::size_t Winner(const std::vector<cli::TuneArm>& arms) {
  return cli::JudgeTune(arms).winner;
}

void TestRule() {
  const std::vector<double> base = {700, 701, 699, 700};  // spread 0.12 %
  Check(Winner({{"", base}, {"1", {714, 715, 713, 714}}}) == 1,
        "2 % faster wins");
  Check(Winner({{"", base}, {"1", {706, 706, 706, 706}}}) == 0,
        "0.9 % faster does not");
  Check(Winner({{"", base}, {"1", {690, 690, 690, 690}}}) == 0,
        "slower does not");
  // Spread 1.2 %: a gain of 2 % says nothing, one of 5 % does.
  const std::vector<double> loose = {692, 708, 692, 708};
  Check(Winner({{"", loose}, {"1", {714, 714, 714, 714}}}) == 0,
        "2 % is not enough when the default varies by more than 1 %");
  Check(Winner({{"", loose}, {"1", {735, 735, 735, 735}}}) == 1, "5 % is");
  Check(Winner({{"", base}, {"1", {714, 714}}, {"2", {721, 721}}}) == 2,
        "the fastest of two winners");
  Check(Winner({{"", base}, {"1", {900, 700, 700, 700}}}) == 0,
        "one fast read is no gain");
  Check(Winner({{"", {700}}, {"1", {800, 800}}}) == 0 && Winner({}) == 0 &&
            Winner({{"", {0, 0}}, {"1", {800, 800}}}) == 0,
        "nothing wins against a default that was not measured");
}

std::string Label(const Env& env) {
  std::string out;
  for (const auto& [name, value] : env) {
    out += (out.empty() ? "" : "+") + name + value;
  }
  return out.empty() ? "-" : out;
}

void TestSweep() {
  const std::vector<cli::TuneChoice> choices = {
      {"first", "f", "A", {"1", "2"}, "", "", "t"},
      {"second", "f", "B", {"1"}, "", "", "t"}};
  double now = 0;
  std::string order;
  const cli::TuneMeasure measure = [&](const Env& env) {
    order += Label(env) + " ";
    now += 10;
    double speed = 100;
    if (env.count("A") != 0) {
      speed = env.at("A") == "2" ? 110 : 90;
    }
    return std::vector<double>{speed, speed + 0.1};
  };
  const std::function<double()> clock = [&] { return now; };
  auto result = cli::SweepTune(choices, 1000, measure, clock);
  Check(
      order == "- A1 A2 A2 A1 - A2 A2+B1 A2+B1 A2 ",
      "forth and back, and the winner stays on for the next choice: " + order);
  Check(result.has_value() && result->env == Env{{"A", "2"}} &&
            result->measured.size() == 2 && result->measured[0].winner == 2 &&
            result->measured[1].winner == 0 && result->left_out.empty() &&
            result->measured[0].arms[1].tok_s.size() == 4,
        "the first choice has a winner, the second keeps the default");
  now = 0;
  order.clear();
  result = cli::SweepTune(choices, 90, measure, clock);
  Check(result.has_value() && result->measured.size() == 1 &&
            result->left_out == std::vector<std::string>{"second"},
        "a choice that would end too late is left out and named");
  result = cli::SweepTune(choices, 1, measure, clock);
  Check(result.has_value() && result->measured.size() == 1,
        "the first choice is always measured");
  int left = 3;
  result = cli::SweepTune(
      choices, 1000,
      [&](const Env&) {
        return --left < 0 ? std::vector<double>() : std::vector<double>{1, 1};
      },
      clock);
  Check(!result.has_value(), "a failed measurement ends the run");
}

cli::TuneResult Sample() {
  cli::TuneResult result;
  result.key = {"gfx1151 1002:1586", "7.0", "off", "0.27.1 (abc)", "m-1-2"};
  result.time = "2026-12-27T10:00:00Z";
  result.env = {{"SUPERROC_QWEN_FP4_LANE", "6144"}};
  result.measured = {{"widest product",
                      "SUPERROC_QWEN_FP4_LANE",
                      {{"", {700.5, 701.25}}, {"6144", {720, 721}}},
                      1}};
  result.left_out = {"launch order"};
  return result;
}

void Write(const fs::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary) << text;
}

void TestFile(const fs::path& dir) {
  const cli::TuneResult sample = Sample();
  const std::string path = (dir / "tune" / "m-1-2.json").string();
  std::string error;
  Check(cli::WriteTune(path, sample, &error), "written: " + error);
  const auto read = cli::ReadTune(path, &error);
  Check(
      read.has_value() && read->key == sample.key &&
          read->time == sample.time && read->env == sample.env &&
          read->left_out == sample.left_out && read->measured.size() == 1 &&
          read->measured[0].winner == 1 &&
          read->measured[0].arms[0].tok_s == sample.measured[0].arms[0].tok_s &&
          read->measured[0].arms[1].value == "6144",
      "read back as it was written");
  std::size_t files = 0;
  for ([[maybe_unused]] const auto& entry :
       fs::directory_iterator(dir / "tune")) {
    ++files;
  }
  Check(files == 1, "no half-written file stays behind");

  const auto refused = [&](std::string text, const std::string& what) {
    error.clear();
    Check(!cli::ParseTune(text, &error).has_value() && !error.empty(),
          what + " is refused: " + error);
  };
  const std::string good = cli::TuneJson(sample);
  Check(cli::ParseTune(good, &error).has_value(), "the text itself is read");
  const auto with = [&](const std::string& from, const std::string& to) {
    std::string text = good;
    const std::size_t at = text.find(from);
    Check(at != std::string::npos, "the text has " + from);
    return at == std::string::npos ? text : text.replace(at, from.size(), to);
  };
  refused("", "an empty file");
  refused(good.substr(0, good.size() / 2), "half a file");
  refused("[1, 2]", "another kind of JSON");
  refused(with("superroc-tune/1", "superroc-tune/9"), "a later format");
  refused(with("{\"SUPERROC_QWEN_FP4_LANE\"", "{\"LD_PRELOAD\""),
          "a switch that is not in the table");
  refused(with("LANE\":\"6144\"", "LANE\":\"0\""),
          "a value that is not in the table");
}

void TestApply(const fs::path& dir) {
  constexpr const char* kSwitch = "SUPERROC_QWEN_FP4_LANE";
  const cli::TuneResult sample = Sample();
  const std::string path = (dir / "apply.json").string();
  std::string error;
  Check(cli::WriteTune(path, sample, &error), "written: " + error);
  const auto value = [&] {
    const char* v = superroc::core::GetEnv(kSwitch);
    return std::string(v == nullptr ? "unset" : v);
  };
  const auto one_line = [](const std::string& line) {
    return !line.empty() && line.find('\n') == std::string::npos;
  };
  ::unsetenv(kSwitch);
  std::string line = cli::ApplyTune((dir / "none.json").string(), sample.key);
  Check(line.empty() && value() == "unset", "no file, no word");
  line = cli::ApplyTune(path, sample.key);
  Check(value() == "6144" && one_line(line) &&
            line.find("SUPERROC_QWEN_FP4_LANE=6144 (+2.8 %)") !=
                std::string::npos,
        "the winner is set and logged: " + line);
  ::setenv(kSwitch, "1", 1);
  line = cli::ApplyTune(path, sample.key);
  Check(value() == "1" && one_line(line) &&
            line.find("kept SUPERROC_QWEN_FP4_LANE") != std::string::npos,
        "a switch the user set wins: " + line);
  ::unsetenv(kSwitch);
  for (const auto& [part, name] :
       std::vector<std::pair<std::string cli::TuneKey::*, std::string>>{
           {&cli::TuneKey::gpu, "GPU"},
           {&cli::TuneKey::driver, "driver"},
           {&cli::TuneKey::iommu, "IOMMU"},
           {&cli::TuneKey::engine, "engine"},
           {&cli::TuneKey::model, "model"}}) {
    cli::TuneKey other = sample.key;
    other.*part = "other";
    line = cli::ApplyTune(path, other);
    Check(value() == "unset" && one_line(line) &&
              line.find(name + " " + sample.key.*part + " -> other") !=
                  std::string::npos,
          "another " + name + " sets nothing: " + line);
  }
  Write(path, "not JSON");
  line = cli::ApplyTune(path, sample.key);
  Check(value() == "unset" && one_line(line) &&
            line.find("ignored") != std::string::npos,
        "a broken file sets nothing: " + line);
  fs::remove(path);
  Check(::mkfifo(path.c_str(), 0600) == 0, "a pipe instead of the file");
  line = cli::ApplyTune(path, sample.key);
  Check(value() == "unset" && line.find("ignored") != std::string::npos,
        "a pipe is not opened: " + line);
  fs::remove(path);
  cli::TuneResult plain = sample;
  plain.env.clear();
  plain.measured[0].winner = 0;
  Check(cli::WriteTune(path, plain, &error), "written: " + error);
  line = cli::ApplyTune(path, sample.key);
  Check(value() == "unset" &&
            line.find("defaults are the fastest") != std::string::npos,
        "defaults that won are said: " + line);
}

void TestMachine(const fs::path& dir) {
  if (superroc::amd::kTarget != "gfx1151") {
    return;
  }
  const fs::path sys = dir / "sys";
  const fs::path nodes = sys / "class/kfd/kfd/topology/nodes";
  const fs::path device = sys / "bus/pci/devices/0000:c5:00.0";
  fs::create_directories(nodes / "0");
  fs::create_directories(nodes / "1");
  fs::create_directories(device);
  Check(cli::ReadTuneMachine(sys).gpu.empty(), "no node, no GPU");
  Write(nodes / "0/properties", "simd_count 0\ngfx_target_version 0\n");
  Write(nodes / "1/properties",
        "simd_count 80\ngfx_target_version 110501\nvendor_id 4098\n"
        "device_id 5510\nlocation_id 50432\ndomain 0\n");
  Write(device / "vendor", "0x1002\n");
  auto machine = cli::ReadTuneMachine(sys);
  Check(machine.gpu == "gfx1151 1002:1586" && machine.device == device &&
            machine.iommu == "off" && !machine.driver.empty(),
        "GPU, folder and driver from sysfs: " + machine.gpu);
  fs::create_directories(device / "iommu_group");
  fs::create_directories(sys / "module/amdgpu");
  Write(sys / "module/amdgpu/version", "6.16.6\n");
  machine = cli::ReadTuneMachine(sys);
  Check(machine.iommu == "on" && machine.driver == "6.16.6",
        "an IOMMU and the module's own version");
  Write(nodes / "1/properties", "gfx_target_version 100306\n");
  Check(cli::ReadTuneMachine(sys).gpu.empty(),
        "a GPU this build does not run on does not count");
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() /
                       ("superroc-tune-test-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  TestTable();
  TestChoicesFor();
  TestRule();
  TestSweep();
  TestFile(dir);
  TestApply(dir);
  TestMachine(dir);
  std::error_code code;
  fs::remove_all(dir, code);
  std::cout << (failures == 0 ? "tune_test: all passed\n"
                              : "tune_test: FAILURES\n");
  return failures == 0 ? 0 : 1;
}
