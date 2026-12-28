#pragma once

// `superroc tune MODEL`: some of the engine's kernels exist in two forms that
// return the same bits, and which one is faster depends on the machine: its
// power limit, its IOMMU, its memory. The command reads one prompt with each
// form, each in a process of its own (a switch is read once per process), and
// keeps what won in a small file in the user's cache folder.
// `serve llm --recipe auto` sets those switches at start.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace superroc::cli {

struct ModelHeaderFacts;

// One choice between forms of a kernel that return the same bits.
struct TuneChoice {
  std::string_view name;    // for people
  std::string_view family;  // general.architecture of the models it is for
  std::string_view env;     // the switch
  // The values tried against today's default, which is the unset switch.
  std::vector<std::string_view> values;
  // What the unset switch amounts to where the GPU has no IOMMU, and
  // elsewhere, when that is one of `values`: that one is not measured twice.
  std::string_view default_direct;
  std::string_view default_iommu;
  // The GPU unit test that compares every value bit by bit with the default.
  std::string_view same_bits_test;
};

const std::vector<TuneChoice>& TuneChoices();

// The machine and the program a result belongs to.
struct TuneKey {
  std::string gpu;     // "gfx1151 1002:1586"
  std::string driver;  // the amdgpu module's version, or the kernel's
  std::string iommu;   // "on", "off", "unknown"
  std::string engine;
  std::string model;  // TuneModelId
  bool operator==(const TuneKey&) const = default;
};

// Family, size and storage layout. The speed of a prompt depends on the shapes
// and types of the tensors, not on their values, so the file is not hashed.
std::string TuneModelId(const ModelHeaderFacts& facts, std::uintmax_t bytes);

// The first GPU this build runs on, read from sysfs, so that asking does not
// start the GPU runtime. `device` is its folder, empty when there is none.
struct TuneMachine {
  std::string gpu;
  std::string driver;
  std::string iommu = "unknown";
  std::filesystem::path device;
};
TuneMachine ReadTuneMachine(const std::filesystem::path& sys_root = "/sys");

// The choices for this model that can be measured on this machine: those of
// its family for files with 4-bit ROCmFP4 tensors, without the value that is
// the default here.
std::vector<TuneChoice> TuneChoicesFor(const ModelHeaderFacts& facts,
                                       std::string_view iommu);

// Prompt speeds in tokens per second, one entry for each read of the text.
struct TuneArm {
  std::string value;  // empty = the default
  std::vector<double> tok_s;
};

struct TuneVerdict {
  std::size_t winner = 0;     // 0 = the default stays
  std::vector<double> gains;  // by arm, 0.02 = 2 % faster than the default
  double spread = 0;          // standard deviation of the default's reads
};

// arms[0] is the default. The fastest arm wins when its median is at least 1 %
// above the default's and the gain is more than three times the spread of the
// default. Without two reads of the default nothing wins.
TuneVerdict JudgeTune(const std::vector<TuneArm>& arms);

struct TuneMeasurement {
  std::string name;
  std::string env;
  std::vector<TuneArm> arms;
  std::size_t winner = 0;
};

struct TuneResult {
  TuneKey key;
  std::string time;                        // UTC, ISO 8601
  std::map<std::string, std::string> env;  // the switches that won
  std::vector<TuneMeasurement> measured;
  std::vector<std::string> left_out;  // choices there was no time for
};

// Measures one choice after the other. The arms run in the order A B C C B A,
// so that a machine that gets slower or faster on the way does so for all of
// them alike. A winner stays set while the next choice is measured, so what is
// kept was measured together. `measure` runs one process with the given
// switches; an empty answer ends the run with nullopt. A choice is begun only
// when it can be finished within `seconds` (counted by `clock`), but the first
// one always.
using TuneMeasure = std::function<std::vector<double>(
    const std::map<std::string, std::string>&)>;
std::optional<TuneResult> SweepTune(const std::vector<TuneChoice>& choices,
                                    double seconds, const TuneMeasure& measure,
                                    const std::function<double()>& clock);

// $XDG_CACHE_HOME/superroc/tune (else ~/.cache/superroc/tune), like the
// conversation cache; empty when neither variable is set.
std::string TuneDirectory();
std::string TunePath(const std::string& directory, const std::string& model_id);

std::string TuneJson(const TuneResult& result);
// Refuses a file that is not a result, or that sets anything but a value of
// the table above.
std::optional<TuneResult> ParseTune(std::string_view text, std::string* error);
bool WriteTune(const std::string& path, const TuneResult& result,
               std::string* error);
std::optional<TuneResult> ReadTune(const std::string& path, std::string* error);

// What is different, for the line in the log: "driver 6.17 -> 7.0". Empty when
// the keys agree.
std::string TuneKeyDifference(const TuneKey& stored, const TuneKey& now);

// Sets the switches of the file at `path` that are not set already and returns
// the line for the log; empty when there is no file. A file that cannot be read
// or belongs to another machine, engine or model sets nothing.
std::string ApplyTune(const std::string& path, const TuneKey& now);

// ApplyTune for a model on this machine.
std::string ApplyTuneTo(const std::string& model_path,
                        std::string_view engine_version);
// Whether a result is stored for this model file, whatever its key says.
bool HasTune(const std::string& model_path);

int RunTune(std::span<const char* const> args, std::string_view engine_version);

}  // namespace superroc::cli
