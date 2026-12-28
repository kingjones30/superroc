#ifndef SUPERROC_CLI_BENCH_REPORT_HPP_
#define SUPERROC_CLI_BENCH_REPORT_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::cli {

struct BenchStats {
  double mean{0.0};
  double stddev{0.0};
};

inline BenchStats ComputeStats(const std::vector<double>& values) {
  if (values.empty()) {
    return {.mean = 0.0, .stddev = 0.0};
  }
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  const double mean = sum / static_cast<double>(values.size());
  if (values.size() <= 1) {
    return {.mean = mean, .stddev = 0.0};
  }
  double sq_sum = 0.0;
  for (const double v : values) {
    sq_sum += (v - mean) * (v - mean);
  }
  const double variance = sq_sum / static_cast<double>(values.size() - 1);
  return {.mean = mean, .stddev = std::sqrt(variance)};
}

inline std::vector<tokenization::TokenId> MakeBenchmarkTokens(
    std::size_t count, std::size_t start_pos = 0) {
  std::vector<tokenization::TokenId> tokens(count);
  for (std::size_t i = 0; i < count; ++i) {
    tokens[i] =
        static_cast<tokenization::TokenId>(((start_pos + i) % 1000) + 100);
  }
  return tokens;
}

inline std::string MakeTestName(std::string_view prefix, std::size_t count,
                                std::size_t depth) {
  std::string result = std::string(prefix) + std::to_string(count);
  if (depth > 0) {
    result += " @ d" + std::to_string(depth);
  }
  return result;
}

/// The columns that stay the same in every row of the result table.
struct BenchModelColumns {
  std::string name;
  std::string size;
  std::string params;
};

inline BenchModelColumns DescribeBenchModel(const core::GgufReader& reader,
                                            std::string_view model_name) {
  std::uint64_t parameter_count = 0;
  for (const auto& tensor : reader.GetTensors()) {
    parameter_count += tensor.ElementCount();
  }
  std::ostringstream size, params;
  size << std::fixed << std::setprecision(2)
       << static_cast<double>(reader.GetSize()) / (1024.0 * 1024.0 * 1024.0)
       << " GiB";
  params << std::fixed << std::setprecision(2)
         << static_cast<double>(parameter_count) / 1'000'000'000.0 << " B";
  return {.name = std::string(model_name) + " " + reader.GetQuantizationLabel(),
          .size = size.str(),
          .params = params.str()};
}

inline void PrintBenchHeader(std::ostream& out) {
  out << "| " << std::left << std::setw(30) << "model"
      << " | " << std::right << std::setw(10) << "size"
      << " | " << std::right << std::setw(10) << "params"
      << " | " << std::left << std::setw(10) << "backend"
      << " | " << std::right << std::setw(15) << "test"
      << " | " << std::right << std::setw(21) << "t/s"
      << " |\n";
  out << "| " << std::string(30, '-') << " | " << std::string(10, '-') << " | "
      << std::string(10, '-') << " | " << std::string(10, '-') << " | "
      << std::string(15, '-') << " | " << std::string(21, '-') << " |\n";
}

inline void PrintBenchRow(std::ostream& out, const BenchModelColumns& model,
                          std::string_view test_name, const BenchStats& stats) {
  std::ostringstream speed;
  speed << std::fixed << std::setprecision(2) << stats.mean << " ± "
        << stats.stddev;
  out << "| " << std::left << std::setw(30) << model.name << " | " << std::right
      << std::setw(10) << model.size << " | " << std::right << std::setw(10)
      << model.params << " | " << std::left << std::setw(10) << "ROCm (HIP)"
      << " | " << std::right << std::setw(15) << test_name << " | "
      << std::right << std::setw(21) << speed.str() << " |\n"
      << std::flush;
}

/// With --json: the runs behind a row, one line for programs (`superroc tune`).
inline void PrintBenchRuns(std::ostream& out, bool wanted,
                           const std::string& test_name,
                           const std::vector<double>& runs) {
  if (!wanted)
    return;
  json::Value line = json::Value::object();
  line["test"] = test_name;
  json::Value values = json::Value::array();
  for (const double v : runs)
    values.push_back(v);
  line["tok_s"] = std::move(values);
  out << line.dump() << '\n' << std::flush;
}

}  // namespace superroc::cli

#endif  // SUPERROC_CLI_BENCH_REPORT_HPP_
