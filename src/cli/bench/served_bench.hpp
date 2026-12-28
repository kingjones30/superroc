#ifndef SUPERROC_CLI_SERVED_BENCH_HPP_
#define SUPERROC_CLI_SERVED_BENCH_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>

#include "src/cli/bench/bench_report.hpp"
#include "src/cli/serve/text_generation_backend.hpp"

namespace superroc::cli {

struct BenchOptions;

/// Loads options.model_path with its drafter the way `serve` does. Returns
/// null and sets *error when the load fails.
using BenchModelLoader =
    std::function<std::shared_ptr<server::TextGenerationBackend>(
        const BenchOptions& options, std::uint32_t max_context,
        std::string* error)>;

/// Whether the benchmark runs this architecture through the server's request
/// path: the families with an engine of their own, and the Inkling 2 DSpark
/// drafter, which only the server loads.
[[nodiscard]] bool BenchRunsServed(std::string_view architecture,
                                   std::string_view speculative_backend);

/// An option the served benchmark does not take, as a message; empty if none.
[[nodiscard]] std::string ServedBenchRefusal(const BenchOptions& options);

/// Runs the pp and tg rows as requests of token IDs, one at a time. A pp row
/// counts the prompt tokens that were computed, a tg row the tokens behind
/// the first one, which the prompt already gives.
int RunServedBenchmark(const BenchOptions& options,
                       const BenchModelColumns& columns,
                       server::TextGenerationBackend& backend,
                       std::ostream& out, std::ostream& log);

/// The loader of the superroc program. It stands outside the CLI library: the
/// server's model backends are part of the program only.
[[nodiscard]] std::shared_ptr<server::TextGenerationBackend>
LoadServedBenchModel(const BenchOptions& options, std::uint32_t max_context,
                     std::string* error);

}  // namespace superroc::cli

#endif  // SUPERROC_CLI_SERVED_BENCH_HPP_
