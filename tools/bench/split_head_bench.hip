// split_head_bench FAMILY MODEL TENSOR ROWS_FILE [CAP] [LABEL]
//
// A model's own output head (TENSOR of a GGUF file) on its own head inputs
// (ROWS_FILE: float32 rows), as the full head and in two stages: milliseconds
// per pass, vocabulary rows computed, kept tokens against the full head, and
// the errors of the first stage in units of the bound's deviation.
// FAMILY: gemv (LaunchGEMV without a cap), gemma4 (CAP), nemochonk.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/core/hip/split_head_rows.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/nemochonk/kernels/rocm/gemv.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace sh = superroc::hip::split_head;

namespace {

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}
template<class T>
T* Device(std::size_t count) {
  T* p = nullptr;
  Require(hipMalloc(&p, count * sizeof(T)) == hipSuccess, "device memory");
  return p;
}
template<class T>
void Get(std::vector<T>* host, const T* device) {
  Require(hipMemcpy(host->data(), device, host->size() * sizeof(T),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download");
}
double Now() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int Run(int argc, char** argv) {
  Require(argc >= 5, "usage: FAMILY MODEL TENSOR ROWS_FILE [CAP] [LABEL]");
  const std::string family = argv[1];
  const float cap = argc > 5 ? static_cast<float>(std::atof(argv[5])) : 0.0F;
  const std::string label = argc > 6 ? argv[6] : family;
  std::string error;
  const auto file = superroc::core::GgufReader::OpenFile(argv[2], &error);
  Require(file != nullptr, "model file: " + error);
  const auto* tensor = file->FindTensor(argv[3]);
  Require(tensor != nullptr && tensor->dimensions.size() == 2, "no tensor");
  const int width = static_cast<int>(tensor->dimensions[0]);
  const int rows = static_cast<int>(tensor->dimensions[1]);
  auto* weights = Device<std::uint8_t>(tensor->size_bytes);
  Require(hipMemcpy(weights, tensor->data, tensor->size_bytes,
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload");
  std::ifstream in(argv[4], std::ios::binary | std::ios::ate);
  Require(in.good(), "rows file");
  const std::size_t inputs =
      static_cast<std::size_t>(in.tellg()) / sizeof(float) / width;
  std::vector<float> h(inputs * width);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(h.data()),
          static_cast<std::streamsize>(h.size() * sizeof(float)));
  Require(in.good() && inputs >= 16, "rows file");
  auto* x = Device<float>(h.size());
  Require(hipMemcpy(x, h.data(), h.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload");

  const auto make = [&]() -> std::unique_ptr<sh::Rows> {
    if (family == "nemochonk")
      return superroc::models::nemochonk::rocm::NcSplitHeadRows(
          weights, tensor->type, static_cast<std::uint32_t>(rows),
          static_cast<std::uint32_t>(width));
    if (family == "gemma4")
      return superroc::models::gemma4::gpu::Gemma4SplitHeadRows(
          weights, tensor->type, static_cast<std::size_t>(rows),
          static_cast<std::size_t>(width), cap);
    return superroc::hip::GemvSplitHeadRows(weights, tensor->type,
                                            static_cast<std::size_t>(rows),
                                            static_cast<std::size_t>(width));
  };
  const auto code = make();
  Require(code != nullptr, "no row code for this head");
  std::string log;
  sh::HeadOptions options;
  options.name = label.c_str();
  {
    const auto head = sh::Head::Create(make(), weights, tensor->type, rows,
                                       width, options, nullptr, &log);
    std::printf("%s\n", log.c_str());
    Require(head != nullptr, "two-stage head");
  }
  auto memory = sh::Allocate(rows, width);
  Require(memory.copy != nullptr, "copy");
  std::vector<double> build;
  for (int i = 0; i < 5; ++i) {
    const double start = Now();
    Require(
        sh::Build(weights, tensor->type, memory.copy, rows, width, nullptr) &&
            hipStreamSynchronize(nullptr) == hipSuccess,
        "build");
    build.push_back(Now() - start);
  }
  std::printf(
      "%s: %d x %d type %d, head %.1f MB, copy %.1f MB, copy built in "
      "%.1f ms (first %.1f)\n",
      label.c_str(), rows, width, static_cast<int>(tensor->type),
      tensor->size_bytes / 1e6, sh::CopyBytes(rows, width) / 1e6, Median(build),
      build[0]);

  const auto state = sh::detail::Layout(memory.scratch, rows).state;
  auto* full = Device<float>(static_cast<std::size_t>(sh::kInputs) * rows);
  auto* guess = Device<float>(rows);
  auto* audit = Device<sh::Audit>(1);
  const sh::Audit none{};
  Require(hipMemcpy(audit, &none, sizeof(none), hipMemcpyHostToDevice) ==
              hipSuccess,
          "audit");
  auto top = std::make_unique<sh::Top>();
  const auto pass = [&](std::size_t first, int n, float slack) {
    sh::RowsPass p;
    p.input = code->At(x, static_cast<int>(first));
    p.n = n;
    p.rows = rows;
    p.slack = slack;
    p.scratch = memory.scratch;
    p.top = memory.top;
    Require(sh::LaunchBounds(memory.copy, code->InputOf(p.input), rows, n,
                             width, memory.scratch, nullptr) &&
                code->Launch(p),
            "two-stage pass");
    return p;
  };

  // Values, rows computed, and the error model: inputs of the whole file.
  const std::size_t used = std::min<std::size_t>(inputs, 256);
  const std::size_t every = inputs / used;
  std::vector<float> f(rows), b(rows), g(rows);
  // 11 is what temperature 1 with top-k 64 and top-p 0.95 asks for.
  for (const float slack : {0.0F, 3.0F, 7.0F, 11.0F}) {
    std::vector<double> computed, kept;
    int opens = 0;
    double squares = 0.0, largest = 0.0;
    std::array<double, 5> listed{};
    constexpr std::array<double, 5> kWider{1.0, 1.02, 1.05, 1.10, 1.15};
    for (std::size_t i = 0; i < used; ++i) {
      const auto p = pass(i * every, 1, slack);
      Require(code->Full(p.input, full, 1, nullptr) &&
                  sh::LaunchAudit(memory.top, full, rows, 1, audit, nullptr) &&
                  hipMemcpy(top.get(), memory.top, sizeof(sh::Top),
                            hipMemcpyDeviceToHost) == hipSuccess,
              "audit");
      opens += top->open;
      if (top->open == 0) {
        computed.push_back(top->computed);
        kept.push_back(top->count[0]);
      }
      if (slack != 0.0F)
        continue;
      sh::detail::State s;
      Require(
          hipMemcpy(&s, state, sizeof(s), hipMemcpyDeviceToHost) == hipSuccess,
          "state");
      Get(&b, sh::Bounds(memory.scratch, rows));
      // Raw logits: the cap undone would lose digits, so compare the bound
      // with the estimate and the raw full row where there is no cap.
      Require(sh::LaunchEstimate(memory.copy, code->InputOf(p.input), guess,
                                 rows, width, memory.scratch, nullptr),
              "estimate");
      Get(&g, guess);
      Get(&f, full);
      for (int j = 0; j < rows; ++j) {
        for (std::size_t w = 0; w < kWider.size(); ++w)
          listed[w] += g[j] + kWider[w] * (static_cast<double>(b[j]) - g[j]) >=
                       s.below[0];
        const double raw =
            cap > 0.0F ? cap * std::atanh(static_cast<double>(f[j]) / cap)
                       : f[j];
        if (cap > 0.0F && std::fabs(f[j]) > 0.9F * cap)
          continue;
        const double deviation =
            (static_cast<double>(b[j]) - g[j]) / (sh::kSigmas * 1.002);
        const double e = (raw - g[j]) / deviation;
        squares += e * e;
        largest = std::max(largest, std::fabs(e));
      }
    }
    if (computed.empty()) {
      std::printf("%s: slack %.0f: every pass open\n", label.c_str(), slack);
      continue;
    }
    auto sorted = computed;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0, sum_kept = 0.0;
    for (std::size_t i = 0; i < computed.size(); ++i) {
      sum += computed[i];
      sum_kept += kept[i];
    }
    std::printf(
        "%s: slack %.0f, %zu inputs, open %d: rows computed mean %.0f "
        "median %.0f p90 %.0f most %.0f, tokens kept mean %.1f\n",
        label.c_str(), slack, used, opens,
        sum / static_cast<double>(computed.size()), sorted[sorted.size() / 2],
        sorted[sorted.size() * 9 / 10], sorted.back(),
        sum_kept / static_cast<double>(computed.size()));
    if (slack == 0.0F) {
      std::printf(
          "%s: error in deviations: variance %.3f, largest %.2f of "
          "%.0f\n",
          label.c_str(), squares / static_cast<double>(used) / rows, largest,
          sh::kSigmas);
      std::printf("%s: rows listed when the bound is wider:", label.c_str());
      for (std::size_t w = 0; w < kWider.size(); ++w)
        std::printf(" x%.2f %.0f", kWider[w],
                    listed[w] / static_cast<double>(used));
      std::printf("\n");
    }
  }
  sh::Audit result{};
  Require(hipMemcpy(&result, audit, sizeof(result), hipMemcpyDeviceToHost) ==
              hipSuccess,
          "audit");
  std::printf(
      "%s: against the full head: %llu inputs, tokens lost %llu, "
      "values changed %llu\n",
      label.c_str(), static_cast<unsigned long long>(result.inputs),
      static_cast<unsigned long long>(result.lost),
      static_cast<unsigned long long>(result.changed));

  // Speed: passes over consecutive inputs, the arms in turn.
  constexpr int kPasses = 16, kRounds = 15;
  for (const int n : {1, 2, 4, 8}) {
    std::array<std::vector<double>, 5> times;
    for (int round = 0; round < kRounds; ++round) {
      for (int arm = 0; arm < 5; ++arm) {
        const int which = (arm + round) % 5;
        Require(hipStreamSynchronize(nullptr) == hipSuccess, "stream");
        const double start = Now();
        for (int i = 0; i < kPasses; ++i) {
          const std::size_t first =
              (static_cast<std::size_t>(round) * kPasses + i) * 37 %
              (inputs - n + 1);
          if (which == 0) {
            Require(code->Full(code->At(x, static_cast<int>(first)), full, n,
                               nullptr),
                    "full");
          } else if (which == 1) {
            Require(sh::LaunchBounds(
                        memory.copy,
                        code->InputOf(code->At(x, static_cast<int>(first))),
                        rows, n, width, memory.scratch, nullptr),
                    "first stage");
          } else {
            (void)pass(first, n, which == 2 ? 0.0F : which == 3 ? 7.0F : 11.0F);
          }
        }
        Require(hipStreamSynchronize(nullptr) == hipSuccess, "stream");
        times[which].push_back((Now() - start) / kPasses);
      }
    }
    std::printf(
        "%s: %d inputs a pass: full %.3f ms, first stage %.3f, two "
        "stages %.3f (slack 0) %.3f (slack 7) %.3f (slack 11), saved %.3f\n",
        label.c_str(), n, Median(times[0]), Median(times[1]), Median(times[2]),
        Median(times[3]), Median(times[4]),
        Median(times[0]) - Median(times[2]));
    std::fflush(stdout);
  }
  return result.lost == 0 && result.changed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "split_head_bench: %s\n", e.what());
    return 2;
  }
}
