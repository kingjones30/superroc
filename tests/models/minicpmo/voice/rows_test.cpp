#include <hip/hip_runtime.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/testing/or_inf.hpp"

int main(int argc, char** argv) try {
  using namespace superroc;
  if (argc != 2)
    throw std::invalid_argument("Pass the MiniCPM-o text GGUF.");
  std::string error;
  std::shared_ptr<const core::GgufReader> reader =
      core::GgufReader::OpenFile(argv[1], &error);
  if (!reader)
    throw std::runtime_error(error);
  auto model = hip::QwenGpuModel::CreateFromGguf(reader, &error);
  if (!model)
    throw std::runtime_error(error);
  auto exec = hip::QwenGpuExecutor::Create(model, &error);
  if (!exec)
    throw std::runtime_error(error);
  constexpr unsigned count = 24;
  auto ids = model->GetTokenizer().Encode(
      "Explain why the sky looks blue in daylight.");
  const auto start = ids.size();
  const auto width = model->GetConfig().hidden_size;
  std::vector<float> weights(width), decoded;
  if (hipMemcpy(weights.data(), model->GetWeights().output_norm.data,
                width * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("Cannot read final norm weights.");
  exec->SetPromptHiddenCapture(false);
  auto next = exec->ForwardPromptBatch(ids);
  for (unsigned i = 0; i < count; ++i) {
    ids.push_back(next);
    next = exec->ForwardToken(next, start + i);
    auto row = exec->CopyLastNormalizedHidden();
    decoded.insert(decoded.end(), row.begin(), row.end());
  }
  exec->Reset();
  exec->SetPromptHiddenCapture(true);
  (void)exec->ForwardPromptBatch(ids);
  auto captured = exec->GetPromptHiddenStates();
  if (captured.size() != ids.size() * width || decoded.size() != count * width)
    throw std::runtime_error("Missing hidden rows.");
  double worst = 0;
  for (unsigned i = 0; i < count; ++i) {
    auto row = captured.subspan((start + i) * width, width);
    double sum = 0;
    for (double x : row)
      sum += x * x;
    const double scale = 1 / std::sqrt(sum / width + 1e-6);
    double diff = 0, norm = 0;
    for (unsigned j = 0; j < width; ++j) {
      const double expected = row[j] * scale * weights[j];
      const double d = decoded[i * width + j] - expected;
      diff += d * d;
      norm += expected * expected;
    }
    double relative = std::sqrt(diff / norm);
    if (!std::isfinite(relative))
      throw std::runtime_error("Invalid relative error.");
    worst = std::max(worst, superroc::test::OrInf(relative));
  }
  std::cout << "rows=" << count << " worst_relative_l2=" << worst << '\n';
  return worst < 2e-2 ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
