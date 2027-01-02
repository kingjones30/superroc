// Built by name: one chat turn with Hy4.1 Flash on this engine's package.
// hy4_say MODEL TEXT [--effort high|no_think] [--tokens N] [--temp T]
// [--seed S]: prints the reply as it comes and the two speeds. Temperature 0
// takes the likeliest token.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/chat.hpp"
#include "src/models/hy4_flash/engine.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace {

std::uint32_t Pick(const std::vector<float>& logits, double temperature,
                   std::mt19937_64* random) {
  const auto top = std::max_element(logits.begin(), logits.end());
  if (temperature <= 0.0) {
    return static_cast<std::uint32_t>(top - logits.begin());
  }
  double sum = 0.0;
  std::vector<double> weight(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    weight[i] = std::exp((logits[i] - *top) / temperature);
    sum += weight[i];
  }
  double left = std::uniform_real_distribution<double>(0.0, sum)(*random);
  for (std::size_t i = 0; i < weight.size(); ++i) {
    left -= weight[i];
    if (left <= 0.0) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return static_cast<std::uint32_t>(top - logits.begin());
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::models::hy4_flash::Hy4FlashModel;
  using Clock = std::chrono::steady_clock;
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " MODEL TEXT [--effort WORD] [--tokens N] [--temp T]"
                 " [--seed S]\n";
    return 2;
  }
  superroc::tokenization::Hy4ChatOptions options;
  std::uint32_t limit = 256;
  double temperature = 0.0;
  std::mt19937_64 random(1);
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string name = argv[i];
    if (name == "--effort") {
      options.effort = argv[i + 1];
    } else if (name == "--tokens") {
      limit = static_cast<std::uint32_t>(std::stoul(argv[i + 1]));
    } else if (name == "--temp") {
      temperature = std::stod(argv[i + 1]);
    } else if (name == "--seed") {
      random.seed(std::stoull(argv[i + 1]));
    }
  }

  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(argv[1], &error);
  if (reader == nullptr) {
    std::cerr << "hy4_say: " << error << '\n';
    return 1;
  }
  const auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "hy4_say: tokenizer: " << error << '\n';
    return 1;
  }
  superroc::tokenization::ChatMessage message;
  message.role = superroc::tokenization::ChatRole::kUser;
  message.content = argv[2];
  const auto prompt = superroc::tokenization::RenderHy4ChatIds(
      *tokenizer, std::span(&message, 1), {}, options, &error);
  if (!prompt) {
    std::cerr << "hy4_say: prompt: " << error << '\n';
    return 1;
  }
  auto model = Hy4FlashModel::Load(argv[1], {}, &error);
  auto session =
      model
          ? model->CreateSession(
                static_cast<std::uint32_t>(prompt->size()) + limit + 64, &error)
          : nullptr;
  if (session == nullptr) {
    std::cerr << "hy4_say: " << error << '\n';
    return 1;
  }

  std::vector<std::uint32_t> ids(prompt->begin(), prompt->end());
  std::vector<float> logits;
  const auto start = Clock::now();
  if (!session->Forward(ids, &logits, &error)) {
    std::cerr << "hy4_say: prompt failed: " << error << '\n';
    return 1;
  }
  const auto first = Clock::now();
  std::uint32_t count = 0;
  const char* why = "limit";
  while (count < limit) {
    const std::uint32_t id = Pick(logits, temperature, &random);
    if (tokenizer->IsStopToken(id) || id == options.control_words.hy_end) {
      why = "stop";
      break;
    }
    std::cout << tokenizer->DecodeTokenCopy(id) << std::flush;
    ++count;
    if (!session->Forward(std::span(&id, 1), &logits, &error)) {
      std::cerr << "hy4_say: reply failed: " << error << '\n';
      return 1;
    }
  }
  const double prompt_s = std::chrono::duration<double>(first - start).count();
  const double reply_s =
      std::chrono::duration<double>(Clock::now() - first).count();
  std::cout << "\n[" << why << "] prompt " << ids.size() << " tokens "
            << static_cast<double>(ids.size()) / prompt_s << " tok/s, reply "
            << count << " tokens " << count / reply_s << " tok/s\n";
  return 0;
}

#else
int main() {
  return 77;
}
#endif  // defined(ENGINE_ENABLE_HIP)
