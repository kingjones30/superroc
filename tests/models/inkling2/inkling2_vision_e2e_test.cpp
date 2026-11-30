// One image through the text model.
//
//   SUPERROC_INK_GGUF       Q8 text model
//   SUPERROC_INK_MMPROJ     F16 mmproj
//   SUPERROC_INK_IMAGE      test image
//   SUPERROC_INK_VIS_NAME   A, B, or C (else the file name)
//   SUPERROC_INK_VIS_BATCH  default 1: one ForwardPromptBatch with prompt rows.
//                           0: one ForwardToken per position (step row).
//
// Prints one VIS9 line (mode, image, prompt ms, first id, 48 greedy ids) and
// the reply. Exit 0 when the reply names the image's shapes. Prompt ms is the
// prefill only. Image C in batch mode also requires prompt_ms < 10000.

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/image.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/inkling2/vision/encoder.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_vision_e2e_test built without HIP\n";
  return 1;
}
#else

namespace fs = std::filesystem;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::TokenId;
namespace vision = superroc::models::inkling2::vision;

namespace {

const char* kPrompt =
    "What shapes and colors are in this image? Answer in one sentence.";
constexpr int kGenerate = 48;
constexpr std::uint32_t kContext = 3072;

std::string EnvOr(const char* key, const char* fallback) {
  const char* value = std::getenv(key);
  if (value != nullptr && value[0] != '\0')
    return value;
  return fallback;
}

std::vector<std::uint8_t> ReadBytes(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input),
                                   std::istreambuf_iterator<char>());
}

std::unique_ptr<superroc::hip::QwenGpuExecutor> OpenModel(
    const fs::path& path, std::uint32_t max_context) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(path, &error);
  if (owner == nullptr)
    throw std::runtime_error(error);
  auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  if (shared == nullptr)
    throw std::runtime_error(error);
  auto policy = superroc::hip::QwenExecutionPolicy::Production();
  policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
  auto executor = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                         max_context, policy);
  if (executor == nullptr)
    throw std::runtime_error(error);
  if (!executor->GetConfig().inkling2)
    throw std::runtime_error("model is not inkling2_loop");
  return executor;
}

bool HasWord(const std::string& text, const char* word) {
  std::string lower = text;
  for (char& ch : lower)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  const std::string needle = word;
  for (std::size_t at = 0; (at = lower.find(needle, at)) != std::string::npos;
       ++at) {
    const bool left =
        at == 0 || !std::isalpha(static_cast<unsigned char>(lower[at - 1]));
    const std::size_t end = at + needle.size();
    const bool right = end == lower.size() ||
                       !std::isalpha(static_cast<unsigned char>(lower[end]));
    if (left && right)
      return true;
  }
  return false;
}

bool BatchMode() {
  const char* value = std::getenv("SUPERROC_INK_VIS_BATCH");
  if (value == nullptr || value[0] == '\0')
    return true;
  return !(value[0] == '0' && value[1] == '\0');
}

std::string ImageName(const fs::path& path) {
  if (const char* value = std::getenv("SUPERROC_INK_VIS_NAME");
      value != nullptr && value[0] != '\0') {
    std::string name = value;
    if (!name.empty())
      name[0] =
          static_cast<char>(std::toupper(static_cast<unsigned char>(name[0])));
    return name;
  }
  const std::string file = path.filename().string();
  if (file.size() >= 2 && (file[1] == '-' || file[1] == '.')) {
    const char ch =
        static_cast<char>(std::toupper(static_cast<unsigned char>(file[0])));
    if (ch == 'A' || ch == 'B' || ch == 'C')
      return std::string(1, ch);
  }
  return "A";
}

std::string OneLine(std::string text) {
  for (char& ch : text) {
    if (ch == '\n' || ch == '\r')
      ch = ' ';
  }
  return text;
}

}  // namespace

int main() {
  unsetenv("SUPERROC_INK_DUMP");
  unsetenv("SUPERROC_INK_DUMP_ALL");
  unsetenv("SUPERROC_INK_PROMPT_PASS");
  const bool batch = BatchMode();
  const fs::path text = EnvOr("SUPERROC_INK_GGUF", "");
  const fs::path mmproj = EnvOr("SUPERROC_INK_MMPROJ", "");
  const fs::path image_path = EnvOr("SUPERROC_INK_IMAGE", "");
  const std::string image_name = ImageName(image_path);
  for (const fs::path& path : {text, mmproj, image_path}) {
    if (!fs::exists(path)) {
      std::cout << "SKIP missing " << path << "\n";
      return 77;
    }
  }

  try {
    std::string error;
    auto encoder = vision::Encoder::Open(mmproj, &error);
    if (encoder == nullptr)
      throw std::runtime_error(error);
    const auto bytes = std::make_shared<const std::vector<std::uint8_t>>(
        ReadBytes(image_path));
    const superroc::core::Image image = superroc::core::DecodeImage(*bytes);
    const vision::Encoder::Output encoded = encoder->Encode(image, &error);
    encoder.reset();
    if (encoded.n_tokens <= 0 || encoded.data.empty())
      throw std::runtime_error(error.empty() ? "encode produced no rows"
                                             : error);
    double emb_sum = 0.0;
    for (const float value : encoded.data)
      emb_sum += value;

    auto executor = OpenModel(text, kContext);
    const auto& tokenizer = executor->GetTokenizer();
    if (encoded.width != static_cast<int>(executor->GetConfig().hidden_size))
      throw std::runtime_error("projector width does not match hidden size");

    ChatMessage message{ChatRole::kUser, kPrompt};
    ChatMessage::ImagePart part;
    part.offset = 0;
    part.bytes = bytes;
    message.images.push_back(std::move(part));
    ChatTemplateOptions options;
    std::vector<vision::Placement> slots;
    const auto tokens = superroc::tokenization::Inkling2RenderAndTokenize(
        tokenizer, std::span<const ChatMessage>(&message, 1), {}, options,
        &error, &slots);
    if (!tokens.has_value())
      throw std::runtime_error(error.empty() ? "render failed" : error);
    if (slots.size() != 1 ||
        slots[0].n_tokens != static_cast<std::uint32_t>(encoded.n_tokens))
      throw std::runtime_error("image slot count does not match the encoder");
    if (tokens->size() + static_cast<std::size_t>(kGenerate) >
        executor->GetMaxContext())
      throw std::runtime_error("prompt plus 48 tokens exceeds the context");
    if (batch && tokens->size() > executor->GetMaxPromptBatch())
      throw std::runtime_error("prompt does not fit in one prompt batch");

    struct DeviceRows {
      float* p = nullptr;
      explicit DeviceRows(std::size_t bytes) {
        HIP_CHECK(hipMalloc(&p, bytes));
      }
      ~DeviceRows() {
        if (p != nullptr)
          (void)hipFree(p);
      }
      DeviceRows(const DeviceRows&) = delete;
      DeviceRows& operator=(const DeviceRows&) = delete;
    };
    DeviceRows device_rows(encoded.data.size() * sizeof(float));
    HIP_CHECK(hipMemcpy(device_rows.p, encoded.data.data(),
                        encoded.data.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    const std::size_t hidden = static_cast<std::size_t>(encoded.width);
    const auto row_at = [&](std::uint32_t pos) -> const float* {
      const vision::Placement& slot = slots[0];
      if (pos < slot.pos_begin || pos >= slot.pos_begin + slot.n_tokens)
        return nullptr;
      return device_rows.p + (pos - slot.pos_begin) * hidden;
    };

    executor->Reset();
    TokenId next = 0;
    if (batch) {
      std::vector<std::uint32_t> positions(slots[0].n_tokens);
      for (std::uint32_t i = 0; i < slots[0].n_tokens; ++i)
        positions[i] = slots[0].pos_begin + i;
      executor->SetInklingPromptRows(device_rows.p, std::move(positions));
    }
    const auto prompt_begin = std::chrono::steady_clock::now();
    if (batch) {
      next = executor->ForwardPromptBatch(*tokens, 0, true);
    } else {
      for (std::size_t i = 0; i < tokens->size(); ++i) {
        executor->SetInklingStepRow(row_at(static_cast<std::uint32_t>(i)));
        const bool last = i + 1 == tokens->size();
        next = executor->ForwardToken((*tokens)[i],
                                      static_cast<std::uint32_t>(i), last);
      }
    }
    const auto prompt_end = std::chrono::steady_clock::now();
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(prompt_end - prompt_begin)
            .count();
    std::vector<TokenId> generated;
    generated.reserve(kGenerate);
    generated.push_back(next);
    for (int i = 1; i < kGenerate; ++i) {
      executor->SetInklingStepRow(nullptr);
      next = executor->ForwardToken(
          next, static_cast<std::uint32_t>(tokens->size() + i - 1), true);
      generated.push_back(next);
    }
    std::string reply;
    for (const TokenId id : generated)
      reply += tokenizer.DecodeToken(id);
    reply = OneLine(std::move(reply));
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "VIS9 mode=" << (batch ? "batch" : "step")
              << " image=" << image_name << " prompt_ms=" << prompt_ms
              << " first_id=" << generated[0] << " ids=";
    for (std::size_t i = 0; i < generated.size(); ++i) {
      if (i != 0)
        std::cout << ' ';
      std::cout << generated[i];
    }
    std::cout << "\nVIS9 reply " << reply << "\n";
    std::cout << "VIS9 n_tokens=" << tokens->size()
              << " image_begin=" << slots[0].pos_begin
              << " image_n=" << slots[0].n_tokens << " width=" << slots[0].width
              << " height=" << slots[0].height << " hidden=" << encoded.width
              << " emb_sum=" << emb_sum << "\n";

    int failures = 0;
    const char* words_c[] = {"green", "triangle"};
    const char* words_ab[] = {"red", "circle", "blue", "square"};
    const char* const* words = image_name == "C" ? words_c : words_ab;
    const int word_count = image_name == "C" ? 2 : 4;
    for (int i = 0; i < word_count; ++i) {
      if (HasWord(reply, words[i])) {
        std::cout << "PASS word " << words[i] << "\n";
      } else {
        ++failures;
        std::cout << "FAIL word " << words[i] << "\n";
      }
    }
    if (batch && image_name == "C" && prompt_ms >= 10000.0) {
      ++failures;
      std::cout << "FAIL prompt_ms " << prompt_ms << " want < 10000\n";
    }
    if (failures != 0) {
      std::cout << "FAIL inkling2_vision_e2e_test\n";
      return 1;
    }
    std::cout << "PASS inkling2_vision_e2e_test\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL inkling2_vision_e2e_test: " << ex.what() << "\n";
    return 1;
  }
}

#endif
