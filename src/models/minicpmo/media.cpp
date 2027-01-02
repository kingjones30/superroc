#include "src/models/minicpmo/media.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"
#include "src/models/minicpmo/audio/mel.hpp"
#include "src/models/minicpmo/prompt.hpp"
#include "src/models/minicpmo/speech/sampling.hpp"
#include "src/models/qwen/vision/image_cache.hpp"

namespace superroc::models::minicpmo {
namespace {
constexpr auto kCapacity = qwen::vision::ImageCache::kDefaultCapacityBytes;
constexpr auto kRow = vision::Encoder::kWidth * sizeof(float);
static_assert(vision::Encoder::kWidth == audio::Encoder::kWidth);

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

void Add(crypto::Sha256Hasher& hash, std::string_view text) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}
}  // namespace

std::shared_ptr<Media> Media::Open(const std::filesystem::path& model,
                                   const std::string& option,
                                   const std::string& voice_dir) {
  auto result = std::make_shared<Media>();
  if (option == "off")
    return result;
  const std::filesystem::path picture =
      option.empty() ? model.parent_path() / "MiniCPM-o-5_5-vision-F16.gguf"
                     : std::filesystem::path(option);
  const auto sound = picture.parent_path() / "MiniCPM-o-5_5-audio-F16.gguf";
  if (!option.empty() || std::filesystem::exists(picture)) {
    result->vision_ = vision::Encoder::Open(model, picture);
    result->vision_->Upload();
  }
  if (std::filesystem::exists(sound)) {
    result->audio_ = std::make_unique<audio::Encoder>(sound);
    result->audio_identity_ = crypto::Sha256FileHex(sound);
    if (voice_dir != "off")
      result->DiscoverVoices(voice_dir.empty()
                                 ? model.parent_path() / "speech"
                                 : std::filesystem::path(voice_dir));
  }
  return result;
}

void Media::DiscoverVoices(const std::filesystem::path& directory) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(directory / "voices", ec))
    return;
  std::size_t talker_weights = 0;
  for (auto name :
       {"MiniCPM-o-5_5-tts-F16.gguf", "causal_hift.gguf", "encoder.gguf",
        "flow_extra.gguf", "flow_matching.gguf", "prompt_cache.gguf"}) {
    auto path = directory / name;
    if (!fs::is_regular_file(path, ec))
      return;
    auto bytes = fs::file_size(path, ec);
    if (ec || !bytes)
      return;
    if (path.filename() == "MiniCPM-o-5_5-tts-F16.gguf")
      talker_weights = bytes;
  }
  for (const auto& file : fs::directory_iterator(directory / "voices")) {
    auto path = file.path();
    if (path.extension() != ".gguf" || !file.is_regular_file() ||
        !fs::is_regular_file(fs::path(path).replace_extension(".wav"), ec))
      continue;
    auto name = path.stem().string();
    if (name.empty() || name == "." || name == "..")
      continue;
    voices_.push_back(name);
  }
  if (voices_.empty())
    return;
  std::ranges::sort(voices_);
  voice_dir_ = directory;
  // Device allocation counts from the causal renderer's prompt-cache
  // layout, in bytes. A nonzero request seed needs its own noise tables.
  constexpr std::size_t shared = 1'210'367'756, turn = 635'255'808;
  constexpr std::size_t seeded_noise = 268'800'000;
  voice_weights_ = voices_.size() * shared + talker_weights;
  // Talker::Impl allocates KV, logits, IDs and projection work per turn.
  constexpr std::size_t talker = 2 * speech::kCapacity * 768 * 20 +
                                 speech::kEos + 1 + speech::kCapacity +
                                 (10 + 2) * (2 * 768 + 4 * 3072);
  voice_scratch_ = turn + seeded_noise + sizeof(float) * talker;
}

std::size_t Media::ResidentBytes() const noexcept {
  return voice_weights_ + (vision_ ? vision_->ResidentBytes() : 0) +
         (audio_ ? audio_->ResidentBytes() : 0);
}

std::size_t Media::ScratchBytes(std::size_t context) const noexcept {
  if (!vision_ && !audio_)
    return 0;
  // Live rows can outlast eviction, and the canvas stays through decode.
  return voice_scratch_ + kCapacity +
         context * (kRow + 3 * sizeof(std::int32_t));
}

std::shared_ptr<const float> Media::Encode(
    const MediaPart& part,
    const vision::Encoder::CancellationCheck& cancelled) {
  std::lock_guard lock(mutex_);
  if (cancelled && cancelled())
    throw std::runtime_error("MiniCPM-o encoding cancelled");
  if (part.cache) {
    auto it = std::ranges::find(cache_, part.key, &Entry::key);
    if (it != cache_.end()) {
      cache_.splice(cache_.begin(), cache_, it);
      return it->data;
    }
  }
  const auto bytes = part.rows * kRow;
  std::shared_ptr<const float> data;
  if (part.input.pcm) {
    auto rows = audio_->Encode(*part.input.pcm);
    if (rows.size() != part.rows * std::size_t(audio::Encoder::kWidth))
      throw std::runtime_error("MiniCPM-o audio row count mismatch");
    float* device = nullptr;
    Check(hipMalloc(reinterpret_cast<void**>(&device), bytes));
    data = std::shared_ptr<float>(device, [](float* p) { (void)hipFree(p); });
    Check(hipMemcpy(device, rows.data(), bytes, hipMemcpyHostToDevice));
  } else {
    auto rows =
        vision_->Encode(core::DecodeImage(*part.input.bytes), {}, cancelled);
    if (rows->rows() != part.rows)
      throw std::runtime_error("MiniCPM-o vision row count mismatch");
    data = std::shared_ptr<const float>(rows, rows->data());
  }
  if (part.cache && bytes <= kCapacity) {
    cache_.push_front({part.key, data, bytes});
    bytes_ += bytes;
    while (bytes_ > kCapacity) {
      bytes_ -= cache_.back().bytes;
      cache_.pop_back();
    }
  }
  return data;
}

qwen::vision::Prompt Media::Prepare(
    const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    tokenization::ChatTemplateOptions options, unsigned limit, bool cache) {
  std::vector<vision::Layout> layouts;
  std::vector<std::size_t> samples;
  std::vector<std::shared_ptr<MediaPart>> pictures, sounds;
  for (const auto& msg : messages) {
    for (const auto& input : msg.images) {
      auto part = std::make_shared<MediaPart>();
      part->encoders = shared_from_this();
      part->input = input;
      part->cache = cache;
      crypto::Sha256Hasher hash;
      if (input.pcm) {
        if (!audio_)
          throw std::invalid_argument("MiniCPM-o audio sidecar is missing");
        Add(hash, "minicpmo-audio-mono-16000-pool5-v1");
        Add(hash, audio_identity_);
        hash.Update({reinterpret_cast<const std::uint8_t*>(input.pcm->data()),
                     input.pcm->size() * sizeof(float)});
        samples.push_back(input.pcm->size());
        part->rows = audio::Rows(samples.back());
        sounds.push_back(part);
      } else {
        if (!vision_ || !input.bytes)
          throw std::invalid_argument(
              "MiniCPM-o image input requires --mmproj");
        Add(hash, "minicpmo-image-448-9-16x-v1");
        Add(hash, vision_->identity());
        hash.Update(*input.bytes);
        layouts.push_back(vision::Plan(core::ReadImageSize(*input.bytes)));
        part->rows = layouts.back().rows();
        pictures.push_back(part);
      }
      part->key = hash.Finish();
    }
  }
  const auto rendered = Render(messages, tools, options);
  auto expanded = Expand(tokenizer, rendered.text, layouts, samples, limit,
                         rendered.content, rendered.stable);
  qwen::vision::Prompt out;
  out.tokens = std::move(expanded.tokens);
  out.stable_prefix_tokens = expanded.stable;
  const auto attach = [&](const auto& parts, const auto& ranges) {
    for (const auto& r : ranges)
      out.images.push_back(
          {{}, {r.begin, 1, r.end - r.begin}, {}, parts.at(r.part), r.source});
  };
  attach(pictures, expanded.pictures);
  attach(sounds, expanded.sounds);
  if (out.images.empty())
    return out;
  std::ranges::sort(out.images, {},
                    [](const auto& p) { return p.grid.offset; });
  crypto::Sha256Hasher prefix;
  for (auto& slot : out.images) {
    prefix.Update(slot.media->key);
    const std::array fields{slot.grid.offset, slot.grid.width, slot.source};
    prefix.Update(
        {reinterpret_cast<const std::uint8_t*>(fields.data()), sizeof(fields)});
    slot.prefix_identity = prefix.Digest();
  }
  const auto digest = prefix.Finish();
  out.cache_identity.assign(digest.begin(), digest.end());
  const auto& last = out.images.back().grid;
  out.rope.SetCanvas(expanded.positions.axes, last.offset + last.width + 1);
  out.rope.Validate(limit);
  return out;
}

}  // namespace superroc::models::minicpmo
