// Incremental snapshots (QwenGpuArena::SetIncrementalSnapshots) and restores
// that skip rows the arena still holds (SetRestoreSkip) must reproduce what a
// full snapshot reproduces, byte for byte: the restored attention rows and
// recurrent state, and the compact disk payload.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/models/qwen/support/synthetic_weights.hpp"
#include "tests/testing/test_common.hpp"

namespace {

using superroc::hip::QwenExecutionPolicy;
using superroc::hip::QwenGpuArena;
using superroc::hip::QwenGpuSnapshot;
using superroc::hip::QwenKvCacheStorage;

constexpr std::uint32_t kContext = 64;

void Expect(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error(std::string(message));
}

QwenExecutionPolicy PolicyFor(QwenKvCacheStorage storage) {
  auto policy = QwenExecutionPolicy::Production();
  policy.kv_cache_storage = storage;
  return policy;
}

// The live attention planes of one arena: main rows, then int8 scales.
struct LivePlanes {
  void* rows{nullptr};
  std::size_t row_bytes{0};
  void* scales{nullptr};
  std::size_t scale_bytes{0};
};

LivePlanes PlanesOf(const QwenGpuArena& arena, QwenKvCacheStorage storage) {
  const auto& config = arena.Config();
  const std::size_t elements = 2U * config.FullAttentionLayerCount() *
                               kContext * config.num_key_value_heads *
                               config.head_dim;
  switch (storage) {
    case QwenKvCacheStorage::kFp32:
      return {arena.d_kv_cache, elements * sizeof(float), nullptr, 0};
    case QwenKvCacheStorage::kFp16:
      return {arena.d_attention_kv_f16, elements * sizeof(std::uint16_t),
              nullptr, 0};
    case QwenKvCacheStorage::kInt8:
      return {arena.d_attention_kv_i8, elements, arena.d_attention_kv_scale,
              elements / 32 * sizeof(std::uint16_t)};
  }
  return {};
}

// Bytes per position of one plane row and the rows of one plane, as the
// arena lays them out (f32 head-major, f16 / int8 token-major).
struct RowLayout {
  std::size_t rows;
  std::size_t bytes_per_position;
};

RowLayout MainLayout(const QwenGpuArena& arena, QwenKvCacheStorage storage) {
  const auto& config = arena.Config();
  const std::size_t width =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  if (storage == QwenKvCacheStorage::kFp32)
    return {static_cast<std::size_t>(config.FullAttentionLayerCount()) *
                config.num_key_value_heads,
            config.head_dim * sizeof(float)};
  return {config.FullAttentionLayerCount(),
          width * (storage == QwenKvCacheStorage::kFp16 ? 2U : 1U)};
}

RowLayout ScaleLayout(const QwenGpuArena& arena) {
  const auto& config = arena.Config();
  return {config.FullAttentionLayerCount(),
          static_cast<std::size_t>(config.num_key_value_heads) *
              config.head_dim / 32 * sizeof(std::uint16_t)};
}

// Writes `seed`-derived bytes into positions [from, to) of every row of both
// planes, on the host image `image` of a plane set laid out per `layout`.
void Stamp(std::vector<std::uint8_t>& image, const RowLayout& layout,
           std::uint32_t from, std::uint32_t to, std::uint8_t seed) {
  const std::size_t pitch = kContext * layout.bytes_per_position;
  for (std::size_t plane = 0; plane < 2; ++plane)
    for (std::size_t row = 0; row < layout.rows; ++row)
      for (std::size_t position = from; position < to; ++position)
        for (std::size_t b = 0; b < layout.bytes_per_position; ++b)
          image[plane * layout.rows * pitch + row * pitch +
                position * layout.bytes_per_position + b] =
              static_cast<std::uint8_t>(seed + 7U * row + 13U * position + b +
                                        101U * plane);
}

struct HostImage {
  std::vector<std::uint8_t> rows;
  std::vector<std::uint8_t> scales;
};

void Upload(const HostImage& image, const LivePlanes& planes) {
  HIP_CHECK(hipMemcpy(planes.rows, image.rows.data(), image.rows.size(),
                      hipMemcpyHostToDevice));
  if (planes.scales != nullptr)
    HIP_CHECK(hipMemcpy(planes.scales, image.scales.data(), image.scales.size(),
                        hipMemcpyHostToDevice));
  HIP_CHECK(hipDeviceSynchronize());
}

HostImage Download(const LivePlanes& planes) {
  HostImage image{std::vector<std::uint8_t>(planes.row_bytes),
                  std::vector<std::uint8_t>(planes.scale_bytes)};
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(image.rows.data(), planes.rows, planes.row_bytes,
                      hipMemcpyDeviceToHost));
  if (planes.scales != nullptr)
    HIP_CHECK(hipMemcpy(image.scales.data(), planes.scales, planes.scale_bytes,
                        hipMemcpyDeviceToHost));
  return image;
}

// Positions [0, valid) of every row of both planes are equal.
bool SamePrefix(const std::vector<std::uint8_t>& left,
                const std::vector<std::uint8_t>& right, const RowLayout& layout,
                std::uint32_t valid) {
  const std::size_t pitch = kContext * layout.bytes_per_position;
  for (std::size_t plane = 0; plane < 2; ++plane)
    for (std::size_t row = 0; row < layout.rows; ++row) {
      const std::size_t offset = plane * layout.rows * pitch + row * pitch;
      if (std::memcmp(left.data() + offset, right.data() + offset,
                      valid * layout.bytes_per_position) != 0)
        return false;
    }
  return true;
}

// Like SamePrefix, but a sliding-window layer compares only the positions
// its window can still read: [valid - window, valid). f32 head-major planes.
bool SameReadRows(const std::vector<std::uint8_t>& left,
                  const std::vector<std::uint8_t>& right,
                  const superroc::core::ModelConfig& config,
                  const RowLayout& layout, std::uint32_t valid) {
  const std::size_t pitch = kContext * layout.bytes_per_position;
  const std::size_t heads = config.num_key_value_heads;
  for (std::size_t plane = 0; plane < 2; ++plane)
    for (std::size_t row = 0; row < layout.rows; ++row) {
      const auto layer = static_cast<std::uint32_t>(row / heads);
      const std::uint32_t window = config.LayerSwaWindow(layer);
      const std::uint32_t from =
          window != 0 && valid > window ? valid - window : 0;
      const std::size_t offset = plane * layout.rows * pitch + row * pitch +
                                 from * layout.bytes_per_position;
      if (std::memcmp(left.data() + offset, right.data() + offset,
                      (valid - from) * layout.bytes_per_position) != 0)
        return false;
    }
  return true;
}

std::vector<std::pair<const void*, std::size_t>> Segments(
    const QwenGpuSnapshot& snapshot) {
  std::vector<std::pair<const void*, std::size_t>> segments;
  snapshot.AppendKvSegments(segments);
  return segments;
}

std::size_t SegmentBytes(const QwenGpuSnapshot& snapshot) {
  std::size_t bytes = 0;
  for (const auto& segment : Segments(snapshot))
    bytes += segment.second;
  return bytes;
}

/// Whether `later` names every segment of `earlier`, with the same bytes.
bool Shares(const QwenGpuSnapshot& later, const QwenGpuSnapshot& earlier) {
  const auto all = Segments(later);
  for (const auto& segment : Segments(earlier)) {
    if (std::find(all.begin(), all.end(), segment) == all.end())
      return false;
  }
  return true;
}

std::vector<std::uint8_t> Serialize(const QwenGpuSnapshot& snapshot) {
  std::vector<std::uint8_t> payload(snapshot.CompactPayloadBytes(), 0xA5);
  Expect(snapshot.SerializeCompact(payload) == payload.size(),
         "compact serializer byte count");
  return payload;
}

void SetRecurrent(QwenGpuArena& arena, float base) {
  const auto& config = arena.Config();
  const std::size_t conv = static_cast<std::size_t>(config.SsmLayerCount()) *
                           config.SsmQkvSize() * config.ssm_conv_kernel;
  std::vector<float> values(conv);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = base + static_cast<float>(i) * 0.5F;
  if (conv != 0)
    HIP_CHECK(hipMemcpy(arena.d_ssm_conv_state, values.data(),
                        values.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipDeviceSynchronize());
}

std::vector<float> Recurrent(const QwenGpuArena& arena) {
  const auto& config = arena.Config();
  const std::size_t conv = static_cast<std::size_t>(config.SsmLayerCount()) *
                           config.SsmQkvSize() * config.ssm_conv_kernel;
  std::vector<float> values(conv);
  HIP_CHECK(hipDeviceSynchronize());
  if (conv != 0)
    HIP_CHECK(hipMemcpy(values.data(), arena.d_ssm_conv_state,
                        values.size() * sizeof(float), hipMemcpyDeviceToHost));
  return values;
}

void TestGlimmerSegments() {
  auto c = superroc::models::qwen::make_small_qwen_config();
  c.full_attention_interval = 1;
  c.attention_only = true;
  c.use_rope = {1, 0, 1, 0};
  c.swa_window = 8;
  const auto policy = PolicyFor(QwenKvCacheStorage::kFp32);
  QwenGpuArena live(c, kContext, policy);
  QwenGpuArena flat(c, kContext, policy);
  QwenGpuArena restored(c, kContext, policy);
  live.SetIncrementalSnapshots(true);
  flat.SetIncrementalSnapshots(false);
  restored.SetIncrementalSnapshots(false);
  const auto bytes = live.GetAttentionKvPlaneElements() * 2 * sizeof(float);
  HostImage image{std::vector<std::uint8_t>(bytes), {}};
  const auto load = [&](QwenGpuArena& a) {
    HIP_CHECK(hipStreamSynchronize(a.stream));
    Upload(image, {a.d_kv_cache, bytes, nullptr, 0});
  };
  const auto verify = [&](const QwenGpuSnapshot& snap,
                          const std::vector<std::uint8_t>& expected) {
    Expect(Serialize(snap) == expected, "Glimmer disk bytes");
    restored.RestoreSnapshot(snap);
    Expect(Serialize(*restored.SaveSnapshot(snap.ValidContext())) == expected,
           "Glimmer segmented restore");
    restored.RestoreCompactSnapshot(expected, snap.ValidContext());
    Expect(Serialize(*restored.SaveSnapshot(snap.ValidContext())) == expected,
           "Glimmer host restore");
  };
  std::unique_ptr<QwenGpuSnapshot> prev;
  std::unique_ptr<QwenGpuSnapshot> fork;
  std::vector<std::uint8_t> original;
  unsigned salt = 0;
  for (unsigned n : {5U, 17U, 31U, 31U, 23U, 50U}) {
    const unsigned begin = prev ? std::min(n, prev->ValidContext()) : 0;
    live.ClipSnapshotLineage(begin);
    ++salt;
    std::size_t off = 0;
    for (unsigned layer = 0; layer < c.num_layers; ++layer) {
      const auto rows = c.LayerKvRows(layer, kContext);
      const auto pitch = c.head_dim * sizeof(float);
      for (unsigned h = 0; h < c.num_key_value_heads; ++h) {
        for (unsigned r = rows == kContext ? begin : 0; r < rows; ++r) {
          for (unsigned half = 0; half < 2; ++half) {
            const auto pos = half * bytes / 2 + off + r * pitch;
            for (std::size_t i = 0; i < pitch; ++i)
              image.rows[pos + i] =
                  (salt + i + r + 7 * layer + h + 3 * half) % 57;
          }
        }
        off += rows * pitch;
      }
    }
    load(live);
    load(flat);
    auto next = live.SaveSnapshot(n);
    auto expected = Serialize(*flat.SaveSnapshot(n));
    verify(*next, expected);
    if (n == 17) {
      fork = std::move(next);
      original = expected;
      live.RestoreSnapshot(*fork);
      prev = live.SaveSnapshot(n);
    } else {
      prev = std::move(next);
    }
  }
  verify(*fork, original);
}

void TestLightLogits(const char* path) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  Expect(reader != nullptr, error);
  const auto model = superroc::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(reader)),
      &error);
  Expect(model != nullptr, error);
  using Token = superroc::tokenization::TokenId;
  using superroc::core::hip::StateMemory;
  // Use enough rows to return their allocation to the spare pool.
  constexpr std::uint32_t count = 1024;
  superroc::hip::QwenGpuExecutor live(model, count + kContext);
  superroc::hip::QwenGpuExecutor other(model, count + kContext);
  std::vector<Token> prompt(count);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = 1 + i % 8;
  (void)live.ForwardPromptBatch(prompt);
  (void)other.ForwardPromptBatch(prompt);
  const auto full = other.SaveSnapshot(count);
  auto prior = live.SaveSnapshot(count);
  const auto light = live.SaveSnapshot(count, true);
  Expect(light->KvSharedRows() == count && live.HoldsSnapshotRows(*prior),
         "the light copy follows the full copy");

  // Measure the fixed allocation separately, including pool rounding.
  auto& pool = StateMemory::Shared();
  pool.Refill(false);
  other.SaveSnapshot(count, true).reset();
  const auto fixed = pool.spare_bytes();
  pool.Refill(false);
  const auto rows = SegmentBytes(*prior);
  prior.reset();
  Expect(rows >= StateMemory::kMinBytes && pool.spare_bytes() == fixed + rows,
         "dropping the full copy returns all its rows to the pool");
  std::cout << "Full copy released " << pool.spare_bytes() - fixed
            << " row bytes while the light copy remained.\n";
  Expect(light->Resident() && live.HoldsSnapshotRows(*light) &&
             !other.HoldsSnapshotRows(*light) &&
             live.LightSnapshotPayloadBytes(count) == light->PayloadBytes() &&
             light->PayloadBytes() < full->PayloadBytes(),
         "only the capturing executor owns the light rows");
  const std::vector<Token> reply(40, prompt.back());
  (void)live.ForwardPromptBatch(reply, count);
  Expect(live.HoldsSnapshotRows(*light), "appending preserves prompt rows");
  live.RestoreSnapshot(*light);
  other.Reset();
  other.RestoreSnapshot(*full);
  const auto portable = live.SaveSnapshot(count);
  Expect(!portable->Resident() && portable->KvSharedRows() == 0 &&
             Serialize(*portable) == Serialize(*other.SaveSnapshot(count)),
         "restored rows, convolution and recurrent state must match");
  (void)live.ForwardToken(prompt.front(), count);
  (void)other.ForwardToken(prompt.front(), count);
  const auto actual = live.CopyLastLogits();
  const auto expected = other.CopyLastLogits();
  Expect(
      !actual.empty() && actual.size() == expected.size() &&
          std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0,
      "the next logits must match bit for bit");
  other.Reset();
  other.RestoreSnapshot(*portable);
  Expect(Serialize(*other.SaveSnapshot(count)) == Serialize(*full),
         "a full copy after a light one restores into another arena");

  const auto stale = live.SaveSnapshot(count + 1, true);
  live.Reset();
  const std::vector<Token> replacement(prompt.rbegin(), prompt.rend());
  (void)live.ForwardPromptBatch(replacement);
  Expect(!live.HoldsSnapshotRows(*stale), "reset drops the first prompt");
  const auto before = live.SaveSnapshot(count);
  bool refused = false;
  try {
    live.RestoreSnapshot(*stale);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Expect(refused && live.HoldsSnapshotRows(*before) &&
             Serialize(*live.SaveSnapshot(count)) == Serialize(*before),
         "a failed resident restore must leave the replacement prompt intact");
  std::cout << "Light restore, portable restore and next logits matched.\n";
}

void TestStorage(QwenKvCacheStorage storage) {
  const auto config = superroc::models::qwen::make_small_qwen_config();
  const auto policy = PolicyFor(storage);
  QwenGpuArena live(config, kContext, policy);
  QwenGpuArena reference(config, kContext, policy);
  QwenGpuArena target(config, kContext, policy);
  live.SetIncrementalSnapshots(true);
  reference.SetIncrementalSnapshots(false);
  // The checks write over the target's rows directly: it must copy them all.
  target.SetRestoreSkip(false);
  HIP_CHECK(hipStreamSynchronize(live.stream));
  const auto planes = PlanesOf(live, storage);
  const auto main = MainLayout(live, storage);
  const auto scale = ScaleLayout(live);
  HostImage image{std::vector<std::uint8_t>(planes.row_bytes),
                  std::vector<std::uint8_t>(planes.scale_bytes)};
  const auto stamp = [&](std::uint32_t from, std::uint32_t to,
                         std::uint8_t seed) {
    Stamp(image.rows, main, from, to, seed);
    if (planes.scales != nullptr)
      Stamp(image.scales, scale, from, to, seed + 3U);
  };
  // Capture and compare one position: the incremental snapshot restored into
  // a fresh arena and serialized must equal a full snapshot of the same rows.
  const auto check = [&](const QwenGpuSnapshot& snapshot, std::uint32_t valid,
                         float recurrent, std::string_view what) {
    Upload(image, PlanesOf(reference, storage));
    SetRecurrent(reference, recurrent);
    const auto full = reference.SaveSnapshot(valid);
    Expect(snapshot.PayloadBytes() == full->PayloadBytes(),
           std::string(what) + ": payload bytes must be the full size");
    const auto bytes = SegmentBytes(snapshot);
    Expect(bytes == SegmentBytes(*full) && bytes <= snapshot.PayloadBytes(),
           std::string(what) + ": the segments' bytes are not the rows'");
    Expect(Serialize(snapshot) == Serialize(*full),
           std::string(what) + ": compact payload differs from a full one");
    HostImage noise{std::vector<std::uint8_t>(planes.row_bytes, 0xEE),
                    std::vector<std::uint8_t>(planes.scale_bytes, 0xEE)};
    const auto target_planes = PlanesOf(target, storage);
    Upload(noise, target_planes);
    target.RestoreSnapshot(snapshot);
    const auto restored = Download(target_planes);
    Expect(SamePrefix(restored.rows, image.rows, main, valid),
           std::string(what) + ": restored rows differ");
    if (planes.scales != nullptr)
      Expect(SamePrefix(restored.scales, image.scales, scale, valid),
             std::string(what) + ": restored scales differ");
    Expect(Recurrent(target) == Recurrent(reference),
           std::string(what) + ": restored recurrent state differs");
  };

  // A full first snapshot, then two increments.
  stamp(0, kContext, 1);
  Upload(image, planes);
  SetRecurrent(live, 8.0F);
  const auto first = live.SaveSnapshot(8);
  check(*first, 8, 8.0F, "first snapshot");
  stamp(8, 20, 40);
  Upload(image, planes);
  SetRecurrent(live, 21.0F);
  const auto second = live.SaveSnapshot(20);
  Expect(first->KvSharedRows() == 0, "the first snapshot is full");
  Expect(second->KvSharedRows() == 8, "the increment copies rows 8..20");
  Expect(Shares(*second, *first) && !Shares(*first, *second),
         "the increment names the first snapshot's segment");
  check(*second, 20, 21.0F, "increment");
  stamp(20, 33, 70);
  Upload(image, planes);
  SetRecurrent(live, 34.0F);
  const auto third = live.SaveSnapshot(33);
  Expect(third->KvSharedRows() == 20, "the increment copies rows 20..33");
  check(*third, 33, 34.0F, "second increment");
  {
    QwenGpuArena source(config, kContext, policy);
    source.SetRestoreSkip(true);
    source.SetIncrementalSnapshots(true);
    HIP_CHECK(hipStreamSynchronize(source.stream));
    Upload(image, PlanesOf(source, storage));
    SetRecurrent(source, 34.0F);
    const auto prefix = source.SaveSnapshot(8);
    const auto light = source.SaveSnapshot(20, nullptr, nullptr, true);
    Expect(light->Resident() &&
               light->KvSharedRows() == prefix->ValidContext() &&
               SegmentBytes(*light) == 0 &&
               source.LightSnapshotPayloadBytes(20) == light->PayloadBytes(),
           "a light segment owns no rows or scales");
    bool refused = false;
    try {
      (void)Serialize(*light);
    } catch (const std::logic_error&) {
      refused = true;
    }
    Expect(refused, "resident rows cannot be serialized");
    const auto opening = source.SaveSnapshot(25, nullptr, nullptr, true);
    Expect(
        source.HoldsSnapshotRows(*opening) && source.HoldsSnapshotRows(*light),
        "capturing the reply opening must keep the earlier prompt boundary");
    source.RestoreSnapshot(*light);
    const auto full = source.SaveSnapshot(20);
    Expect(full->KvSharedRows() == prefix->ValidContext(),
           "the next full copy starts before the resident segment");
    check(*full, 20, 34.0F, "portable copy after resident rows");
    source.SetRestoreSkip(false);
    Expect(!source.LightSnapshotPayloadBytes(20), "row copying is required");
  }
  // The earlier snapshots still restore their own rows.
  check(*first, 8, 8.0F, "first snapshot after increments");

  // Rows past a lower position are rewritten: the next snapshot must copy
  // them again, not borrow the older rows. A clip inside the last segment
  // chains on the segment before it, so the clipped rows are not kept.
  live.ClipSnapshotLineage(25);
  stamp(25, 40, 120);
  Upload(image, planes);
  SetRecurrent(live, 41.0F);
  const auto clipped = live.SaveSnapshot(40);
  Expect(clipped->KvSharedRows() == 20,
         "a clip inside the last segment copies from that segment's start");
  check(*clipped, 40, 41.0F, "after a clip");

  // A snapshot at the lineage's own position shares its rows.
  SetRecurrent(live, 41.0F);
  const auto same = live.SaveSnapshot(40);
  Expect(same->KvSharedRows() == clipped->KvSharedRows(),
         "same position shares the segment");
  check(*same, 40, 41.0F, "same position");

  // A long chain of one-row increments: past the depth cap a snapshot is a
  // full copy again, and every one still restores its own rows.
  {
    QwenGpuArena chain(config, kContext, policy);
    chain.SetIncrementalSnapshots(true);
    Upload(image, PlanesOf(chain, storage));
    SetRecurrent(chain, 41.0F);
    std::vector<std::unique_ptr<QwenGpuSnapshot>> snapshots;
    bool restarted = false;
    for (std::uint32_t valid = 1; valid <= 40; ++valid) {
      snapshots.push_back(chain.SaveSnapshot(valid));
      if (valid > 1 && snapshots.back()->KvSharedRows() == 0)
        restarted = true;
    }
    Expect(restarted, "a chain past the depth cap starts a full copy");
    for (const std::uint32_t valid : {1U, 17U, 32U, 33U, 34U, 40U})
      check(*snapshots[valid - 1], valid, 41.0F, "long chain");
    // A snapshot one row past, a clip back, and a snapshot at the clip: the
    // segment past the clip serves none of its rows.
    const auto past = chain.SaveSnapshot(41);
    chain.ClipSnapshotLineage(40);
    const auto back = chain.SaveSnapshot(40);
    Expect(back->KvSharedRows() == snapshots[39]->KvSharedRows(),
           "a clip at a segment's end still shares that segment");
    check(*back, 40, 41.0F, "snapshot after a clip to an earlier end");
    check(*past, 41, 41.0F, "snapshot past the clip");
  }

  // Restore skip: an arena that holds the rows only restores the rest.
  live.SetRestoreSkip(true);
  Expect(live.HoldsSnapshotRows(*clipped), "lineage must hold its rows");
  Expect(live.HoldsSnapshotRows(*third) == false,
         "rows rewritten after a clip are not held");
  stamp(40, 50, 200);  // rows past the snapshot: never read after restore
  Upload(image, planes);
  live.RestoreSnapshot(*clipped);
  Expect(SamePrefix(Download(planes).rows, image.rows, main, 40),
         "a skipped restore must leave the held rows");
  {
    // Compare the recurrent state with a copying restore of the same
    // snapshot.
    QwenGpuArena copy(config, kContext, policy);
    copy.RestoreSnapshot(*clipped);
    Expect(Recurrent(live) == Recurrent(copy),
           "a skipped restore must restore the recurrent state");
  }
  // After rows below the snapshot change, the restore copies again.
  live.ClipSnapshotLineage(10);
  Expect(!live.HoldsSnapshotRows(*clipped),
         "a clip below the snapshot must end the skip");
  HostImage noise{std::vector<std::uint8_t>(planes.row_bytes, 0x33),
                  std::vector<std::uint8_t>(planes.scale_bytes, 0x33)};
  Upload(noise, planes);
  live.RestoreSnapshot(*clipped);
  Expect(SamePrefix(Download(planes).rows, image.rows, main, 40),
         "a copying restore after a clip must restore every row");
  // A reset drops the lineage.
  live.Reset();
  Expect(!live.HoldsSnapshotRows(*clipped), "a reset ends the lineage");
}

// The int8 scale layout needs a KV width that is a multiple of 32. f32 and
// f16 snapshots do not use it, so a narrower width must still snapshot.
void TestKvWidthNotMultipleOf32(QwenKvCacheStorage storage) {
  auto config = superroc::models::qwen::make_small_qwen_config();
  config.num_key_value_heads = 1;
  config.head_dim = 40;
  const auto policy = PolicyFor(storage);
  QwenGpuArena live(config, kContext, policy);
  QwenGpuArena target(config, kContext, policy);
  live.SetIncrementalSnapshots(true);
  HIP_CHECK(hipStreamSynchronize(live.stream));
  const auto planes = PlanesOf(live, storage);
  const auto main = MainLayout(live, storage);
  HostImage image{std::vector<std::uint8_t>(planes.row_bytes), {}};
  Stamp(image.rows, main, 0, kContext, 9);
  Upload(image, planes);
  SetRecurrent(live, 2.0F);
  const auto first = live.SaveSnapshot(8);
  const auto second = live.SaveSnapshot(20);
  Expect(first->KvSharedRows() == 0, "the first narrow KV snapshot is full");
  Expect(second->KvSharedRows() == 8, "narrow KV increment copies 8..20");
  target.RestoreSnapshot(*second);
  Expect(SamePrefix(Download(PlanesOf(target, storage)).rows, image.rows, main,
                    20),
         "narrow KV restore differs");
}

// Window-compact snapshots (SUPERROC_SNAPSHOT_SWA_COMPACT=1, f32 KV): an
// incremental one must restore exactly what a full compact one restores.
void TestCompact() {
  auto config = superroc::models::qwen::make_small_qwen_config();
  config.full_attention_interval = 1;
  config.use_rope = {1, 0, 1, 0};
  config.swa_window = 8;
  const auto storage = QwenKvCacheStorage::kFp32;
  const auto policy = PolicyFor(storage);
  QwenGpuArena live(config, kContext, policy);
  QwenGpuArena reference(config, kContext, policy);
  QwenGpuArena target(config, kContext, policy);
  QwenGpuArena expected(config, kContext, policy);
  live.SetIncrementalSnapshots(true);
  reference.SetIncrementalSnapshots(false);
  // The checks write over the target's rows directly: it must copy them all.
  target.SetRestoreSkip(false);
  HIP_CHECK(hipStreamSynchronize(live.stream));
  const auto planes = PlanesOf(live, storage);
  const auto main = MainLayout(live, storage);
  HostImage image{std::vector<std::uint8_t>(planes.row_bytes), {}};
  const auto check = [&](const QwenGpuSnapshot& snapshot, std::uint32_t valid,
                         float recurrent, std::string_view what) {
    Upload(image, PlanesOf(reference, storage));
    SetRecurrent(reference, recurrent);
    const auto full = reference.SaveSnapshot(valid);
    Expect(snapshot.PayloadBytes() == full->PayloadBytes(),
           std::string(what) + ": payload bytes must be the full size");
    const auto bytes = SegmentBytes(snapshot);
    Expect(bytes == SegmentBytes(*full) && bytes <= snapshot.PayloadBytes(),
           std::string(what) + ": the segments' bytes are not the rows'");
    HostImage noise{std::vector<std::uint8_t>(planes.row_bytes, 0xEE), {}};
    Upload(noise, PlanesOf(target, storage));
    Upload(noise, PlanesOf(expected, storage));
    target.RestoreSnapshot(snapshot);
    expected.RestoreSnapshot(*full);
    Expect(SamePrefix(Download(PlanesOf(target, storage)).rows,
                      Download(PlanesOf(expected, storage)).rows, main, valid),
           std::string(what) + ": restore differs from a full compact one");
    Expect(Recurrent(target) == Recurrent(expected),
           std::string(what) + ": recurrent state differs");
  };
  const auto stamp = [&](std::uint32_t from, std::uint32_t to,
                         std::uint8_t seed) {
    Stamp(image.rows, main, from, to, seed);
    Upload(image, planes);
  };
  stamp(0, kContext, 5);
  SetRecurrent(live, 3.0F);
  const auto first = live.SaveSnapshot(12);
  check(*first, 12, 3.0F, "compact first");
  stamp(12, 30, 50);
  SetRecurrent(live, 4.0F);
  const auto second = live.SaveSnapshot(30);
  Expect(second->KvSharedRows() == 12, "compact increment copies 12..30");
  check(*second, 30, 4.0F, "compact increment");
  live.ClipSnapshotLineage(20);
  stamp(20, 41, 90);
  SetRecurrent(live, 5.0F);
  const auto third = live.SaveSnapshot(41);
  Expect(third->KvSharedRows() == 12,
         "compact clip inside the last segment copies from its start");
  check(*third, 41, 5.0F, "compact after a clip");
  check(*first, 12, 3.0F, "compact first after increments");
  // A skipped restore leaves the full layers and restores the windows the
  // way a copying restore does.
  live.SetRestoreSkip(true);
  Expect(live.HoldsSnapshotRows(*third), "compact lineage holds its rows");
  stamp(41, 50, 130);
  live.RestoreSnapshot(*third);
  HostImage noise{std::vector<std::uint8_t>(planes.row_bytes, 0x44), {}};
  Upload(noise, PlanesOf(expected, storage));
  Upload(image, PlanesOf(reference, storage));
  SetRecurrent(reference, 5.0F);
  expected.RestoreSnapshot(*reference.SaveSnapshot(41));
  Expect(SameReadRows(Download(planes).rows,
                      Download(PlanesOf(expected, storage)).rows, config, main,
                      41),
         "compact skipped restore differs from a copying one");
  Expect(Recurrent(live) == Recurrent(expected),
         "compact skipped restore recurrent state differs");
  // A state a few rows past the snapshot, as after a saved prompt end, holds
  // the snapshot's windows as well.
  SetRecurrent(live, 5.5F);
  stamp(41, 46, 140);
  const auto tail = live.SaveSnapshot(46);
  Expect(tail->KvSharedRows() == 41, "compact tail chains on the snapshot");
  Expect(live.HoldsSnapshotRows(*third), "the tail's state holds the snapshot");
  live.RestoreSnapshot(*third);
  Expect(SameReadRows(Download(planes).rows,
                      Download(PlanesOf(expected, storage)).rows, config, main,
                      41),
         "a restore from a few rows further differs from a copying one");
  Expect(Recurrent(live) == Recurrent(expected),
         "a restore from a few rows further: recurrent state differs");

  // A copying restore of a later snapshot clears the window rows below its
  // own windows. A held restore of an earlier snapshot on that state must
  // still copy the earlier snapshot's windows.
  {
    QwenGpuArena source(config, kContext, policy);
    QwenGpuArena other(config, kContext, policy);
    source.SetIncrementalSnapshots(true);
    other.SetIncrementalSnapshots(true);
    other.SetRestoreSkip(true);
    const auto source_planes = PlanesOf(source, storage);
    const auto other_planes = PlanesOf(other, storage);
    stamp(0, kContext, 160);
    Upload(image, source_planes);
    SetRecurrent(source, 6.0F);
    const auto early = source.SaveSnapshot(12);
    stamp(12, 40, 190);
    Upload(image, source_planes);
    SetRecurrent(source, 7.0F);
    const auto late = source.SaveSnapshot(40);
    Expect(late->KvSharedRows() == 12, "compact later snapshot chains");
    HostImage noise{std::vector<std::uint8_t>(planes.row_bytes, 0x55), {}};
    Upload(noise, other_planes);
    other.RestoreSnapshot(*late);
    Expect(other.HoldsSnapshotRows(*early),
           "a restored later snapshot holds the earlier one's full rows");
    other.RestoreSnapshot(*early);
    Upload(noise, PlanesOf(expected, storage));
    expected.RestoreSnapshot(*early);
    Expect(SameReadRows(Download(other_planes).rows,
                        Download(PlanesOf(expected, storage)).rows, config,
                        main, 12),
           "held restore of an earlier snapshot lost its window rows");
    Expect(Recurrent(other) == Recurrent(expected),
           "held restore of an earlier snapshot recurrent state differs");
    // Back to the later snapshot: its full rows past the earlier one are
    // not held, so it copies again.
    Expect(!other.HoldsSnapshotRows(*late),
           "the earlier snapshot's state does not hold the later one");
    other.RestoreSnapshot(*late);
    Upload(noise, PlanesOf(expected, storage));
    expected.RestoreSnapshot(*late);
    Expect(SameReadRows(Download(other_planes).rows,
                        Download(PlanesOf(expected, storage)).rows, config,
                        main, 40),
           "restore of the later snapshot after the earlier one differs");
  }
}

// The window-compact disk payload: serializing a compact snapshot (packed
// or chained) must produce the full compact layout with the kept rows in
// place and the dropped rows zero, and restoring from that payload must
// match restoring the snapshot itself.
void TestCompactSerialize() {
  auto config = superroc::models::qwen::make_small_qwen_config();
  config.full_attention_interval = 1;
  config.use_rope = {1, 0, 1, 0};
  config.swa_window = 8;
  const auto storage = QwenKvCacheStorage::kFp32;
  const auto policy = PolicyFor(storage);
  constexpr std::uint32_t kValid = 30;  // past the window, so rows drop
  QwenGpuArena live(config, kContext, policy);
  QwenGpuArena chained(config, kContext, policy);
  QwenGpuArena reference(config, kContext, policy);
  QwenGpuArena target(config, kContext, policy);
  chained.SetIncrementalSnapshots(true);
  HIP_CHECK(hipStreamSynchronize(live.stream));
  const auto planes = PlanesOf(live, storage);
  const auto main = MainLayout(live, storage);
  HostImage image{std::vector<std::uint8_t>(planes.row_bytes), {}};
  Stamp(image.rows, main, 0, kContext, 5);
  Upload(image, planes);
  Upload(image, PlanesOf(chained, storage));
  SetRecurrent(live, 3.0F);
  SetRecurrent(chained, 3.0F);
  const auto packed = live.SaveSnapshot(kValid);
  const auto windowed = chained.SaveSnapshot(kValid);
  const auto payload = Serialize(*packed);
  // Both compact layouts describe the same rows: identical payloads, twice
  // in a row (the 0xA5 fill catches any byte the serializer leaves stale).
  {
    std::vector<std::uint8_t> again(payload.size(), 0xA5);
    Expect(packed->SerializeCompact(again) == again.size(),
           "second serialization byte count");
    Expect(again == payload, "serializing twice differs");
  }
  Expect(Serialize(*windowed) == payload,
         "chained and packed compact payloads differ");
  // Payload layout: an 80-byte header, then the K plane (one block of
  // kv-head rows per layer), then the V plane; a layer's block is its rows
  // of kValid positions.
  constexpr std::size_t kHeaderBytes = 80;
  const std::size_t bpp = config.head_dim * sizeof(float);
  const std::size_t kv_heads = config.num_key_value_heads;
  const std::size_t layer_bytes =
      static_cast<std::size_t>(kValid) * kv_heads * bpp;
  const std::size_t plane_stride =
      config.FullAttentionLayerCount() * layer_bytes;
  const std::size_t image_row_pitch = kContext * bpp;
  for (std::size_t plane = 0; plane < 2; ++plane)
    for (std::uint32_t layer = 0; layer < config.FullAttentionLayerCount();
         ++layer) {
      const std::uint32_t window = config.LayerSwaWindow(layer);
      const std::uint32_t kept =
          window == 0 || kValid <= window ? kValid : window;
      for (std::size_t head = 0; head < kv_heads; ++head) {
        const std::size_t base = plane * plane_stride +
                                 static_cast<std::size_t>(layer) * layer_bytes +
                                 head * kValid * bpp;
        const std::size_t dropped =
            static_cast<std::size_t>(kValid - kept) * bpp;
        for (std::size_t b = 0; b < dropped; ++b)
          Expect(payload[kHeaderBytes + base + b] == 0,
                 "a dropped compact row is not zero");
        const std::size_t image_base =
            plane * main.rows * image_row_pitch +
            (static_cast<std::size_t>(layer) * kv_heads + head) *
                image_row_pitch +
            static_cast<std::size_t>(kValid - kept) * bpp;
        Expect(std::memcmp(payload.data() + kHeaderBytes + base + dropped,
                           image.rows.data() + image_base, kept * bpp) == 0,
               "kept compact rows differ from the live rows");
      }
    }
  // Restoring from the payload must match restoring the snapshot itself:
  // full layers row for row, window layers over their readable rows.
  reference.RestoreSnapshot(*packed);
  target.RestoreCompactSnapshot(payload, kValid);
  Expect(SamePrefix(Download(PlanesOf(target, storage)).rows,
                    Download(PlanesOf(reference, storage)).rows, main, kValid),
         "compact payload restore differs from the snapshot restore");
  Expect(Recurrent(target) == Recurrent(reference),
         "compact payload restore recurrent state differs");
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  // The window-compact switch is read once per process.
  const bool compact = argc > 1 && std::string_view(argv[1]) == "compact";
  const bool serialize = argc > 2 && std::string_view(argv[2]) == "serialize";
  if (compact)
    setenv("SUPERROC_SNAPSHOT_SWA_COMPACT", "1", 1);
  const int device_status = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "Qwen incremental snapshot test");
  if (device_status != 0)
    return device_status;
  if (compact) {
    if (serialize)
      TestCompactSerialize();
    else
      TestCompact();
  } else {
    if (argc == 3 && std::string_view(argv[1]) == "--model")
      TestLightLogits(argv[2]);
    TestGlimmerSegments();
    for (const auto storage :
         {QwenKvCacheStorage::kFp32, QwenKvCacheStorage::kFp16,
          QwenKvCacheStorage::kInt8})
      TestStorage(storage);
    for (const auto storage :
         {QwenKvCacheStorage::kFp32, QwenKvCacheStorage::kFp16})
      TestKvWidthNotMultipleOf32(storage);
  }
  std::cout << "Qwen incremental snapshot tests passed"
            << (compact ? " (window-compact)" : "") << ".\n";
#else
  (void)argc;
  (void)argv;
#endif
  return 0;
}
