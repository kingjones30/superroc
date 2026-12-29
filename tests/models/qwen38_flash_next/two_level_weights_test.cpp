// Two levels of experts: the per-block check binds one block's split stacks
// from the reader alone, with no model config. A small GGUF with 2 blocks and
// 8 experts is built in memory; the good file binds, and eleven broken files
// are each refused with a message naming blk.0. Copied from
// iq4xs_bind_test.cpp for its 3-D TensorSpec support.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace qfn = superroc::models::qwen38_flash_next;
namespace core = superroc::core;

namespace {

using Metadata = std::map<
    std::string,
    std::variant<std::uint32_t, float, std::string, std::vector<std::uint64_t>,
                 std::vector<std::int64_t>, std::vector<double>>>;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

struct TensorSpec {
  std::string name;
  core::GgmlType type;
  std::uint64_t cols;
  std::uint64_t rows;
  // 1-D tensors (the place map) set experts to 0 and carry cols elements.
  std::uint64_t experts{1};
  // Explicit payload for the place map; every other tensor gets random
  // bytes, so a byte moved to the wrong stack is caught by the reader.
  std::vector<std::int32_t> place;
};

std::size_t EncodedRowBytes(const TensorSpec& spec) {
  if (spec.type == core::GgmlType::kI32) {
    return static_cast<std::size_t>(spec.cols) * sizeof(std::int32_t);
  }
  qfn::TensorRef ref;
  ref.type = spec.type;
  ref.cols = spec.cols;
  ref.rows = spec.rows;
  return ref.RowBytes();
}

// GGUF v3 header with `fields` as metadata and one tensor-info entry per
// spec. Non-place payloads are random bytes from a fixed seed.
std::vector<std::uint8_t> BuildGguf(const Metadata& fields,
                                    const std::vector<TensorSpec>& tensors) {
  std::mt19937_64 rng(0x2E4C534BL);
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(static_cast<std::uint64_t>(value.size()));
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(tensors.size()));
  pod(static_cast<std::uint64_t>(fields.size()));
  for (const auto& [key, value] : fields) {
    text(key);
    std::visit(
        [&](const auto& item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::uint32_t>) {
            pod(std::uint32_t{4});
            pod(item);
          } else if constexpr (std::is_same_v<T, float>) {
            pod(std::uint32_t{6});
            pod(item);
          } else if constexpr (std::is_same_v<T, std::string>) {
            pod(std::uint32_t{8});
            text(item);
          } else {
            pod(std::uint32_t{9});
            using E = typename T::value_type;
            pod(std::uint32_t{std::is_same_v<E, std::uint64_t>  ? 10U
                              : std::is_same_v<E, std::int64_t> ? 11U
                                                                : 12U});
            pod(static_cast<std::uint64_t>(item.size()));
            for (const auto entry : item) {
              pod(entry);
            }
          }
        },
        value);
  }
  std::uint64_t offset = 0;
  std::vector<std::size_t> sizes;
  sizes.reserve(tensors.size());
  for (const auto& spec : tensors) {
    text(spec.name);
    std::size_t size = 0;
    if (spec.experts == 0) {
      pod(std::uint32_t{1});
      pod(spec.cols);
      size = EncodedRowBytes(spec);
    } else if (spec.experts == 1) {
      pod(std::uint32_t{2});
      pod(spec.cols);
      pod(spec.rows);
      size = EncodedRowBytes(spec) * spec.rows;
    } else {
      pod(std::uint32_t{3});
      pod(spec.cols);
      pod(spec.rows);
      pod(spec.experts);
      size = EncodedRowBytes(spec) * spec.rows * spec.experts;
    }
    pod(static_cast<std::uint32_t>(spec.type));
    pod(offset);
    sizes.push_back(size);
    offset = (offset + size + 31) / 32 * 32;
  }
  // The tensor payload starts at the next 32-byte boundary of the image.
  bytes.resize((bytes.size() + 31) / 32 * 32);
  const std::size_t base = bytes.size();
  bytes.resize(base + offset);
  std::size_t at = base;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& spec = tensors[i];
    if (!spec.place.empty()) {
      Require(spec.place.size() * sizeof(std::int32_t) == sizes[i],
              "place payload does not fit " + spec.name);
      std::memcpy(bytes.data() + at, spec.place.data(), sizes[i]);
    } else {
      for (std::size_t b = 0; b < sizes[i]; ++b) {
        bytes[at + b] = static_cast<std::uint8_t>(rng());
      }
    }
    at += (sizes[i] + 31) / 32 * 32;
  }
  return bytes;
}

constexpr std::uint64_t kHidden = 64;
constexpr std::uint64_t kExpertFf = 64;
constexpr std::uint64_t kExperts = 8;
constexpr auto kFast = core::GgmlType::kQ4_0_ROCMFP4_FAST;
constexpr auto kFp5 = core::GgmlType::kQ5_0_ROCMFP5;

struct Bound {
  std::string error;
  std::optional<qfn::TwoLevelStacks> stacks;
};

// Binds block 0 of the image with the per-block check alone: no metadata,
// no config, only the reader and the block geometry.
Bound BindBlock(const std::vector<TensorSpec>& tensors) {
  auto bytes = BuildGguf({}, tensors);
  std::string open_error;
  const auto reader =
      core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &open_error);
  Require(reader != nullptr, "GGUF image rejected: " + open_error);
  Bound out;
  out.stacks = qfn::BindTwoLevelBlock(*reader, 0, kHidden, kExpertFf, kExperts,
                                      &out.error);
  return out;
}

// Both blocks are split (high experts 0-4, low experts 5-7); the check only
// reads block 0, so block 1 proves a second block binds the same way.
std::vector<TensorSpec> GoodTensors() {
  std::vector<TensorSpec> t;
  for (std::uint32_t il = 0; il < 2; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    t.push_back({p + "ffn_gate_exps.weight", kFp5, kHidden, kExpertFf, 5});
    t.push_back({p + "ffn_up_exps.weight", kFp5, kHidden, kExpertFf, 5});
    t.push_back({p + "ffn_down_exps.weight", kFp5, kExpertFf, kHidden, 5});
    t.push_back({p + "ffn_gate_exps_low.weight", kFast, kHidden, kExpertFf, 3});
    t.push_back({p + "ffn_up_exps_low.weight", kFast, kHidden, kExpertFf, 3});
    t.push_back({p + "ffn_down_exps_low.weight", kFast, kExpertFf, kHidden, 3});
    TensorSpec place{p + "ffn_exps_place.weight", core::GgmlType::kI32,
                     kExperts, 1, 0};
    place.place = {0, 1, 2, 3, 4, -1, -2, -3};
    t.push_back(place);
  }
  return t;
}

void CheckGoodFile() {
  const auto bound = BindBlock(GoodTensors());
  Require(bound.stacks.has_value(), "two-level file refused: " + bound.error);
  const auto& s = *bound.stacks;
  Require(s.gate.type == kFp5 && s.gate.experts == 5,
          "block 0 high gate stack has the wrong shape or type");
  Require(s.up.experts == 5 && s.down.experts == 5,
          "block 0 high stacks disagree");
  Require(s.gate_low.type == kFast && s.gate_low.experts == 3,
          "block 0 low gate stack has the wrong shape or type");
  Require(s.up_low.experts == 3 && s.down_low.experts == 3,
          "block 0 low stacks disagree");
  Require(!s.place.empty() && s.place.cols == kExperts &&
              s.place.type == core::GgmlType::kI32,
          "block 0 place tensor has the wrong shape or type");
  const auto* place = static_cast<const std::int32_t*>(s.place.data);
  const std::vector<std::int32_t> want = {0, 1, 2, 3, 4, -1, -2, -3};
  for (std::size_t e = 0; e < want.size(); ++e) {
    Require(place[e] == want[e], "block 0 place entry is wrong");
  }
}

// Each broken file is refused with a message that names its block.
void CheckBroken(const std::string& name, std::vector<TensorSpec> tensors,
                 const std::string& block) {
  const auto bound = BindBlock(tensors);
  Require(!bound.stacks.has_value(), name + " bound successfully");
  Require(bound.error.find(block) != std::string::npos,
          name + " refusal misses " + block + ": " + bound.error);
  std::cout << name << " refused: " << bound.error << "\n";
}

std::vector<TensorSpec> WithPlace(std::vector<std::int32_t> values,
                                  std::uint64_t cols = kExperts,
                                  core::GgmlType type = core::GgmlType::kI32) {
  auto t = GoodTensors();
  for (auto& spec : t) {
    if (spec.name == "blk.0.ffn_exps_place.weight") {
      spec.cols = cols;
      spec.type = type;
      spec.place = std::move(values);
    }
  }
  return t;
}

void CheckBrokenFiles() {
  CheckBroken("place too short", WithPlace({0, 1, 2, 3, 4, -1, -2}, 7),
              "blk.0");
  CheckBroken("place used twice", WithPlace({0, 1, 2, 3, 4, -1, -2, -2}),
              "blk.0");
  CheckBroken("place out of range", WithPlace({0, 1, 2, 3, 5, -1, -2, -3}),
              "blk.0");
  {
    auto t = GoodTensors();
    for (auto& spec : t) {
      if (spec.name == "blk.0.ffn_gate_exps.weight" ||
          spec.name == "blk.0.ffn_up_exps.weight" ||
          spec.name == "blk.0.ffn_down_exps.weight") {
        spec.experts = 4;
      }
    }
    CheckBroken("H + L wrong", t, "blk.0");
  }
  {
    auto t = GoodTensors();
    for (auto& spec : t) {
      if (spec.name == "blk.0.ffn_up_exps.weight") {
        spec.experts = 4;
      }
    }
    CheckBroken("different H in up", t, "blk.0");
  }
  {
    auto t = GoodTensors();
    std::vector<TensorSpec> kept;
    for (const auto& spec : t) {
      if (spec.name != "blk.0.ffn_gate_exps_low.weight") {
        kept.push_back(spec);
      }
    }
    CheckBroken("low stack missing", kept, "blk.0");
  }
  {
    auto t = GoodTensors();
    for (auto& spec : t) {
      if (spec.name == "blk.0.ffn_gate_exps_low.weight" ||
          spec.name == "blk.0.ffn_up_exps_low.weight" ||
          spec.name == "blk.0.ffn_down_exps_low.weight") {
        spec.type = kFp5;
      }
    }
    CheckBroken("low stack of type 141", t, "blk.0");
  }
  {
    auto t = GoodTensors();
    for (auto& spec : t) {
      if (spec.name == "blk.0.ffn_gate_exps.weight" ||
          spec.name == "blk.0.ffn_up_exps.weight" ||
          spec.name == "blk.0.ffn_down_exps.weight") {
        spec.type = core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2;
      }
    }
    CheckBroken("high stack of type 131", t, "blk.0");
  }
  CheckBroken(
      "place of type F32",
      WithPlace({0, 1, 2, 3, 4, -1, -2, -3}, kExperts, core::GgmlType::kF32),
      "blk.0");
  {
    auto t = GoodTensors();
    std::vector<TensorSpec> kept;
    for (const auto& spec : t) {
      if (spec.name != "blk.0.ffn_gate_exps_low.weight" &&
          spec.name != "blk.0.ffn_up_exps_low.weight" &&
          spec.name != "blk.0.ffn_down_exps_low.weight") {
        kept.push_back(spec);
      }
    }
    CheckBroken("place tensor without low stacks", kept, "blk.0");
  }
  // In range and used exactly once, but the high experts do not come first.
  CheckBroken("order not high-first", WithPlace({1, 0, 2, 3, 4, -1, -2, -3}),
              "blk.0");
}

}  // namespace

int main() {
  CheckGoodFile();
  CheckBrokenFiles();
  std::cout << "Two-level weights checks passed.\n";
  return 0;
}
