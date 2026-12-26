#ifndef SUPERROC_MODELS_QWEN_HIP_DETAIL_INT4_ROUTE_FILE_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DETAIL_INT4_ROUTE_FILE_HPP_
#include <sys/types.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// The int4 prefill route weights file (SUPERROC_INT4_WEIGHTS): its layout and
// the reader of its tables. Host code only, so the checks run in the CPU tests.
namespace superroc::hip::detail {
// The tensors of a layer the route can hold, and the input set each reads: set
// 0 is the FFN input, set 1 the attention input.
enum Int4Tensor : std::uint32_t {
  kInt4FfnGate = 0,
  kInt4FfnUp = 1,
  kInt4AttnQkv = 2,
  kInt4AttnGate = 3,
  kInt4AttnQ = 4,
  kInt4TensorKinds = 5
};
constexpr std::uint32_t kInt4Sets = 2;
constexpr std::uint32_t Int4SetOf(std::uint32_t tensor) {
  return tensor >= kInt4AttnQkv ? 1U : 0U;
}
inline const char* Int4TensorName(std::uint32_t tensor) {
  constexpr const char* kNames[kInt4TensorKinds] = {
      "ffn_gate", "ffn_up", "attn_qkv", "attn_gate", "attn_q"};
  return kNames[tensor];
}

// The Flash-Next tensors of a layer the route can hold. Names are the GGUF
// families the Flash-Next executor registers; `attn_qkv` is the attention
// stack, `ssm_qkv`/`ssm_gate` the linear layers' projections, `*_shexp` the
// shared expert and `*_exps` the routed experts. Sets match the qwen ones:
// set 0 is the FFN input, set 1 the mixer input.
enum FnInt4Tensor : std::uint32_t {
  kFnInt4SsmQkv = 0,
  kFnInt4SsmGate = 1,
  kFnInt4AttnQkv = 2,
  kFnInt4ShexpGate = 3,
  kFnInt4ShexpUp = 4,
  kFnInt4GateExps = 5,
  kFnInt4UpExps = 6,
  kFnInt4TensorKinds = 7
};
constexpr std::uint32_t FnInt4SetOf(std::uint32_t tensor) {
  return tensor >= kFnInt4ShexpGate ? 0U : 1U;
}
inline const char* FnInt4TensorName(std::uint32_t tensor) {
  constexpr const char* kNames[kFnInt4TensorKinds] = {
      "ssm_qkv",      "ssm_gate",      "attn_qkv",   "ffn_gate_shexp",
      "ffn_up_shexp", "ffn_gate_exps", "ffn_up_exps"};
  return kNames[tensor];
}

// A route weights file.
// After the header: layers * kInt4TensorKinds uint64 offsets (0 for a tensor
// not in the file); kInt4Sets * layers * columns float32 input scales; per
// tensor its packed weights, then one float32 step per row. Tensors follow
// the tables and each other with no gap.
// each other. `reserved` names the kind table the offsets column holds:
// 0 = the qwen tensors above (kInt4TensorKinds), 1 = the Flash-Next
// tensors (kFnInt4TensorKinds).
struct Int4WeightsHeader {
  char magic[4] = {0, 0, 0, 0};
  std::uint32_t layers = 0;
  std::uint32_t columns = 0;
  std::uint32_t fine_columns = 0;
  float clip = 0.F;
  std::uint32_t reserved = 0;
};

// The tables at the head of a route weights file.
struct Int4RouteTables {
  Int4WeightsHeader head;
  std::vector<std::uint64_t> weights_offset;  // layers * kinds
  std::vector<float> sigma;                   // kInt4Sets * layers * columns
  // The kind table the head names: kInt4TensorKinds or kFnInt4TensorKinds.
  std::uint32_t kinds = kInt4TensorKinds;
  std::uint64_t file_bytes = 0;
};

// The most the header and the two tables may take.
constexpr std::uint64_t kInt4MaxTablesBytes = std::uint64_t{1} << 30;

// Reads and checks the tables of a route weights file. The file comes with a
// model download: nothing is sized from its header before the header's tables
// are known to fit in the file, every input scale is a finite, non-negative
// number (the plan sorts and groups columns by them), and every tensor starts
// after the tables and inside the file. Returns nullptr when the tables are
// good, else what is wrong with the file.
inline const char* ReadInt4RouteTables(std::FILE* file, Int4RouteTables& out) {
  Int4WeightsHeader& head = out.head;
  if (file == nullptr || fseeko(file, 0, SEEK_SET) != 0 ||
      std::fread(&head, sizeof(head), 1, file) != 1 ||
      std::memcmp(head.magic, "A4W3", 4) != 0 || head.layers == 0 ||
      head.columns == 0 || head.columns > 65536 ||
      head.fine_columns > head.columns || !std::isfinite(head.clip) ||
      head.clip <= 0.F || head.reserved > 1) {
    return "SUPERROC_INT4_WEIGHTS is not a route weights file";
  }
  // `reserved` names the kind table: 0 = the qwen tensors, 1 = the
  // Flash-Next ones (one offsets column per kind in that table).
  const std::uint32_t kinds =
      head.reserved == 1 ? static_cast<std::uint32_t>(kFnInt4TensorKinds)
                         : static_cast<std::uint32_t>(kInt4TensorKinds);
  const std::uint64_t offsets_bytes = std::uint64_t{head.layers} * kinds * 8;
  const std::uint64_t sigma_bytes =
      std::uint64_t{kInt4Sets} * head.layers * head.columns * sizeof(float);
  const std::uint64_t tables_end = sizeof(head) + offsets_bytes + sigma_bytes;
  // The tables of a real model are a few megabytes; a header that asks for
  // more than this is not one, however large the file is.
  if (tables_end > kInt4MaxTablesBytes) {
    return "SUPERROC_INT4_WEIGHTS is not a route weights file";
  }
  off_t file_bytes = -1;
  if (fseeko(file, 0, SEEK_END) == 0) {
    file_bytes = ftello(file);
  }
  if (file_bytes < 0 || tables_end > static_cast<std::uint64_t>(file_bytes) ||
      fseeko(file, static_cast<off_t>(sizeof(head)), SEEK_SET) != 0) {
    return "SUPERROC_INT4_WEIGHTS is short";
  }
  out.kinds = kinds;
  out.weights_offset.resize(std::size_t{head.layers} * kinds);
  out.sigma.resize(std::size_t{kInt4Sets} * head.layers * head.columns);
  if (std::fread(out.weights_offset.data(), 8, out.weights_offset.size(),
                 file) != out.weights_offset.size() ||
      std::fread(out.sigma.data(), sizeof(float), out.sigma.size(), file) !=
          out.sigma.size()) {
    return "SUPERROC_INT4_WEIGHTS is short";
  }
  for (const float scale : out.sigma) {
    if (!std::isfinite(scale) || scale < 0.F) {
      return "SUPERROC_INT4_WEIGHTS holds an input scale that is not a "
             "finite, non-negative number";
    }
  }
  for (const std::uint64_t offset : out.weights_offset) {
    if (offset != 0 && (offset < tables_end ||
                        offset >= static_cast<std::uint64_t>(file_bytes))) {
      return "SUPERROC_INT4_WEIGHTS names weights outside the file";
    }
  }
  out.file_bytes = static_cast<std::uint64_t>(file_bytes);
  return nullptr;
}

// The bytes the file holds for the tensor that starts at `offset`: up to the
// next tensor, or to the end of the file. A model's tensor has rows x (packed
// width / 2) weight bytes and one float per row; a file whose tensor has
// another size was made for another model.
inline std::uint64_t Int4TensorExtent(
    const std::vector<std::uint64_t>& weights_offset, std::uint64_t file_bytes,
    std::uint64_t offset) {
  std::uint64_t end = file_bytes;
  for (const std::uint64_t other : weights_offset) {
    if (other > offset && other < end) {
      end = other;
    }
  }
  return end > offset ? end - offset : 0;
}

// The int4 prefill scale file (SUPERROC_INT4_SIGMA): the other way into the
// route, used only when SUPERROC_INT4_WEIGHTS is unset. Magic A4S2, u32
// layers, u32 columns, then kInt4Sets * layers * columns float32 per-column
// input scales: set 0 is the FFN input, set 1 the attention input. The
// weights are then rounded on the GPU at load from the model's own ROCmFP4
// tensors. Host code only, so the checks run in the CPU tests.
struct Int4SigmaScales {
  std::uint32_t layers = 0;
  std::uint32_t columns = 0;
  std::vector<float> sigma;  // kInt4Sets * layers * columns
};

// Reads and checks a scale file. The size must match the header exactly, and
// every scale must be a finite, non-negative number (the plan sorts and
// groups columns by them). Returns nullptr when the file is good, else what
// is wrong with it.
inline const char* ReadInt4SigmaScales(std::FILE* file, Int4SigmaScales& out) {
  char magic[4] = {0, 0, 0, 0};
  std::uint32_t dims[2] = {0, 0};
  if (file == nullptr || fseeko(file, 0, SEEK_SET) != 0 ||
      std::fread(magic, 1, 4, file) != 4 || std::fread(dims, 4, 2, file) != 2) {
    return "SUPERROC_INT4_SIGMA is not a column scale file";
  }
  if (std::memcmp(magic, "A4S2", 4) != 0 || dims[0] == 0 || dims[1] == 0 ||
      dims[1] > 65536) {
    return "SUPERROC_INT4_SIGMA is not a column scale file";
  }
  const std::uint64_t want =
      12 + std::uint64_t{kInt4Sets} * dims[0] * dims[1] * sizeof(float);
  // A header that asks for more than this is not one, however large the file
  // is; nothing is sized from the header before this check.
  if (want > kInt4MaxTablesBytes) {
    return "SUPERROC_INT4_SIGMA is not a column scale file";
  }
  off_t file_bytes = -1;
  if (fseeko(file, 0, SEEK_END) == 0) {
    file_bytes = ftello(file);
  }
  if (file_bytes < 0 || static_cast<std::uint64_t>(file_bytes) < want ||
      fseeko(file, 12, SEEK_SET) != 0) {
    return "SUPERROC_INT4_SIGMA is short";
  }
  if (static_cast<std::uint64_t>(file_bytes) > want) {
    return "SUPERROC_INT4_SIGMA holds more than its header's 2 x layers x "
           "columns scales";
  }
  out.layers = dims[0];
  out.columns = dims[1];
  out.sigma.resize(std::size_t{kInt4Sets} * out.layers * out.columns);
  if (std::fread(out.sigma.data(), sizeof(float), out.sigma.size(), file) !=
      out.sigma.size()) {
    return "SUPERROC_INT4_SIGMA is short";
  }
  for (const float scale : out.sigma) {
    if (!std::isfinite(scale) || scale < 0.F) {
      return "SUPERROC_INT4_SIGMA holds an input scale that is not a "
             "finite, non-negative number";
    }
  }
  return nullptr;
}

// Whether a scale file with these dims fully matches a model with num_layers
// layers and hidden_size columns. The loader reads any self-consistent file
// and the route covers the overlap; only an exact match drives every layer.
inline bool Int4SigmaFitsModel(std::uint32_t file_layers,
                               std::uint32_t file_columns,
                               std::uint32_t num_layers,
                               std::uint32_t hidden_size) {
  return file_layers != 0 && file_layers == num_layers &&
         file_columns == hidden_size;
}

// Parses SUPERROC_INT4_CLIP_W / SUPERROC_INT4_CLIP_X. Unset or empty keeps
// `fallback`; other text must convert fully with std::strtod to a finite
// value > 0. Returns nullptr on success, else what is wrong with the text
// (the caller names the variable and the text when it throws).
inline const char* ParseInt4Clip(const char* text, float fallback, float* out) {
  if (text == nullptr || text[0] == '\0') {
    *out = fallback;
    return nullptr;
  }
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value) || value <= 0) {
    return "is not a positive finite number";
  }
  *out = static_cast<float>(value);
  return nullptr;
}

// Parses SUPERROC_INT4_FINE. Unset or empty keeps `fallback`; other text must
// be all decimal digits with a value <= 65536 (0 is allowed). Returns nullptr
// on success, else what is wrong with the text (the caller names the
// variable and the text when it throws).
inline const char* ParseInt4Fine(const char* text, std::size_t fallback,
                                 std::size_t* out) {
  if (text == nullptr || text[0] == '\0') {
    *out = fallback;
    return nullptr;
  }
  std::uint64_t value = 0;
  for (const char* p = text; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return "is not a non-negative integer";
    }
    value = value * 10 + static_cast<std::uint64_t>(*p - '0');
    if (value > 65536) {
      return "is larger than 65536";
    }
  }
  *out = static_cast<std::size_t>(value);
  return nullptr;
}

// Block-diagonal normalized Hadamard rotation for the down route. y = W x is
// computed as (W H^T)(H x) with H block-diagonal Sylvester Hadamard blocks, so
// a few loud input channels spread over their block before 4-bit rounding. The
// same butterfly order runs in the pack kernel and the scale writer; H is
// symmetric and its own inverse, so one routine serves weights (rows of W H^T)
// and activations (H x).
#ifndef SUPERROC_INT4_ROT_HELPERS_
#define SUPERROC_INT4_ROT_HELPERS_
inline bool IsInt4RotBlock(std::size_t block) {
  return block == 128 || block == 256;
}
inline void FwhtBlock(float* a, std::size_t block) {
  for (std::size_t len = 1; len < block; len *= 2) {
    for (std::size_t i = 0; i < block; i += 2 * len) {
      for (std::size_t j = i; j < i + len; ++j) {
        const float u = a[j], v = a[j + len];
        a[j] = u + v;
        a[j + len] = u - v;
      }
    }
  }
  const float scale = 1.F / std::sqrt(static_cast<float>(block));
  for (std::size_t j = 0; j < block; ++j)
    a[j] *= scale;
}
inline void RotateRow(float* a, std::size_t k, std::size_t block) {
  for (std::size_t b = 0; b < k; b += block)
    FwhtBlock(a + b, block);
}

// Rotated down weights. After the header: layers uint64 offsets, layers uint32
// packed widths, layers * columns float32 rotated input scales; per layer its
// packed weights (rows * k_out / 2 bytes), then one float32 step per row. One
// tensor per layer, all with the same shape. Magic A4R2 adds layers * columns
// float32 per-channel smoothing scales after the input scales: inputs are
// divided by them before the rotation and the weights were multiplied by them
// before theirs, migrating range from the inputs into the weights
// (y = W x = (W D H^T)(H D^-1 x)).
struct Int4RotHeader {
  char magic[4] = {0, 0, 0, 0};
  std::uint32_t layers = 0;
  std::uint32_t columns = 0;
  std::uint32_t rows = 0;
  std::uint32_t fine_columns = 0;
  float clip = 0.F;
  std::uint32_t block = 0;
  std::uint32_t reserved = 0;
};
static_assert(sizeof(Int4RotHeader) == 32);
#endif  // SUPERROC_INT4_ROT_HELPERS_

// The GEMM form the tree launches today: 8x4 waves, one LDS stage. That is
// old form 0. Unset or empty SUPERROC_INT4_FORM keeps this form.
constexpr int kInt4GemmFormDefault = 0;

// Parses SUPERROC_INT4_FORM. Unset or empty keeps `kInt4GemmFormDefault`.
// Other text must be exactly one character '0'..'3'. Returns nullptr on
// success, else what is wrong with the text (the caller names the variable
// when it throws).
inline const char* ParseInt4Form(const char* text, int* out) {
  if (text == nullptr || text[0] == '\0') {
    *out = kInt4GemmFormDefault;
    return nullptr;
  }
  if (text[1] != '\0' || text[0] < '0' || text[0] > '3') {
    return "is not a form digit 0, 1, 2 or 3";
  }
  *out = text[0] - '0';
  return nullptr;
}

// Parses SUPERROC_INT4_PACK_LDS. Unset, empty or 0 keeps the tree pack.
// 1 selects the pack that stages the token row in local memory. Other text
// is refused. Returns nullptr on success, else what is wrong with the text.
inline const char* ParseInt4PackLds(const char* text, int* out) {
  if (text == nullptr || text[0] == '\0' ||
      (text[0] == '0' && text[1] == '\0')) {
    *out = 0;
    return nullptr;
  }
  if (text[0] == '1' && text[1] == '\0') {
    *out = 1;
    return nullptr;
  }
  return "is not 0 or 1";
}

// Parses SUPERROC_INT4_DOWN_ROT. Unset or empty keeps 0 (accept the file's
// block). Other text must be whole decimal digits whose value is 0, 128 or
// 256. Returns nullptr on success, else what is wrong with the text.
inline const char* ParseInt4DownRot(const char* text, std::size_t* out) {
  if (text == nullptr || text[0] == '\0') {
    *out = 0;
    return nullptr;
  }
  std::uint64_t value = 0;
  for (const char* p = text; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return "is not a decimal integer";
    }
    if (value >
        (std::uint64_t{256} - static_cast<std::uint64_t>(*p - '0')) / 10) {
      return "is not 0, 128 or 256";
    }
    value = value * 10 + static_cast<std::uint64_t>(*p - '0');
  }
  if (value != 0 && !IsInt4RotBlock(static_cast<std::size_t>(value))) {
    return "is not 0, 128 or 256";
  }
  *out = static_cast<std::size_t>(value);
  return nullptr;
}

// The tables at the head of a rotated down weights file, plus the file size.
struct Int4RotTables {
  Int4RotHeader head;
  std::vector<std::uint64_t> weights_offset;  // layers
  std::vector<std::uint32_t> weights_kout;    // layers
  std::vector<float> sigma;                   // layers * columns
  std::vector<float> smooth;                  // A4R2: layers * columns
  std::uint64_t file_bytes = 0;
};

// Whether a rotated down weights file matches a model with num_layers layers,
// intermediate_size columns and hidden_size rows.
inline bool Int4RotFitsModel(std::uint32_t file_layers,
                             std::uint32_t file_columns,
                             std::uint32_t file_rows, std::uint32_t num_layers,
                             std::uint32_t intermediate_size,
                             std::uint32_t hidden_size) {
  return file_layers != 0 && file_layers == num_layers &&
         file_columns == intermediate_size && file_rows == hidden_size;
}

// Reads and checks a rotated down weights file (A4R1 or A4R2). Every header
// field is checked, the tables must fit the size cap and the file, every
// scale is finite, each layer's payload has the exact extent its packed width
// names, and the file ends at the last payload. `want_rot` is the parsed
// SUPERROC_INT4_DOWN_ROT value: 0 accepts the file's block, otherwise it must
// equal that block. On error `out` is left unchanged. Returns nullptr when
// the file is good, else what is wrong with it.
inline const char* ReadInt4RotWeights(std::FILE* file, Int4RotTables& out,
                                      std::size_t want_rot) {
  Int4RotTables got;
  Int4RotHeader& head = got.head;
  if (file == nullptr || fseeko(file, 0, SEEK_SET) != 0 ||
      std::fread(&head, sizeof(head), 1, file) != 1) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is not a rotated int4 weights file";
  }
  const bool a4r1 = std::memcmp(head.magic, "A4R1", 4) == 0;
  const bool a4r2 = std::memcmp(head.magic, "A4R2", 4) == 0;
  if ((!a4r1 && !a4r2) || head.layers == 0 || head.columns == 0 ||
      head.columns > 65536 || head.rows == 0 ||
      head.fine_columns > head.columns || !std::isfinite(head.clip) ||
      head.clip <= 0.F || !IsInt4RotBlock(head.block) ||
      head.columns % head.block != 0 || head.reserved != 0) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is not a rotated int4 weights file";
  }
  if (want_rot != 0 && want_rot != head.block) {
    return "SUPERROC_INT4_DOWN_ROT does not match the rotated weights file";
  }
  const std::uint64_t offsets_bytes = std::uint64_t{head.layers} * 8;
  const std::uint64_t kout_bytes = std::uint64_t{head.layers} * 4;
  const std::uint64_t sigma_bytes =
      std::uint64_t{head.layers} * head.columns * sizeof(float);
  const std::uint64_t smooth_bytes = a4r2 ? sigma_bytes : 0;
  const std::uint64_t tables_end =
      sizeof(head) + offsets_bytes + kout_bytes + sigma_bytes + smooth_bytes;
  if (tables_end > kInt4MaxTablesBytes) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is not a rotated int4 weights file";
  }
  off_t file_bytes = -1;
  if (fseeko(file, 0, SEEK_END) == 0) {
    file_bytes = ftello(file);
  }
  if (file_bytes < 0 || tables_end > static_cast<std::uint64_t>(file_bytes) ||
      fseeko(file, static_cast<off_t>(sizeof(head)), SEEK_SET) != 0) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is short";
  }
  got.weights_offset.resize(head.layers);
  got.weights_kout.resize(head.layers);
  got.sigma.resize(std::size_t{head.layers} * head.columns);
  if (std::fread(got.weights_offset.data(), 8, got.weights_offset.size(),
                 file) != got.weights_offset.size() ||
      std::fread(got.weights_kout.data(), 4, got.weights_kout.size(), file) !=
          got.weights_kout.size() ||
      std::fread(got.sigma.data(), sizeof(float), got.sigma.size(), file) !=
          got.sigma.size()) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is short";
  }
  for (const float scale : got.sigma) {
    if (!std::isfinite(scale) || scale < 0.F) {
      return "SUPERROC_INT4_DOWN_WEIGHTS holds an input scale that is not a "
             "finite, non-negative number";
    }
  }
  if (a4r2) {
    got.smooth.resize(got.sigma.size());
    if (std::fread(got.smooth.data(), sizeof(float), got.smooth.size(), file) !=
        got.smooth.size()) {
      return "SUPERROC_INT4_DOWN_WEIGHTS is short";
    }
    for (const float scale : got.smooth) {
      if (!(scale > 0.F && std::isfinite(scale))) {
        return "SUPERROC_INT4_DOWN_WEIGHTS smoothing scales are short or bad";
      }
    }
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(file_bytes);
  for (std::uint32_t layer = 0; layer < head.layers; ++layer) {
    const std::uint64_t offset = got.weights_offset[layer];
    const std::uint32_t k_out = got.weights_kout[layer];
    if (k_out == 0 || (k_out % 2U) != 0U) {
      return "SUPERROC_INT4_DOWN_WEIGHTS names weights outside the file";
    }
    const std::uint64_t payload = std::uint64_t{head.rows} * (k_out / 2U) +
                                  std::uint64_t{head.rows} * sizeof(float);
    if (offset < tables_end || offset >= bytes || payload > bytes - offset) {
      return offset < tables_end || offset >= bytes
                 ? "SUPERROC_INT4_DOWN_WEIGHTS names weights outside the file"
                 : "SUPERROC_INT4_DOWN_WEIGHTS is short";
    }
  }
  // Trailing bytes sit past the last payload. Check that before the last
  // tensor's extent, which runs to the end of the file and would otherwise
  // report a packed-width mismatch for those extra bytes.
  std::uint64_t end = tables_end;
  for (std::uint32_t layer = 0; layer < head.layers; ++layer) {
    const std::uint64_t payload =
        std::uint64_t{head.rows} * (got.weights_kout[layer] / 2U) +
        std::uint64_t{head.rows} * sizeof(float);
    const std::uint64_t layer_end = got.weights_offset[layer] + payload;
    if (layer_end > end) {
      end = layer_end;
    }
  }
  if (end < bytes) {
    return "SUPERROC_INT4_DOWN_WEIGHTS holds more than its header's tables "
           "and tensors";
  }
  if (end > bytes) {
    return "SUPERROC_INT4_DOWN_WEIGHTS is short";
  }
  for (std::uint32_t layer = 0; layer < head.layers; ++layer) {
    const std::uint64_t offset = got.weights_offset[layer];
    const std::uint64_t payload =
        std::uint64_t{head.rows} * (got.weights_kout[layer] / 2U) +
        std::uint64_t{head.rows} * sizeof(float);
    if (Int4TensorExtent(got.weights_offset, bytes, offset) != payload) {
      return "SUPERROC_INT4_DOWN_WEIGHTS has a tensor whose size does not "
             "match its packed width";
    }
  }
  got.file_bytes = bytes;
  out = std::move(got);
  return nullptr;
}

// What the 4-bit prompt route does with one model, counted while it is set up.
struct Int4RouteUse {
  std::uint32_t layers = 0;
  std::uint32_t columns = 0;
  std::size_t fine_columns = 0;
  // The weights come from a route file. Otherwise a scale file is given and
  // the weights are rounded from the model's own.
  bool weights_file = false;
  // The model's long prompt passes run on half precision. The route replaces
  // products of those passes, so without them it has no place.
  bool half_precision_pass = true;
  // Products of one long prompt pass that the route takes.
  std::uint32_t products = 0;
  // The first weight type that could not be rounded, empty when there was none.
  std::string refused_type;
};

// The line the engine prints about it. "on" is said only when a product takes
// the route: a file that opens is no sign that the model has a tensor for it.
inline std::string Int4RouteLine(const Int4RouteUse& use) {
  if (!use.half_precision_pass) {
    return "prefill int4: off, this model's prompts do not run on the "
           "half-precision pass that the route speeds up";
  }
  if (use.products == 0) {
    if (use.weights_file) {
      return "prefill int4: off, SUPERROC_INT4_WEIGHTS holds nothing that a "
             "prompt pass of this model could take";
    }
    return use.refused_type.empty()
               ? "prefill int4: off, SUPERROC_INT4_SIGMA has nothing for this "
                 "model"
               : "prefill int4: off, SUPERROC_INT4_SIGMA rounds ROCmFP4 "
                 "weights only and this model has " +
                     use.refused_type;
  }
  return "prefill int4: on, " + std::to_string(use.layers) + " layers, " +
         std::to_string(use.columns) + " columns, " +
         std::to_string(use.fine_columns) + " fine, " +
         (use.weights_file ? "" : "scale file, ") +
         std::to_string(use.products) + " products of every long prompt pass";
}

}  // namespace superroc::hip::detail
#endif  // SUPERROC_MODELS_QWEN_HIP_DETAIL_INT4_ROUTE_FILE_HPP_
