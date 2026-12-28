#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace superroc::core {
enum class GgmlType : std::uint16_t;
}  // namespace superroc::core

// Two-stage output head, for every family.
//
// A full head reads every bit of every vocabulary row to find the few tokens
// near the top. Here a copy of the head with two bits per weight yields for
// every row an estimate of its logit and a bound on the estimate's error. The
// rows whose upper bound reaches a floor are computed with the family's own
// row code; every other token is below the floor.
//
// The bound. In the copy a weight w of a group of 16 becomes
//   w' = step * (code - 1.5 - dither[column]),   code = 0..3 nearest to w,
// with a dither drawn once per column, uniform in [-1/2, 1/2). For any w the
// error w' - w is then uniform in [-step/2, step/2], and the errors of a
// row's columns are independent. For an input h that does not depend on the
// dither, sum (w - w') h is a sum of independent uniform terms with standard
// deviation s = sqrt(sum step^2 h^2 / 12), and exceeds k s with a probability
// below exp(-k^2 / 2) (a uniform variable is strictly sub-Gaussian). The
// upper bound is the estimate plus kSigmas s: a token that belongs above the
// floor is lost with a probability below 1.3e-14. An input built from the
// copy's own rounding errors can defeat the bound (the tests build one); a
// model's inputs do not depend on the copy. Were a token lost, a greedy reply
// would take the best of the tokens that were computed and a sampled one would
// draw without the lost token. No value is ever wrong: every logit that leaves
// here comes from the full head's own row code.
//
// Two properties carry the uniform error, and the tests check both on every
// column. The step comes from the group's weights alone, before any dither is
// read: at least the largest |w| over 1.5. And no weight clips: w / step lies
// in [-1.5, 1.5], so w / step + 1.5 + dither lies in [-1/2, 3.5) and rounds to
// 0..3 by itself.
//
// The input. The first stage reads the input in eight bits. A head that
// quantizes its input itself hands over those very bytes, and the text above
// is the whole bound. A head that multiplies floats does not: there a group of
// 16 values h gets the scale c = max |h| / 126 and becomes
//   h' = c * floor(h / c + draw[column]),
// with a second draw per column, uniform in [0, 1) and independent of the
// first. h' has the mean h and errs by at most c, so by Hoeffding's lemma the
// error w (h' - h) is sub-Gaussian with the variance w^2 c^2 / 4, at most
// (1.5 step)^2 c^2 / 4. The first sum's variance is taken at its largest,
// |h'| = |h| + c. Both sums together exceed k times the root of the two
// variances with the same probability as above: the first is sub-Gaussian for
// every value of the second draw.
//
// The floor is the family's own logit of the token with the largest estimate,
// less the caller's slack. A row's own logit decides membership, so the kept
// tokens of an input are all tokens at or above its floor.
//
// A draw from the k best tokens needs no token below the k-th best logit. A
// caller that says so (`device_top`) gets a floor that rises to the k-th best
// of some 1.5 k candidates, the rows with the largest estimates. Their logits
// are the full head's, so k tokens lie at or above the floor whatever the
// estimates were worth, and the k best are among the kept. In a row where many
// tokens are nearly as good as the best one, the slack alone lets a large part
// of the vocabulary through.
//
// A family that bends its logits at the end (a cap) hands over its bend with
// its row code. Floor and kept values are bent values; the first stage works
// below the bend and gets the floor's lowest preimage, so that two rows which
// the bend rounds to one value are both kept.
//
// Here are the stages and the family's side of them; split_head_rows.hpp has
// the device code a family compiles, split_head_host.hpp the object that a
// family without launch graphs of its own holds.

namespace superroc::hip::split_head {

inline constexpr float kSigmas = 8.0F;
inline constexpr int kInputs = 8;               ///< rows of logits per pass
inline constexpr int kTop = 1024;               ///< tokens kept per input
inline constexpr int kFloorTop = 40;            ///< largest k of a raised floor
inline constexpr int kGroup = 16;               ///< weights of one step
inline constexpr int kMaxWidth = 8192;          ///< columns
inline constexpr int kMaxInputs = 2 * kInputs;  ///< a Head's largest pass

/// The most rows the second stage computes. A pass that lists more keeps
/// nothing: the full head is the faster way to those.
constexpr int RowLimit(int rows) {
  return rows / 4 > 1024 ? rows / 4 : 1024;
}

/// Widths the copy is laid out for.
constexpr bool ValidShape(std::int64_t rows, std::int64_t width) {
  return rows > 0 && rows < (std::int64_t{1} << 28) && width > 0 &&
         width <= kMaxWidth && width % 64 == 0;
}

/// Weight formats the copy is built from.
[[nodiscard]] bool SupportedType(core::GgmlType type) noexcept;

struct Entry {
  std::int32_t token;
  float logit;
};

/// What a pass leaves on the device.
struct Top {
  std::int32_t computed;  ///< vocabulary rows the second stage computed
  /// The pass kept nothing: an input or a floor is not finite, or too many
  /// rows could reach a floor. The caller needs the full head.
  std::int32_t open;
  std::int32_t count[kInputs];  ///< may exceed kTop
  float floor[kInputs];
  /// The largest logit's token, the lowest of equals; -1 in an open pass.
  /// Written only when the pass asked for it.
  std::int32_t token[kInputs];
  Entry entries[kInputs][kTop];  ///< any order
};

/// The head's inputs as the family's row code reads them.
enum class InputType : std::uint8_t {
  kF32,
  kF16,
  kQ8,  ///< blocks of a half scale, a half unused and 32 signed bytes
};
struct Input {
  const void* data{nullptr};
  InputType type{InputType::kF32};
  std::size_t stride{0};  ///< from one input to the next: values, kQ8: blocks
};

/// Device bytes of the copy of `rows` head rows and of a pass's scratch.
[[nodiscard]] std::size_t CopyBytes(std::size_t rows, int width);
[[nodiscard]] std::size_t ScratchBytes(std::size_t rows);

/// The device memory of a two-stage head: one allocation, `copy` first.
struct Memory {
  std::size_t bytes{0};
  void* copy{nullptr};
  void* scratch{nullptr};
  Top* top{nullptr};  ///< `tops` of them
  float* slack{nullptr};
  std::int32_t* draw_top{nullptr};  ///< right behind the slack
  std::int32_t* list{nullptr};      ///< 128 ints for the family
};

/// Allocates it, or returns null pointers and no pending device error when it
/// does not fit: the caller says so and goes on with the full head. The copy
/// only buys speed, so on a card with memory of its own it is the first thing
/// to do without: `beside` bytes (a session) and the reserve of
/// heap_placement.hpp must stay free there. A chip that shares the processor's
/// memory takes the copy wherever it can be had. `device` stands in for the
/// real one (tests).
struct Device {
  hipError_t (*free_bytes)(std::size_t*, std::size_t*);  ///< null: not asked
  hipError_t (*allocate)(void**, std::size_t);
};
[[nodiscard]] Memory Allocate(std::size_t rows, int width,
                              std::size_t beside = 0,
                              const Device* device = nullptr, int tops = 1);
void Free(Memory* memory);

/// Derives the copy from the head's own rows on the device.
[[nodiscard]] bool Build(const void* head, core::GgmlType type, void* copy,
                         int rows, int width, hipStream_t stream);

/// The first stage for `n` = 1..kInputs inputs: estimates' largest rows and
/// upper bounds in `scratch`. The estimates [n][rows] themselves go to
/// `estimates`, if any: good for a drafter's choice of candidates, never for a
/// target token. The second stage is in split_head_rows.hpp.
[[nodiscard]] bool LaunchBounds(const void* copy, const Input& input, int rows,
                                int n, int width, void* scratch,
                                hipStream_t stream, float* estimates = nullptr);
/// Lists the rows whose bound reaches a floor the second stage has set.
[[nodiscard]] bool LaunchList(int rows, int n, void* scratch,
                              hipStream_t stream);

/// Writes the kept rows of a pass over one input into its estimates.
[[nodiscard]] bool LaunchPlace(const Top* top, float* logits,
                               hipStream_t stream);

/// One input's estimates over the first `rows` rows.
[[nodiscard]] bool LaunchEstimate(const void* copy, const Input& input,
                                  float* logits, int rows, int width,
                                  void* scratch, hipStream_t stream);

/// Upper bounds of the last LaunchBounds call, [n][rows] (tests).
[[nodiscard]] const float* Bounds(const void* scratch, std::size_t rows);

/// A pass over the kept rows against the full head's (AuditRows).
struct Audit {
  unsigned long long inputs;  ///< logit rows compared
  unsigned long long lost;    ///< tokens at or above a floor that were not kept
  unsigned long long changed;  ///< kept values that differ from the full head's
};

/// The family's side of a pass.
struct RowsPass {
  const void* input{nullptr};
  int n{0};
  int rows{0};
  float slack{0.0F};
  const float* device_slack{nullptr};  ///< read instead, if any
  /// The k of draws that are decided by the k best tokens of an input, up to
  /// kFloorTop; 0 there, or no pointer, leaves the floor to the slack.
  const std::int32_t* device_top{nullptr};
  void* scratch{nullptr};
  Top* top{nullptr};
  bool best{true};                ///< find the best tokens
  std::uint32_t* token{nullptr};  ///< gets them too; 0 when open
  hipStream_t stream{nullptr};
};

/// A family's full head and the code of one of its rows. Implementations come
/// from MakeFloatRows (split_head_rows.hpp), compiled beside the family's
/// kernels.
class Rows {
public:
  virtual ~Rows() = default;
  /// The head's input rows from row `first` on, as `Full` reads them.
  [[nodiscard]] virtual const void* At(const void* x, int first) const = 0;
  /// The same rows for the first stage.
  [[nodiscard]] virtual Input InputOf(const void* x) const = 0;
  /// Bytes of `n` input rows, and how `n` rows of floats become them.
  [[nodiscard]] virtual std::size_t InputBytes(int n) const = 0;
  [[nodiscard]] virtual bool MakeInput(const float* h, void* x, int n,
                                       hipStream_t stream) const = 0;
  /// Floor, list and second stage after LaunchBounds.
  [[nodiscard]] virtual bool Launch(const RowsPass& pass) const = 0;
  /// The full head: `n` rows of logits as the family's readers see them.
  [[nodiscard]] virtual bool Full(const void* x, float* logits, int n,
                                  hipStream_t stream) const = 0;
  /// Adds to `different` the row code's values that are not `logits`'s, on up
  /// to 1,024 rows.
  [[nodiscard]] virtual bool Compare(const void* x, const float* logits, int n,
                                     int rows, std::int32_t* different,
                                     hipStream_t stream) const = 0;
};

/// Compares a finished pass with the full head's logits [n][rows].
[[nodiscard]] bool LaunchAudit(const Top* top, const float* logits, int rows,
                               int n, Audit* audit, hipStream_t stream);

}  // namespace superroc::hip::split_head
