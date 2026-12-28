// Settings of the NPU path and the files of its program.
#ifndef SUPERROC_NPU_NPU_CONFIG_HPP_
#define SUPERROC_NPU_NPU_CONFIG_HPP_

#include <cstdint>
#include <string>

namespace superroc::npu {

// One NPU run computes this many output columns of a projection.
inline constexpr std::uint32_t kSliceColumns = 1024;

// The program takes its row count at run time. The installed instruction
// streams stand on a grid of kProgramRowQuantum rows between kProgramRowsMin
// and kProgramRows. A run is served by the stream of the row count it rounds up
// to, never by one for fewer rows.
inline constexpr std::uint32_t kProgramRowQuantum = 512;
inline constexpr std::uint32_t kProgramRowsMin = 1024;
inline constexpr std::uint32_t kProgramRows = 4096;

/// The row count of the instruction stream for `rows` rows.
std::uint32_t ProgramRowsForRows(std::uint32_t rows);

/// How many slices keep both units busy, between 1 and `most`: with `slices` of
/// them the NPU worked for `npu` seconds and the GPU, without its waits, for
/// `gpu`.
std::uint32_t BalancedSlices(std::uint32_t slices, std::uint32_t most,
                             double gpu, double npu);

/// The same for one product that both compute at once, the NPU `share` parts of
/// `all`: it worked for `npu` seconds and the GPU waited `waited` of them. Only
/// goes down, since a GPU that did not wait does not tell how much later it
/// was done.
std::uint32_t ShareWithoutWaits(std::uint32_t share, std::uint32_t all,
                                double npu, double waited);

// The most slices, up to `wanted`, whose memory leaves `reserve` bytes of the
// `available` ones free: `per_slice` bytes each and `fixed` for all. 0 = the
// NPU gets none.
std::uint32_t SlicesThatFit(std::uint32_t wanted, std::size_t per_slice,
                            std::size_t fixed, std::size_t available,
                            std::size_t reserve);

/// Bound on one NPU run, and on the wait that holds a GPU stream, in
/// milliseconds: SUPERROC_NPU_TIMEOUT_MS between 1 and 600000, default 8000.
/// A text that is not a number reads as the default.
std::uint32_t RunTimeoutMs(const char* text);
std::uint32_t RunTimeoutMs();

/// SUPERROC_NPU_TRACE=1: one line per loaded program and per prompt pass.
bool TraceOn();

struct ProgramFiles {
  std::string xclbin;    // the image, one for every row count and input width
  std::string insts;     // the instruction stream of one of them
  std::string manifest;  // the list of the streams, with every file's sha256
};

/// The files in `npu_dir` for `m` rows of `k` values.
ProgramFiles ProgramFilesFor(const std::string& npu_dir, std::uint32_t m,
                             std::uint32_t k);

/// True when the manifest names the stream for (m, k) and both files have the
/// sha256 that it gives. Otherwise false, with the reason in `error`.
bool VerifyProgram(const ProgramFiles& files, std::uint32_t m, std::uint32_t k,
                   std::string* error);

/// The image for 4-bit weights and its manifest; it needs no streams. The
/// image is the one of the step set in use; set 1's files keep their names.
ProgramFiles LevelFilesFor(const std::string& npu_dir);

/// The same for an image alone.
bool VerifyImage(const ProgramFiles& files, std::string* error);

}  // namespace superroc::npu

#endif  // SUPERROC_NPU_NPU_CONFIG_HPP_
