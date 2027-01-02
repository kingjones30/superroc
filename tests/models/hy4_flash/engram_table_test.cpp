// Hy4 Flash Engram table: the hash rows against hand-computed numbers and
// reads of all five file types from small files the test writes itself.
#include "src/models/hy4_flash/engram_table.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

void CheckNear(float got, float want, float eps, const std::string& what) {
  if (got != got || want != want || got - want > eps || want - got > eps) {
    std::cerr << "FAIL: " << what << " got " << got << " want " << want << '\n';
    ++g_failures;
  }
}

std::vector<std::uint64_t> RealMultipliers() {
  return {81853575799317ULL, 39690085502883ULL, 24229915018165ULL,
          19457948045719ULL, 44729556510419ULL, 84779352922315ULL,
          72974230057307ULL, 21530602121221ULL, 55998057243097ULL,
          29128509562787ULL, 16745155128523ULL, 22474588302733ULL};
}

void RealOffsetsAndSizes(std::vector<std::uint64_t>* offsets,
                         std::vector<std::uint64_t>* sizes) {
  *offsets = {
      0ULL,         10312007ULL,  20624028ULL,  30936067ULL,  41248136ULL,
      51560227ULL,  61872348ULL,  72184471ULL,  82496618ULL,  92808795ULL,
      103120982ULL, 113433189ULL, 123745402ULL, 134057631ULL, 144369872ULL,
      154682121ULL, 164994380ULL, 175306657ULL, 185618940ULL, 195931241ULL,
      206243584ULL, 216555957ULL, 226868354ULL, 237180763ULL, 247493216ULL,
      257805673ULL, 268118156ULL, 278430663ULL, 288743176ULL, 299055707ULL,
      309368250ULL, 319680817ULL, 329993388ULL, 340306001ULL, 350618620ULL,
      360931253ULL, 371243910ULL, 381556591ULL, 391869290ULL, 402182013ULL,
      412494760ULL, 422807519ULL, 433120308ULL, 443433119ULL, 453745942ULL,
      464058809ULL, 474371682ULL, 484684571ULL, 494997474ULL, 505310383ULL,
      515623302ULL, 525936229ULL, 536249186ULL, 546562165ULL, 556875176ULL,
      567188197ULL, 577501254ULL, 587814317ULL, 598127434ULL, 608440557ULL,
      618753686ULL, 629066847ULL, 639380026ULL, 649693215ULL};
  *sizes = {10312007ULL, 10312021ULL, 10312039ULL, 10312069ULL, 10312091ULL,
            10312121ULL, 10312123ULL, 10312147ULL, 10312177ULL, 10312187ULL,
            10312207ULL, 10312213ULL, 10312229ULL, 10312241ULL, 10312249ULL,
            10312259ULL, 10312277ULL, 10312283ULL, 10312301ULL, 10312343ULL,
            10312373ULL, 10312397ULL, 10312409ULL, 10312453ULL, 10312457ULL,
            10312483ULL, 10312507ULL, 10312513ULL, 10312531ULL, 10312543ULL,
            10312567ULL, 10312571ULL, 10312613ULL, 10312619ULL, 10312633ULL,
            10312657ULL, 10312681ULL, 10312699ULL, 10312723ULL, 10312747ULL,
            10312759ULL, 10312789ULL, 10312811ULL, 10312823ULL, 10312867ULL,
            10312873ULL, 10312889ULL, 10312903ULL, 10312909ULL, 10312919ULL,
            10312927ULL, 10312957ULL, 10312979ULL, 10313011ULL, 10313021ULL,
            10313057ULL, 10313063ULL, 10313117ULL, 10313123ULL, 10313129ULL,
            10313161ULL, 10313179ULL, 10313189ULL, 10313201ULL};
}

// Rows of three mapped triples, computed by hand in Python from the real
// multipliers, offsets and sizes above. Swapping c1 and c2 changes them.
constexpr std::uint32_t kRows5711[64] = {
    4278475,   16349917,  25980117,  38598984,  45795070,  58426663,  67518728,
    73504822,  85817322,  94216362,  111016822, 116057578, 129500986, 139584874,
    146308098, 154712838, 173468018, 182291459, 188138674, 198353226, 211549392,
    226235666, 233580267, 246768908, 251610715, 260247849, 269020480, 278949014,
    298424515, 307972676, 316761231, 326820416, 339634256, 350321961, 358073557,
    369893046, 371405254, 382855619, 394689934, 406529649, 415749661, 430776946,
    441808945, 447830671, 459623294, 472953690, 481004114, 488052631, 498833233,
    512236327, 525021754, 534296479, 541100782, 551002238, 564410504, 575557526,
    584873379, 595878354, 607414306, 608637147, 622034577, 636016519, 641492497,
    654251632};
constexpr std::uint32_t kRowsBig[64] = {
    3251136,   15887774,  28598358,  34065422,  49839489,  60204534,  69668687,
    72845938,  92056013,  99992017,  104660855, 117585686, 133791803, 138125206,
    148338505, 160321754, 165824596, 178680372, 186665652, 202210276, 213611992,
    217608016, 230272254, 242058222, 256371279, 259428663, 271474241, 287292085,
    289168190, 309156397, 309539220, 328915045, 332772507, 347371457, 353888810,
    363436301, 371318281, 382259634, 400116669, 405994120, 421502804, 427008473,
    442743933, 445791889, 455085461, 469985692, 477038854, 487811565, 499835712,
    509696772, 521819788, 528610929, 537665113, 556642057, 564608791, 575977463,
    586114531, 591460320, 601209770, 611644414, 623864558, 639303221, 640231677,
    656233983};
constexpr std::uint32_t kRows012[64] = {
    5832450,   13819696,  27035538,  35313126,  43446211,  51724993,  64651483,
    75399905,  86135129,  98179713,  111956774, 117121131, 124017973, 134346755,
    148107461, 160152249, 168455914, 183680010, 188103364, 201863049, 216111931,
    225449138, 235274132, 240362939, 252688349, 262916518, 269980333, 279481003,
    297671328, 306361385, 313430564, 319765252, 330881500, 349292593, 351001404,
    362770386, 374539632, 388523087, 400292801, 412062779, 417894984, 431447786,
    442762976, 446122817, 458445270, 465282410, 480077607, 489156603, 497279425,
    511981092, 519617290, 532783852, 538314346, 548234076, 562936209, 576674732,
    578256470, 596312318, 601756385, 617513611, 625923081, 631942931, 641016956,
    651905906};

void HashCases() {
  using superroc::models::hy4_flash::EngramTable;
  const auto mults = RealMultipliers();
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> sizes;
  RealOffsetsAndSizes(&offsets, &sizes);
  const auto check = [&](std::uint32_t c0, std::uint32_t c1, std::uint32_t c2,
                         const std::uint32_t* want, const char* what) {
    std::array<std::uint32_t, 64> got{};
    EngramTable::RowsOf(c0, c1, c2, mults, offsets, sizes, got);
    for (std::size_t i = 0; i < 64; ++i) {
      if (got[i] != want[i]) {
        Check(false, std::string(what) + " row " + std::to_string(i) + " got " +
                         std::to_string(got[i]) + " want " +
                         std::to_string(want[i]));
        return;
      }
    }
  };
  check(5, 7, 11, kRows5711, "rows(5,7,11)");
  check(120000, 120025, 120002, kRowsBig, "rows(big)");
  check(0, 1, 2, kRows012, "rows(0,1,2)");
}

void E4M3Cases() {
  using superroc::models::hy4_flash::DecodeE4M3;
  Check(DecodeE4M3(0x00) == 0.0F, "e4m3 zero");
  CheckNear(DecodeE4M3(0x38), 1.0F, 1e-7F, "e4m3 1.0");
  CheckNear(DecodeE4M3(0x3c), 1.5F, 1e-7F, "e4m3 1.5");
  CheckNear(DecodeE4M3(0x40), 2.0F, 1e-7F, "e4m3 2.0");
  CheckNear(DecodeE4M3(0xc0), -2.0F, 1e-7F, "e4m3 -2.0");
  CheckNear(DecodeE4M3(0x01), 0.001953125F, 1e-9F, "e4m3 subnormal");
  Check(DecodeE4M3(0x7f) == 0.0F, "e4m3 0x7f is not a number");
  Check(DecodeE4M3(0xff) == 0.0F, "e4m3 0xff is not a number");
}

// Writes `bytes` to a temp file and returns an open read descriptor.
int WriteTemp(const std::vector<std::uint8_t>& bytes, std::string* path) {
  char name[] = "/tmp/hy4_engram_XXXXXX";
  const int fd = ::mkstemp(name);
  if (fd < 0) {
    return -1;
  }
  *path = name;
  std::size_t done = 0;
  while (done < bytes.size()) {
    const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
    if (n <= 0) {
      ::close(fd);
      return -1;
    }
    done += static_cast<std::size_t>(n);
  }
  ::close(fd);
  return ::open(name, O_RDONLY);
}

void ReadCases() {
  using superroc::core::GgmlType;
  using superroc::models::hy4_flash::EngramTable;
  constexpr std::uint32_t kDim = 96;
  constexpr std::uint32_t kFileRows = 40;

  // Row r holds r + (i % 8) * 0.25 plus a row offset, so every row differs.
  std::vector<float> values(kFileRows * kDim);
  std::mt19937 rng(1234);
  for (std::uint32_t r = 0; r < kFileRows; ++r) {
    for (std::uint32_t i = 0; i < kDim; ++i) {
      values[r * kDim + i] = (static_cast<float>(r) - 20.0F) * 0.1F +
                             (static_cast<float>(rng() % 200) - 100.0F) * 0.01F;
    }
  }

  const auto read_file = [&](GgmlType type, std::vector<std::uint8_t> bytes,
                             const std::vector<float>& want, float eps,
                             const char* what) {
    std::string path;
    const int fd = WriteTemp(bytes, &path);
    Check(fd >= 0, std::string(what) + ": temp file");
    if (fd < 0) {
      return;
    }
    std::string error;
    auto table = EngramTable::Open(fd, 0, kFileRows, kDim, type, &error);
    ::close(fd);
    Check(table != nullptr, std::string(what) + ": open: " + error);
    if (table == nullptr) {
      std::remove(path.c_str());
      return;
    }
    // Shuffled rows with duplicates: sort, dedupe, threads and cache.
    std::vector<std::uint32_t> rows;
    for (std::uint32_t r = 0; r < kFileRows; ++r) {
      rows.push_back((r * 7 + 3) % kFileRows);
    }
    rows.push_back(5);
    rows.push_back(5);
    rows.push_back(0);
    std::vector<float> out(rows.size() * kDim, 0.0F);
    Check(table->Read(rows, out), std::string(what) + ": read");
    bool finite = false;
    bool nonzero = false;
    for (std::size_t n = 0; n < rows.size(); ++n) {
      for (std::uint32_t i = 0; i < kDim; ++i) {
        const float got = out[n * kDim + i];
        const float want_v = want[rows[n] * kDim + i];
        if (got == got && got != 0.0F) {
          finite = true;
          nonzero = nonzero || got != 0.0F;
        }
        CheckNear(got, want_v, eps,
                  std::string(what) + " row " + std::to_string(rows[n]));
        if (g_failures > 5) {
          break;
        }
      }
      if (g_failures > 5) {
        break;
      }
    }
    Check(finite, std::string(what) + ": rows are finite");
    Check(nonzero, std::string(what) + ": rows are not all zero");
    // Out-of-range rows fail.
    std::vector<std::uint32_t> bad = {kFileRows};
    Check(!table->Read(bad, out), std::string(what) + ": past-end fails");
    std::remove(path.c_str());
  };

  // E4M3: hand-picked bytes with hand-computed values.
  {
    const std::uint8_t cycle[8] = {0x38, 0x3c, 0x40, 0xc0,
                                   0x01, 0x00, 0x7f, 0xff};
    const float cycle_v[8] = {1.0F,         1.5F, 2.0F, -2.0F,
                              0.001953125F, 0.0F, 0.0F, 0.0F};
    std::vector<std::uint8_t> bytes(kFileRows * kDim);
    std::vector<float> want(kFileRows * kDim);
    for (std::uint32_t r = 0; r < kFileRows; ++r) {
      for (std::uint32_t i = 0; i < kDim; ++i) {
        const std::uint8_t b = cycle[(r + i) % 8];
        bytes[r * kDim + i] = b;
        want[r * kDim + i] = cycle_v[(r + i) % 8];
      }
    }
    read_file(static_cast<GgmlType>(43), bytes, want, 1e-7F, "e4m3");
  }
  // F16: the project's own encoder.
  {
    std::vector<std::uint8_t> bytes(kFileRows * kDim * 2);
    for (std::size_t i = 0; i < values.size(); ++i) {
      const std::uint16_t h = superroc::quant::FloatToFp16(values[i]);
      std::memcpy(bytes.data() + 2 * i, &h, 2);
    }
    read_file(GgmlType::kF16, bytes, values, 5e-3F, "f16");
  }
  // BF16: exactly representable values, truncated by hand.
  {
    std::vector<float> exact(values.size());
    for (std::size_t i = 0; i < exact.size(); ++i) {
      exact[i] = static_cast<float>(static_cast<int>(values[i] * 2.0F)) * 0.5F;
    }
    std::vector<std::uint8_t> bytes(kFileRows * kDim * 2);
    for (std::size_t i = 0; i < exact.size(); ++i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, exact.data() + i, 4);
      const std::uint16_t half = static_cast<std::uint16_t>(bits >> 16);
      std::memcpy(bytes.data() + 2 * i, &half, 2);
    }
    read_file(GgmlType::kBF16, bytes, exact, 1e-6F, "bf16");
  }
  // Q8_0: the project's own encoder.
  {
    std::vector<std::uint8_t> bytes(kFileRows * kDim / 32 * 34);
    superroc::quant::QuantizeQ8_0(values.data(), bytes.data(), values.size());
    read_file(GgmlType::kQ8_0, bytes, values, 0.03F, "q8_0");
  }
  // IQ4_NL: hand-built blocks from the codebook (d = 1.0).
  {
    std::vector<std::uint8_t> bytes(kFileRows * kDim / 32 * 18, 0);
    std::vector<float> want(kFileRows * kDim);
    const std::uint16_t one = 0x3c00;
    for (std::uint32_t r = 0; r < kFileRows; ++r) {
      for (std::uint32_t b = 0; b < kDim / 32; ++b) {
        std::uint8_t* blk = bytes.data() + (r * kDim / 32 + b) * 18;
        std::memcpy(blk, &one, 2);
        for (std::uint32_t j = 0; j < 16; ++j) {
          const std::uint8_t lo = static_cast<std::uint8_t>((r + b + j) % 16);
          const std::uint8_t hi =
              static_cast<std::uint8_t>((r + b + j + 8) % 16);
          blk[2 + j] = static_cast<std::uint8_t>(lo | (hi << 4));
          want[(r * kDim) + b * 32 + j] =
              static_cast<float>(superroc::quant::kValuesIq4Nl[lo]);
          want[(r * kDim) + b * 32 + 16 + j] =
              static_cast<float>(superroc::quant::kValuesIq4Nl[hi]);
        }
      }
    }
    read_file(GgmlType::kIQ4_NL, bytes, want, 1e-6F, "iq4_nl");
  }

  // Bad opens fail closed.
  {
    std::vector<std::uint8_t> bytes(kDim, 0);
    std::string path;
    const int fd = WriteTemp(bytes, &path);
    Check(fd >= 0, "temp file for bad opens");
    if (fd >= 0) {
      std::string error;
      Check(EngramTable::Open(fd, 0, 1, kDim, GgmlType::kF32) == nullptr,
            "f32 table refused");
      Check(EngramTable::Open(-1, 0, 1, kDim, GgmlType::kQ8_0) == nullptr,
            "bad descriptor refused");
      ::close(fd);
      std::remove(path.c_str());
    }
  }
}

void AsyncCases() {
  using superroc::core::GgmlType;
  using superroc::models::hy4_flash::EngramTable;
  constexpr std::uint32_t kDim = 96;
  constexpr std::uint32_t kFileRows = 131072 + 16;
  const std::uint8_t cycle[8] = {0x38, 0x3c, 0x40, 0xc0,
                                 0x01, 0x00, 0x7f, 0xff};
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(kFileRows) * kDim);
  for (std::uint32_t r = 0; r < kFileRows; ++r) {
    for (std::uint32_t i = 0; i < kDim; ++i) {
      bytes[r * kDim + i] = cycle[(r + i) % 8];
    }
  }
  std::string path;
  const int fd = WriteTemp(bytes, &path);
  Check(fd >= 0, "async: temp file");
  if (fd < 0) {
    return;
  }
  std::string error;
  auto table = EngramTable::Open(fd, 0, kFileRows, kDim,
                                 static_cast<GgmlType>(43), &error);
  ::close(fd);
  Check(table != nullptr, std::string("async: open: ") + error);
  if (table == nullptr) {
    std::remove(path.c_str());
    return;
  }
  const std::uint32_t sizes[3] = {100, 5000, 131072};
  for (std::uint32_t n : sizes) {
    std::mt19937 rng(9000 + n);
    std::vector<std::uint32_t> rows(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      rows[i] = rng() % kFileRows;
    }
    std::vector<float> want(rows.size() * kDim, 0.0F);
    std::vector<float> got(rows.size() * kDim, 0.0F);
    std::vector<float> got2(rows.size() * kDim, 0.0F);
    Check(table->Read(rows, want), "async: read n=" + std::to_string(n));
    EngramTable::Ticket t1;
    Check(table->ReadAsync(rows, got, &t1),
          "async: start n=" + std::to_string(n));
    Check(table->Wait(&t1), "async: wait n=" + std::to_string(n));
    Check(want == got, "async: same bytes n=" + std::to_string(n));
    // Two overlapping gathers of the same list give the same bytes.
    EngramTable::Ticket a;
    EngramTable::Ticket b;
    std::fill(got.begin(), got.end(), 0.0F);
    std::fill(got2.begin(), got2.end(), 0.0F);
    Check(table->ReadAsync(rows, got, &a), "async: overlap start 1");
    Check(table->ReadAsync(rows, got2, &b), "async: overlap start 2");
    const bool wa = table->Wait(&a);
    const bool wb = table->Wait(&b);
    Check(wa && wb, "async: overlap wait n=" + std::to_string(n));
    Check(got == want && got2 == want,
          "async: overlap same bytes n=" + std::to_string(n));
  }
  // Planted fault: skipping one worker's share must fail.
  {
    std::mt19937 rng(4242);
    std::vector<std::uint32_t> rows(5000);
    for (auto& r : rows) {
      r = rng() % kFileRows;
    }
    std::vector<float> out(rows.size() * kDim, 0.0F);
    table->SetTestSkipOne(true);
    EngramTable::Ticket t;
    Check(table->ReadAsync(rows, out, &t), "async: fault start");
    Check(!table->Wait(&t), "async: skipped share must fail");
  }
  std::remove(path.c_str());
  // A table file cut short makes Wait return false.
  {
    constexpr std::uint32_t kShortRows = 100;
    constexpr std::uint32_t kClaimed = 5000;
    std::vector<std::uint8_t> short_bytes(
        static_cast<std::size_t>(kShortRows) * kDim, 0x38);
    std::string spath;
    const int sfd = WriteTemp(short_bytes, &spath);
    Check(sfd >= 0, "async: short temp file");
    if (sfd >= 0) {
      std::string serr;
      auto short_table = EngramTable::Open(sfd, 0, kClaimed, kDim,
                                           static_cast<GgmlType>(43), &serr);
      ::close(sfd);
      Check(short_table != nullptr, "async: short open");
      if (short_table != nullptr) {
        std::vector<std::uint32_t> rows(kClaimed);
        for (std::uint32_t i = 0; i < kClaimed; ++i) {
          rows[i] = i;
        }
        std::vector<float> out(rows.size() * kDim, 0.0F);
        EngramTable::Ticket t;
        Check(short_table->ReadAsync(rows, out, &t), "async: short start");
        Check(!short_table->Wait(&t), "async: cut file must fail");
      }
      std::remove(spath.c_str());
    }
  }
}

}  // namespace

int main() {
  HashCases();
  E4M3Cases();
  ReadCases();
  AsyncCases();
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "engram_table_test: ALL OK\n";
  return EXIT_SUCCESS;
}
