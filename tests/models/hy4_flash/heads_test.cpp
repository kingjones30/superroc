// Per-head half-precision matrices against float64 host formulas. Q8_0
// matrices only (34 bytes for 32 weights); 9..2048 tokens. Query halves
// and value floats use kHalfTol, like the Q8_0 cases of mla_test.cpp.

#include "src/models/hy4_flash/kernels/rocm/heads.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "tests/testing/or_inf.hpp"
#include "vendored_quantize.hpp"

using superroc::test::OrInf;

namespace hy = superroc::models::hy4_flash::rocm;
namespace core = superroc::core;

namespace {

constexpr double kHalfTol = 2e-3;
constexpr float kTheta = 10000.0f;
constexpr std::size_t kGuardBytes = 4096;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref) {
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  }
  if (scale == 0.0) {
    scale = 1.0;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double error =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    worst = std::max(worst, OrInf(error / scale));
  }
  return worst;
}

double RopePos(const std::int32_t* pos, int pair) {
  if (pair >= 1 && pair <= 28 && (pair % 3) == 1) {
    return static_cast<double>(pos[1]);
  }
  if (pair >= 2 && pair <= 29 && (pair % 3) == 2) {
    return static_cast<double>(pos[2]);
  }
  return static_cast<double>(pos[0]);
}

void Rotate64(const float* x, const std::int32_t* pos, double theta,
              double* y) {
  for (int pair = 0; pair < 32; ++pair) {
    const double freq =
        std::pow(theta, -2.0 * static_cast<double>(pair) / 64.0);
    const double angle = RopePos(pos, pair) * freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    y[2 * pair] = static_cast<double>(x[2 * pair]) * c -
                  static_cast<double>(x[2 * pair + 1]) * s;
    y[2 * pair + 1] = static_cast<double>(x[2 * pair + 1]) * c +
                      static_cast<double>(x[2 * pair]) * s;
  }
}

constexpr core::GgmlType kQ8 = core::GgmlType::kQ8_0;

std::size_t TypeBytes(int cols) {
  return superroc_fp4_row_bytes(static_cast<int>(kQ8), cols);
}

void EncodeMatrix(const std::vector<float>& dense, int rows, int cols,
                  std::vector<std::uint8_t>* packed) {
  const std::size_t rb = TypeBytes(cols);
  packed->assign(static_cast<std::size_t>(rows) * rb, 0);
  for (int r = 0; r < rows; ++r) {
    quantize_row_q8_0_ref(
        dense.data() + static_cast<std::size_t>(r) * cols,
        reinterpret_cast<block_q8_0*>(packed->data() +
                                      static_cast<std::size_t>(r) * rb),
        cols);
  }
}

double DecodeElem(const std::uint8_t* row, int i) {
  return static_cast<double>(superroc_fp4_elem(static_cast<int>(kQ8), row, i));
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
    if (x != 0.0f) {
      any = true;
    }
  }
  return any;
}

bool GuardOk(const std::vector<std::uint8_t>& bytes, std::size_t data_bytes) {
  for (std::size_t i = data_bytes; i < bytes.size(); ++i) {
    if (bytes[i] != 0xA5) {
      return false;
    }
  }
  return true;
}

enum class Fault : int {
  kNone = 0,
  kHeadOffByOne,   // reference reads the matrix of head (h + 1) % heads
  kRopeWrongSign,  // reference turns the tail with -sin
  kGateLeftOut,    // reference skips the sigmoid on the values
};

// Reference of a (token, head) pair in doubles. With a fault the reference
// is wrong on purpose, so the comparison must FAIL.
void RefPair(const std::vector<std::uint8_t>& kb,
             const std::vector<std::uint8_t>& vb, const float* q,
             const std::vector<__half>& lat_half, const float* gate,
             const std::int32_t* pos, std::uint32_t t, std::uint32_t h,
             std::uint32_t heads, Fault fault, double* qref, double* vref) {
  const std::size_t kb_rb = TypeBytes(static_cast<int>(hy::kMlaNope));
  const std::size_t vb_rb = TypeBytes(static_cast<int>(hy::kMlaLatent));
  const std::uint32_t kh = fault == Fault::kHeadOffByOne ? (h + 1) % heads : h;
  const float* qt =
      q + (static_cast<std::size_t>(t) * heads + h) * hy::kMlaHeadDim;
  for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
    const std::uint8_t* row =
        kb.data() + (static_cast<std::size_t>(kh) * hy::kMlaLatent + l) * kb_rb;
    double sum = 0.0;
    for (std::uint32_t d = 0; d < hy::kMlaNope; ++d) {
      sum += DecodeElem(row, static_cast<int>(d)) * qt[d];
    }
    qref[l] = sum;
  }
  double rope[64];
  float qrot[64];
  for (int i = 0; i < 64; ++i) {
    qrot[i] = qt[hy::kMlaNope + i];
  }
  // Turning with the wrong sign is the mirror turn: negating the even
  // lane in and out conjugates the rotation (s -> -s).
  if (fault == Fault::kRopeWrongSign) {
    for (int pair = 0; pair < 32; ++pair) {
      qrot[2 * pair] = -qrot[2 * pair];
    }
  }
  Rotate64(qrot, pos + static_cast<std::size_t>(t) * 3, kTheta, rope);
  for (int i = 0; i < 64; ++i) {
    if (fault == Fault::kRopeWrongSign && (i % 2) == 0) {
      rope[i] = -rope[i];
    }
    qref[hy::kMlaLatent + i] = rope[i];
  }
  const __half* lt = lat_half.data() +
                     (static_cast<std::size_t>(t) * heads + h) * hy::kMlaLatent;
  const float* gt =
      gate + (static_cast<std::size_t>(t) * heads + h) * hy::kMlaHeadDim;
  for (std::uint32_t v = 0; v < hy::kMlaHeadDim; ++v) {
    const std::uint8_t* row =
        vb.data() +
        (static_cast<std::size_t>(kh) * hy::kMlaHeadDim + v) * vb_rb;
    double sum = 0.0;
    for (std::uint32_t l = 0; l < hy::kMlaLatent; ++l) {
      sum += DecodeElem(row, static_cast<int>(l)) * __half2float(lt[l]);
    }
    const double g = gt[v];
    vref[v] =
        fault == Fault::kGateLeftOut ? sum : (1.0 / (1.0 + std::exp(-g))) * sum;
  }
}

// Runs the two kernels once; compares full outputs (or a sample of pairs)
// with the doubles reference under `fault`. Guard zones of kGuardBytes
// behind both outputs must be untouched.
bool RunHeads(std::uint32_t heads, std::uint32_t tokens, bool sample,
              Fault fault, std::uint32_t seed, double* q_err, double* v_err) {
  const std::vector<float> kb_f = MakeValues(
      static_cast<std::size_t>(heads * hy::kMlaLatent) * hy::kMlaNope, seed,
      0.4f);
  const std::vector<float> vb_f = MakeValues(
      static_cast<std::size_t>(heads * hy::kMlaHeadDim) * hy::kMlaLatent,
      seed + 1, 0.4f);
  std::vector<std::uint8_t> kb;
  std::vector<std::uint8_t> vb;
  EncodeMatrix(kb_f, static_cast<int>(heads * hy::kMlaLatent),
               static_cast<int>(hy::kMlaNope), &kb);
  EncodeMatrix(vb_f, static_cast<int>(heads * hy::kMlaHeadDim),
               static_cast<int>(hy::kMlaLatent), &vb);
  const std::vector<float> q =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaHeadDim,
                 seed + 2, 1.0f);
  const std::vector<float> lat_f =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaLatent,
                 seed + 3, 1.0f);
  std::vector<__half> lat(lat_f.size());
  for (std::size_t i = 0; i < lat.size(); ++i) {
    lat[i] = __float2half_rn(lat_f[i]);
  }
  const std::vector<float> gate =
      MakeValues(static_cast<std::size_t>(tokens) * heads * hy::kMlaHeadDim,
                 seed + 4, 1.0f);
  // Three different numbers for t, h, w.
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens) * 3);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    pos[t * 3 + 0] = static_cast<std::int32_t>(t + 3);
    pos[t * 3 + 1] = static_cast<std::int32_t>(t + 7);
    pos[t * 3 + 2] = static_cast<std::int32_t>(t + 11);
  }
  const std::size_t q_bytes =
      static_cast<std::size_t>(tokens) * heads * hy::kMlaRow * sizeof(__half);
  const std::size_t v_bytes = static_cast<std::size_t>(tokens) * heads *
                              hy::kMlaHeadDim * sizeof(float);
  std::vector<std::uint8_t> q_guard(q_bytes + kGuardBytes, 0xA5);
  std::vector<std::uint8_t> v_guard(v_bytes + kGuardBytes, 0xA5);

  HipBuffer<std::uint8_t> dkb(kb.size());
  HipBuffer<std::uint8_t> dvb(vb.size());
  HipBuffer<float> dq(q.size());
  HipBuffer<__half> dlat(lat.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<std::int32_t> dpos(pos.size());
  HipBuffer<std::uint8_t> dqo(q_guard.size());
  HipBuffer<std::uint8_t> dvo(v_guard.size());
  CheckHip(hipMemcpy(dkb.get(), kb.data(), dkb.bytes(), hipMemcpyHostToDevice),
           "kb");
  CheckHip(hipMemcpy(dvb.get(), vb.data(), dvb.bytes(), hipMemcpyHostToDevice),
           "vb");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(
      hipMemcpy(dlat.get(), lat.data(), dlat.bytes(), hipMemcpyHostToDevice),
      "lat");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "gate");
  CheckHip(
      hipMemcpy(dpos.get(), pos.data(), dpos.bytes(), hipMemcpyHostToDevice),
      "pos");
  CheckHip(
      hipMemcpy(dqo.get(), q_guard.data(), dqo.bytes(), hipMemcpyHostToDevice),
      "q guard");
  CheckHip(
      hipMemcpy(dvo.get(), v_guard.data(), dvo.bytes(), hipMemcpyHostToDevice),
      "v guard");
  if (!hy::MlaHeadQueries(dkb.get(), dq.get(), dpos.get(), kTheta, heads,
                          reinterpret_cast<__half*>(dqo.get()), tokens,
                          nullptr) ||
      !hy::MlaHeadValues(dvb.get(), dlat.get(), dgate.get(), heads,
                         reinterpret_cast<float*>(dvo.get()), tokens,
                         nullptr)) {
    std::printf("heads launch failed heads=%u tokens=%u\n", heads, tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync heads");
  CheckHip(
      hipMemcpy(q_guard.data(), dqo.get(), dqo.bytes(), hipMemcpyDeviceToHost),
      "read q");
  CheckHip(
      hipMemcpy(v_guard.data(), dvo.get(), dvo.bytes(), hipMemcpyDeviceToHost),
      "read v");
  if (!GuardOk(q_guard, q_bytes) || !GuardOk(v_guard, v_bytes)) {
    std::printf("heads guard clobbered heads=%u tokens=%u\n", heads, tokens);
    return false;
  }
  const auto* qgot = reinterpret_cast<const __half*>(q_guard.data());
  const auto* vgot = reinterpret_cast<const float*>(v_guard.data());

  std::vector<std::uint32_t> ts;
  std::vector<std::uint32_t> hs;
  if (sample) {
    std::uint32_t state = seed + 5;
    ts.reserve(2000);
    hs.reserve(2000);
    for (int i = 0; i < 2000; ++i) {
      ts.push_back(NextRandom(&state) % tokens);
      hs.push_back(NextRandom(&state) % heads);
    }
  } else {
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t h = 0; h < heads; ++h) {
        ts.push_back(t);
        hs.push_back(h);
      }
    }
  }
  std::vector<float> q_got_all;
  std::vector<float> q_ref_all;
  std::vector<float> v_got_all;
  std::vector<float> v_ref_all;
  q_got_all.reserve(ts.size() * hy::kMlaRow);
  q_ref_all.reserve(ts.size() * hy::kMlaRow);
  v_got_all.reserve(ts.size() * hy::kMlaHeadDim);
  v_ref_all.reserve(ts.size() * hy::kMlaHeadDim);
  std::vector<double> qref(hy::kMlaRow);
  std::vector<double> vref(hy::kMlaHeadDim);
  for (std::size_t i = 0; i < ts.size(); ++i) {
    RefPair(kb, vb, q.data(), lat, gate.data(), pos.data(), ts[i], hs[i], heads,
            fault, qref.data(), vref.data());
    const std::size_t qa =
        (static_cast<std::size_t>(ts[i]) * heads + hs[i]) * hy::kMlaRow;
    const std::size_t va =
        (static_cast<std::size_t>(ts[i]) * heads + hs[i]) * hy::kMlaHeadDim;
    for (std::uint32_t d = 0; d < hy::kMlaRow; ++d) {
      q_got_all.push_back(__half2float(qgot[qa + d]));
      q_ref_all.push_back(static_cast<float>(qref[d]));
    }
    for (std::uint32_t d = 0; d < hy::kMlaHeadDim; ++d) {
      v_got_all.push_back(vgot[va + d]);
      v_ref_all.push_back(static_cast<float>(vref[d]));
    }
  }
  *q_err = MaxRelativeError(q_got_all, q_ref_all);
  *v_err = MaxRelativeError(v_got_all, v_ref_all);
  return FiniteNonZero(q_ref_all) && FiniteNonZero(v_ref_all);
}

bool CheckArgs() {
  std::vector<std::uint8_t> kb(TypeBytes(static_cast<int>(hy::kMlaNope)));
  std::vector<float> q(hy::kMlaHeadDim);
  std::vector<std::int32_t> pos(3 * 9);
  std::vector<__half> qo(9 * hy::kMlaRow);
  HipBuffer<std::uint8_t> dkb(kb.size());
  HipBuffer<float> dq(q.size() * 9);
  HipBuffer<std::int32_t> dpos(pos.size());
  HipBuffer<__half> dqo(qo.size());
  if (hy::MlaHeadQueries(dkb.get(), dq.get(), dpos.get(), kTheta, 64, dqo.get(),
                         8, nullptr) ||
      hy::MlaHeadQueries(dkb.get(), dq.get(), dpos.get(), kTheta, 64, dqo.get(),
                         2049, nullptr) ||
      hy::MlaHeadQueries(dkb.get(), dq.get(), dpos.get(), kTheta, 16, dqo.get(),
                         9, nullptr) ||
      hy::MlaHeadQueries(nullptr, dq.get(), dpos.get(), kTheta, 64, dqo.get(),
                         9, nullptr)) {
    std::printf("query bad args were accepted\n");
    return false;
  }
  HipBuffer<__half> dlat(qo.size());
  HipBuffer<float> dgate(q.size() * 9);
  HipBuffer<float> dvo(9 * hy::kMlaHeadDim);
  if (hy::MlaHeadValues(dkb.get(), dlat.get(), dgate.get(), 64, dvo.get(), 8,
                        nullptr) ||
      hy::MlaHeadValues(dkb.get(), dlat.get(), dgate.get(), 64, dvo.get(), 2049,
                        nullptr) ||
      hy::MlaHeadValues(dkb.get(), dlat.get(), dgate.get(), 16, dvo.get(), 9,
                        nullptr) ||
      hy::MlaHeadValues(dkb.get(), dlat.get(), dgate.get(), 64, nullptr, 9,
                        nullptr)) {
    std::printf("value bad args were accepted\n");
    return false;
  }
  std::printf("args: ok\n");
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  const std::uint32_t token_list[] = {9, 16, 17, 127, 128, 129, 300};
  for (std::uint32_t heads : {64u, 32u}) {
    for (std::uint32_t tokens : token_list) {
      double qe = 0.0;
      double ve = 0.0;
      const bool good = RunHeads(heads, tokens, false, Fault::kNone,
                                 1000 + heads + tokens, &qe, &ve);
      std::printf("heads=%u tokens=%u q %.3e v %.3e\n", heads, tokens, qe, ve);
      ok = good && qe <= kHalfTol && ve <= kHalfTol && ok;
    }
  }
  for (std::uint32_t heads : {64u, 32u}) {
    double qe = 0.0;
    double ve = 0.0;
    const bool good =
        RunHeads(heads, 2048, true, Fault::kNone, 2000 + heads, &qe, &ve);
    std::printf("heads=%u tokens=2048 sample q %.3e v %.3e\n", heads, qe, ve);
    ok = good && qe <= kHalfTol && ve <= kHalfTol && ok;
  }
  ok = CheckArgs() && ok;
  // Three planted faults, one after the other: each must FAIL, then the
  // reference goes back to the formula above.
  {
    double qe = 0.0;
    double ve = 0.0;
    const bool good =
        RunHeads(32, 17, false, Fault::kHeadOffByOne, 3001, &qe, &ve);
    const bool fail = good && (qe > kHalfTol || ve > kHalfTol);
    std::printf("planted fault head+1: %s q %.3e v %.3e\n",
                fail ? "FAIL" : "PASS", qe, ve);
    ok = fail && ok;
  }
  {
    double qe = 0.0;
    double ve = 0.0;
    const bool good =
        RunHeads(32, 17, false, Fault::kRopeWrongSign, 3002, &qe, &ve);
    const bool fail = good && qe > kHalfTol;
    std::printf("planted fault rope sign: %s q %.3e v %.3e\n",
                fail ? "FAIL" : "PASS", qe, ve);
    ok = fail && ok;
  }
  {
    double qe = 0.0;
    double ve = 0.0;
    const bool good =
        RunHeads(32, 17, false, Fault::kGateLeftOut, 3003, &qe, &ve);
    const bool fail = good && ve > kHalfTol;
    std::printf("planted fault no gate: %s q %.3e v %.3e\n",
                fail ? "FAIL" : "PASS", qe, ve);
    ok = fail && ok;
  }
  std::printf("heads test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
