// Old against new at 2048 tokens and 64 heads: MlaQueryRows against
// MlaHeadQueries, MlaValueRows against MlaHeadValues. Median of 20
// launches after 3 warm ones.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/hy4_flash/kernels/rocm/heads.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "vendored_quantize.hpp"

namespace hy = superroc::models::hy4_flash::rocm;
namespace core = superroc::core;

namespace {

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

void FillFloat(std::vector<float>* out, std::uint32_t seed) {
  for (float& value : *out) {
    value = static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            65536.0F;
  }
}

void EncodeQ8(const std::vector<float>& dense, int rows, int cols,
              std::vector<std::uint8_t>* packed) {
  const std::size_t rb =
      superroc_fp4_row_bytes(static_cast<int>(core::GgmlType::kQ8_0), cols);
  packed->assign(static_cast<std::size_t>(rows) * rb, 0);
  for (int r = 0; r < rows; ++r) {
    quantize_row_q8_0_ref(
        dense.data() + static_cast<std::size_t>(r) * cols,
        reinterpret_cast<block_q8_0*>(packed->data() +
                                      static_cast<std::size_t>(r) * rb),
        cols);
  }
}

float MedianMs(std::vector<float> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template<typename Launch>
float TimeLaunch(Launch launch) {
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "warm");
  hipEvent_t begin{};
  hipEvent_t end{};
  CheckHip(hipEventCreate(&begin), "event");
  CheckHip(hipEventCreate(&end), "event");
  std::vector<float> ms(20);
  for (int i = 0; i < 20; ++i) {
    CheckHip(hipEventRecord(begin, nullptr), "record");
    launch();
    CheckHip(hipEventRecord(end, nullptr), "record");
    CheckHip(hipEventSynchronize(end), "sync");
    CheckHip(hipEventElapsedTime(&ms[static_cast<std::size_t>(i)], begin, end),
             "elapsed");
  }
  CheckHip(hipEventDestroy(begin), "event");
  CheckHip(hipEventDestroy(end), "event");
  return MedianMs(ms);
}

}  // namespace

int main() {
  bool ok = true;
  const std::uint32_t heads = 64;
  const std::uint32_t tokens = 2048;
  const float theta = 10000.0f;

  std::vector<float> kb_f(static_cast<std::size_t>(heads * hy::kMlaLatent) *
                          hy::kMlaNope);
  std::vector<float> vb_f(static_cast<std::size_t>(heads * hy::kMlaHeadDim) *
                          hy::kMlaLatent);
  FillFloat(&kb_f, 11);
  FillFloat(&vb_f, 12);
  std::vector<std::uint8_t> kb;
  std::vector<std::uint8_t> vb;
  EncodeQ8(kb_f, static_cast<int>(heads * hy::kMlaLatent),
           static_cast<int>(hy::kMlaNope), &kb);
  EncodeQ8(vb_f, static_cast<int>(heads * hy::kMlaHeadDim),
           static_cast<int>(hy::kMlaLatent), &vb);

  std::vector<float> q(static_cast<std::size_t>(tokens) * heads *
                       hy::kMlaHeadDim);
  std::vector<float> lat_f(static_cast<std::size_t>(tokens) * heads *
                           hy::kMlaLatent);
  std::vector<float> gate(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaHeadDim);
  FillFloat(&q, 13);
  FillFloat(&lat_f, 14);
  FillFloat(&gate, 15);
  std::vector<__half> lat(lat_f.size());
  for (std::size_t i = 0; i < lat.size(); ++i) {
    lat[i] = __float2half_rn(lat_f[i]);
  }
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens) * 3);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    pos[t * 3 + 0] = static_cast<std::int32_t>(t + 3);
    pos[t * 3 + 1] = static_cast<std::int32_t>(t + 7);
    pos[t * 3 + 2] = static_cast<std::int32_t>(t + 11);
  }

  HipBuffer<std::uint8_t> dkb(kb.size());
  HipBuffer<std::uint8_t> dvb(vb.size());
  HipBuffer<float> dq(q.size());
  HipBuffer<float> dlat_f(lat_f.size());
  HipBuffer<__half> dlat(lat.size());
  HipBuffer<float> dgate(gate.size());
  HipBuffer<std::int32_t> dpos(pos.size());
  HipBuffer<float> dold_q(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaRow);
  HipBuffer<float> dold_v(static_cast<std::size_t>(tokens) * heads *
                          hy::kMlaHeadDim);
  HipBuffer<__half> dnew_q(dold_q.bytes() / sizeof(__half));
  HipBuffer<float> dnew_v(dold_v.bytes() / sizeof(float));
  CheckHip(hipMemcpy(dkb.get(), kb.data(), dkb.bytes(), hipMemcpyHostToDevice),
           "kb");
  CheckHip(hipMemcpy(dvb.get(), vb.data(), dvb.bytes(), hipMemcpyHostToDevice),
           "vb");
  CheckHip(hipMemcpy(dq.get(), q.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dlat_f.get(), lat_f.data(), dlat_f.bytes(),
                     hipMemcpyHostToDevice),
           "lat f");
  CheckHip(
      hipMemcpy(dlat.get(), lat.data(), dlat.bytes(), hipMemcpyHostToDevice),
      "lat h");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "gate");
  CheckHip(
      hipMemcpy(dpos.get(), pos.data(), dpos.bytes(), hipMemcpyHostToDevice),
      "pos");

  const float old_q = TimeLaunch([&]() {
    if (!hy::MlaQueryRows(core::GgmlType::kQ8_0, dkb.get(), dq.get(),
                          dpos.get(), theta, heads, dold_q.get(), tokens,
                          nullptr)) {
      ok = false;
    }
  });
  std::printf("query old (MlaQueryRows): %.3f ms\n", old_q);
  const float new_q = TimeLaunch([&]() {
    if (!hy::MlaHeadQueries(dkb.get(), dq.get(), dpos.get(), theta, heads,
                            dnew_q.get(), tokens, nullptr)) {
      ok = false;
    }
  });
  std::printf("query new (MlaHeadQueries): %.3f ms\n", new_q);
  const float old_v = TimeLaunch([&]() {
    if (!hy::MlaValueRows(core::GgmlType::kQ8_0, dvb.get(), dlat_f.get(),
                          dgate.get(), heads, dold_v.get(), tokens, nullptr)) {
      ok = false;
    }
  });
  std::printf("value old (MlaValueRows): %.3f ms\n", old_v);
  const float new_v = TimeLaunch([&]() {
    if (!hy::MlaHeadValues(dvb.get(), dlat.get(), dgate.get(), heads,
                           dnew_v.get(), tokens, nullptr)) {
      ok = false;
    }
  });
  std::printf("value new (MlaHeadValues): %.3f ms\n", new_v);

  std::printf("heads time: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
