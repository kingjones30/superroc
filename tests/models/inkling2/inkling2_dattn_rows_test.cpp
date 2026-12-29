// R-row (1..8) decode attention of one sequence vs one
// single-row call per row, on synthetic states at the real shapes (heads 24,
// kv_heads 8, head_dim 128, rel_dims 16, extent 1024). No model file.
//
// Per case: random F16 KV planes (full: 4096 cells; local ring: 3072 cells,
// window 1024), random q/k/v/rel/sinks/gate inputs per row at pos0 + r.
// Reference path: per row r, LaunchInkling2RelNormKv (normed v, KV plane
// row, table) then LaunchInkling2DecodeAttentionV2 at position pos0 + r.
// Rows path: LaunchInkling2RelNormKvRows then
// LaunchInkling2DecodeAttentionV2Rows once. memcmp per row of out, scores
// [0, n_r), table, normed v and the written K/V plane rows — 0 differing
// bytes, else the first difference and exit 1. pos0 in {0, 700, 1023, 1024,
// 3000} x rows 1..8 x gate {null, set}, on both plane kinds. Rows with
// n <= 1024 take S2, above V6 (default env; pos0 = 1023 mixes both in one
// rows call). M1 (SUPERROC_INK_DATTN_S2=0 / V6=0) and the refusal gates are
// covered by rerunning this binary under those env settings.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dattn_rows_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
int g_cases = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

struct DevMem {
  void* p = nullptr;
  explicit DevMem(std::size_t bytes = 16) { HIP_CHECK(hipMalloc(&p, bytes)); }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& other) noexcept : p(other.p) { other.p = nullptr; }
  DevMem& operator=(DevMem&&) = delete;
};

void Fill(std::mt19937& rng, std::vector<float>* v, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : *v) {
    x = dist(rng);
  }
}

// Byte memcmp of got slice [off, off + n) vs ref[0, n); floats shown on
// diff.
bool CompareBytes(const char* cas, const void* got, std::size_t got_off,
                  const void* ref, std::size_t n, bool as_float) {
  const auto* g = static_cast<const unsigned char*>(got) + got_off;
  const auto* r = static_cast<const unsigned char*>(ref);
  bool pass = true;
  std::size_t diff = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (g[i] != r[i]) {
      if (diff == 0) {
        first = i;
        pass = false;
      }
      ++diff;
    }
  }
  char nums[256];
  if (pass) {
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu", n);
  } else {
    std::snprintf(nums, sizeof(nums), "diffbytes=%zu/%zu firstbyte=%zu", diff,
                  n, first);
    if (as_float) {
      const std::size_t f = first / 4 * 4;
      float a = 0.0F, b = 0.0F;
      std::memcpy(&a, g + f, 4);
      std::memcpy(&b, r + f, 4);
      char extra[128];
      std::snprintf(extra, sizeof(extra), " got=%a ref=%a", (double)a,
                    (double)b);
      std::strncat(nums, extra, sizeof(nums) - std::strlen(nums) - 1);
    }
  }
  Report(cas, pass, nums);
  return pass;
}

constexpr std::uint32_t kHeads = 24U;
constexpr std::uint32_t kKvHeads = 8U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kRelDims = 16U;
constexpr std::uint32_t kExtent = 1024U;
constexpr float kEps = 1e-5F;
constexpr std::uint32_t kScoresStride = 4096U;
constexpr std::uint32_t kMaxRows = 8U;

std::uint32_t NCells(std::uint32_t pos, std::uint32_t ring,
                     std::uint32_t window, std::uint32_t plane_rows) {
  if (ring != 0) {
    return pos + 1 < window ? pos + 1 : window;
  }
  return pos + 1 < plane_rows ? pos + 1 : plane_rows;
}

void CopyHtoD(void* dst, const void* src, std::size_t n) {
  HIP_CHECK(hipMemcpy(dst, src, n, hipMemcpyHostToDevice));
}

void CopyDtoH(void* dst, const void* src, std::size_t n) {
  HIP_CHECK(hipMemcpy(dst, src, n, hipMemcpyDeviceToHost));
}

// One case: rows R at pos0 + r over shared planes; gate_on selects a random
// gate (fused epilogue) vs null (plain combine).
bool RunCase(std::mt19937& rng, const std::string& plane_name,
             std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
             std::uint32_t pos0, std::uint32_t rows, bool gate_on) {
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t kv_elems = static_cast<std::size_t>(kKvHeads) * kHeadDim;
  const std::size_t rel_elems = static_cast<std::size_t>(kHeads) * kRelDims;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems =
      static_cast<std::size_t>(kHeads) * kScoresStride;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  // Host inputs: one q/k/v/rel/sinks/gate per row + shared bias + planes.
  std::vector<float> h_q(rows * q_elems), h_k(rows * kv_elems),
      h_v(rows * kv_elems), h_rel(rows * rel_elems), h_sinks(rows * kHeads),
      h_gate(rows * q_elems), h_bias(kExtent * kRelDims);
  Fill(rng, &h_q, -2.0F, 2.0F);
  Fill(rng, &h_k, -2.0F, 2.0F);
  Fill(rng, &h_v, -2.0F, 2.0F);
  Fill(rng, &h_rel, -1.0F, 1.0F);
  Fill(rng, &h_sinks, -1.0F, 1.0F);
  Fill(rng, &h_gate, -2.0F, 2.0F);
  Fill(rng, &h_bias, -1.0F, 1.0F);
  std::vector<__half> h_kplane(plane_elems), h_vplane(plane_elems);
  {
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (__half& v : h_kplane) {
      v = __float2half(dist(rng));
    }
    for (__half& v : h_vplane) {
      v = __float2half(dist(rng));
    }
  }

  // Reference outputs per row.
  std::vector<float> ref_out(rows * q_elems), ref_table(rows * table_elems),
      ref_v(rows * kv_elems);
  std::vector<float> ref_scores(rows * scores_elems, 0.0F);
  std::vector<__half> ref_krow(rows * kv_elems), ref_vrow(rows * kv_elems);

  // Device: single-row working set (1 row) + rows working set (R rows).
  DevMem d_q1(q_elems * sizeof(float)), d_k1(kv_elems * sizeof(float)),
      d_v1(kv_elems * sizeof(float)), d_rel1(rel_elems * sizeof(float)),
      d_sinks1(kHeads * sizeof(float)), d_gate1(q_elems * sizeof(float)),
      d_table1(table_elems * sizeof(float)), d_out1(q_elems * sizeof(float)),
      d_scores1(scores_elems * sizeof(float)),
      d_partials1(partials_elems * sizeof(float)),
      d_bias(h_bias.size() * sizeof(float));
  DevMem d_qR(rows * q_elems * sizeof(float)),
      d_kR(rows * kv_elems * sizeof(float)),
      d_vR(rows * kv_elems * sizeof(float)),
      d_relR(rows * rel_elems * sizeof(float)),
      d_sinksR(rows * kHeads * sizeof(float)),
      d_gateR(rows * q_elems * sizeof(float)),
      d_tableR(rows * table_elems * sizeof(float)),
      d_outR(rows * q_elems * sizeof(float)),
      d_scoresR(rows * scores_elems * sizeof(float)),
      d_partialsR(rows * partials_elems * sizeof(float)),
      d_done(static_cast<std::size_t>(kKvHeads) * kMaxRows *
             sizeof(std::uint32_t));
  DevMem d_kplane_s(plane_elems * sizeof(__half)),
      d_vplane_s(plane_elems * sizeof(__half)),
      d_kplane_r(plane_elems * sizeof(__half)),
      d_vplane_r(plane_elems * sizeof(__half));
  CopyHtoD(d_bias.p, h_bias.data(), h_bias.size() * sizeof(float));
  CopyHtoD(d_kplane_s.p, h_kplane.data(), plane_elems * sizeof(__half));
  CopyHtoD(d_vplane_s.p, h_vplane.data(), plane_elems * sizeof(__half));
  CopyHtoD(d_kplane_r.p, h_kplane.data(), plane_elems * sizeof(__half));
  CopyHtoD(d_vplane_r.p, h_vplane.data(), plane_elems * sizeof(__half));
  {
    std::vector<std::uint32_t> zero(kKvHeads * kMaxRows, 0);
    CopyHtoD(d_done.p, zero.data(), zero.size() * sizeof(std::uint32_t));
  }
  hipStream_t stream = nullptr;

  char cas[192];
  // Reference: one RelNormKv + V2 per row.
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t n_cells = NCells(pos, ring, window, plane_rows);
    const std::uint32_t plane_row = ring != 0 ? pos % plane_rows : pos;
    CopyHtoD(d_q1.p, h_q.data() + r * q_elems, q_elems * sizeof(float));
    CopyHtoD(d_k1.p, h_k.data() + r * kv_elems, kv_elems * sizeof(float));
    CopyHtoD(d_v1.p, h_v.data() + r * kv_elems, kv_elems * sizeof(float));
    CopyHtoD(d_rel1.p, h_rel.data() + r * rel_elems, rel_elems * sizeof(float));
    CopyHtoD(d_sinks1.p, h_sinks.data() + r * kHeads, kHeads * sizeof(float));
    CopyHtoD(d_gate1.p, h_gate.data() + r * q_elems, q_elems * sizeof(float));
    try {
      superroc::hip::LaunchInkling2RelNormKv(
          static_cast<float*>(d_v1.p), static_cast<const float*>(d_k1.p),
          static_cast<__half*>(d_kplane_s.p),
          static_cast<__half*>(d_vplane_s.p),
          static_cast<const float*>(d_bias.p),
          static_cast<const float*>(d_rel1.p),
          static_cast<const float*>(d_sinks1.p),
          static_cast<float*>(d_table1.p), kKvHeads, kHeadDim, kRelDims,
          kExtent, kHeads, plane_rows, plane_row, kEps, stream);
      superroc::hip::LaunchInkling2DecodeAttentionV2(
          static_cast<const float*>(d_q1.p),
          static_cast<const __half*>(d_kplane_s.p),
          static_cast<const __half*>(d_vplane_s.p),
          static_cast<const float*>(d_table1.p),
          static_cast<float*>(d_scores1.p), kScoresStride,
          static_cast<float*>(d_out1.p), static_cast<float*>(d_partials1.p),
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream, gate_on ? static_cast<const float*>(d_gate1.p) : nullptr);
    } catch (const std::exception& e) {
      std::snprintf(cas, sizeof(cas), "dattn-rows %s pos0=%u rows=%u gate=%d",
                    plane_name.c_str(), pos0, rows, gate_on ? 1 : 0);
      Report(cas, false, std::string("single threw: ") + e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "single sync")) {
      return false;
    }
    CopyDtoH(ref_out.data() + r * q_elems, d_out1.p, q_elems * sizeof(float));
    CopyDtoH(ref_table.data() + r * table_elems, d_table1.p,
             table_elems * sizeof(float));
    CopyDtoH(ref_v.data() + r * kv_elems, d_v1.p, kv_elems * sizeof(float));
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      CopyDtoH(ref_scores.data() + r * scores_elems + h * kScoresStride,
               static_cast<const char*>(d_scores1.p) +
                   h * kScoresStride * sizeof(float),
               n_cells * sizeof(float));
    }
    for (std::uint32_t kv = 0; kv < kKvHeads; ++kv) {
      const std::size_t off =
          (static_cast<std::size_t>(kv) * plane_rows + plane_row) * kHeadDim;
      CopyDtoH(ref_krow.data() + r * kv_elems + kv * kHeadDim,
               static_cast<const char*>(d_kplane_s.p) + off * sizeof(__half),
               kHeadDim * sizeof(__half));
      CopyDtoH(ref_vrow.data() + r * kv_elems + kv * kHeadDim,
               static_cast<const char*>(d_vplane_s.p) + off * sizeof(__half),
               kHeadDim * sizeof(__half));
    }
  }

  // Rows: RelNormKvRows + V2Rows once.
  CopyHtoD(d_qR.p, h_q.data(), rows * q_elems * sizeof(float));
  CopyHtoD(d_kR.p, h_k.data(), rows * kv_elems * sizeof(float));
  CopyHtoD(d_vR.p, h_v.data(), rows * kv_elems * sizeof(float));
  CopyHtoD(d_relR.p, h_rel.data(), rows * rel_elems * sizeof(float));
  CopyHtoD(d_sinksR.p, h_sinks.data(), rows * kHeads * sizeof(float));
  CopyHtoD(d_gateR.p, h_gate.data(), rows * q_elems * sizeof(float));
  try {
    superroc::hip::LaunchInkling2RelNormKvRows(
        static_cast<float*>(d_vR.p), static_cast<std::uint32_t>(kv_elems),
        static_cast<const float*>(d_kR.p), static_cast<std::uint32_t>(kv_elems),
        static_cast<__half*>(d_kplane_r.p), static_cast<__half*>(d_vplane_r.p),
        static_cast<const float*>(d_bias.p),
        static_cast<const float*>(d_relR.p),
        static_cast<std::uint32_t>(rel_elems),
        static_cast<const float*>(d_sinksR.p), kHeads,
        static_cast<float*>(d_tableR.p),
        static_cast<std::uint32_t>(table_elems), kKvHeads, kHeadDim, kRelDims,
        kHeads, kExtent, plane_rows, ring, pos0, rows, kEps, stream);
    superroc::hip::LaunchInkling2DecodeAttentionV2Rows(
        static_cast<const float*>(d_qR.p), static_cast<std::uint32_t>(q_elems),
        static_cast<const __half*>(d_kplane_r.p),
        static_cast<const __half*>(d_vplane_r.p),
        static_cast<const float*>(d_tableR.p),
        static_cast<std::uint32_t>(table_elems),
        static_cast<float*>(d_scoresR.p), kScoresStride,
        static_cast<std::uint32_t>(scores_elems), static_cast<float*>(d_outR.p),
        static_cast<std::uint32_t>(q_elems), static_cast<float*>(d_partialsR.p),
        static_cast<std::uint32_t>(partials_elems),
        static_cast<std::uint32_t*>(d_done.p), kHeads, kKvHeads, kHeadDim,
        plane_rows, ring, window, pos0, kExtent, rows, stream,
        gate_on ? static_cast<const float*>(d_gateR.p) : nullptr,
        static_cast<std::uint32_t>(q_elems));
  } catch (const std::exception& e) {
    std::snprintf(cas, sizeof(cas), "dattn-rows %s pos0=%u rows=%u gate=%d",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0);
    Report(cas, false, std::string("rows threw: ") + e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "rows sync")) {
    return false;
  }
  std::vector<float> got_out(rows * q_elems), got_table(rows * table_elems),
      got_v(rows * kv_elems), got_scores(rows * scores_elems, 0.0F);
  std::vector<__half> got_krow(rows * kv_elems), got_vrow(rows * kv_elems);
  CopyDtoH(got_out.data(), d_outR.p, rows * q_elems * sizeof(float));
  CopyDtoH(got_table.data(), d_tableR.p, rows * table_elems * sizeof(float));
  CopyDtoH(got_v.data(), d_vR.p, rows * kv_elems * sizeof(float));
  CopyDtoH(got_scores.data(), d_scoresR.p, rows * scores_elems * sizeof(float));
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t plane_row = ring != 0 ? pos % plane_rows : pos;
    for (std::uint32_t kv = 0; kv < kKvHeads; ++kv) {
      const std::size_t off =
          (static_cast<std::size_t>(kv) * plane_rows + plane_row) * kHeadDim;
      CopyDtoH(got_krow.data() + r * kv_elems + kv * kHeadDim,
               static_cast<const char*>(d_kplane_r.p) + off * sizeof(__half),
               kHeadDim * sizeof(__half));
      CopyDtoH(got_vrow.data() + r * kv_elems + kv * kHeadDim,
               static_cast<const char*>(d_vplane_r.p) + off * sizeof(__half),
               kHeadDim * sizeof(__half));
    }
  }

  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t n_cells = NCells(pos, ring, window, plane_rows);
    std::snprintf(cas, sizeof(cas),
                  "dattn-rows %s pos0=%u rows=%u gate=%d r=%u out",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r);
    ok &= CompareBytes(cas, got_out.data(), r * q_elems * sizeof(float),
                       ref_out.data() + r * q_elems, q_elems * sizeof(float),
                       true);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      std::snprintf(cas, sizeof(cas),
                    "dattn-rows %s pos0=%u rows=%u gate=%d r=%u scores-h%u",
                    plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r, h);
      ok &=
          CompareBytes(cas, got_scores.data(),
                       (r * scores_elems + h * kScoresStride) * sizeof(float),
                       ref_scores.data() + r * scores_elems + h * kScoresStride,
                       n_cells * sizeof(float), true);
    }
    std::snprintf(cas, sizeof(cas),
                  "dattn-rows %s pos0=%u rows=%u gate=%d r=%u table",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r);
    ok &= CompareBytes(cas, got_table.data(), r * table_elems * sizeof(float),
                       ref_table.data() + r * table_elems,
                       table_elems * sizeof(float), true);
    std::snprintf(cas, sizeof(cas),
                  "dattn-rows %s pos0=%u rows=%u gate=%d r=%u normv",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r);
    ok &= CompareBytes(cas, got_v.data(), r * kv_elems * sizeof(float),
                       ref_v.data() + r * kv_elems, kv_elems * sizeof(float),
                       true);
    std::snprintf(cas, sizeof(cas),
                  "dattn-rows %s pos0=%u rows=%u gate=%d r=%u krow",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r);
    ok &= CompareBytes(cas, got_krow.data(), r * kv_elems * sizeof(__half),
                       ref_krow.data() + r * kv_elems,
                       kv_elems * sizeof(__half), false);
    std::snprintf(cas, sizeof(cas),
                  "dattn-rows %s pos0=%u rows=%u gate=%d r=%u vrow",
                  plane_name.c_str(), pos0, rows, gate_on ? 1 : 0, r);
    ok &= CompareBytes(cas, got_vrow.data(), r * kv_elems * sizeof(__half),
                       ref_vrow.data() + r * kv_elems,
                       kv_elems * sizeof(__half), false);
  }
  ++g_cases;
  return ok;
}

// Timing for the RESULT line: full planes, pos0 deep (V6 path), rows 8,
// gate on. Median ms over 20 samples after 2 warmups, for 8 single-row
// pairs vs one rows pair.
bool TimeCase(std::mt19937& rng, double* single_ms, double* rows_ms) {
  const std::uint32_t plane_rows = 4096U;
  const std::uint32_t ring = 0U;
  const std::uint32_t window = 0U;
  const std::uint32_t pos0 = 3000U;
  const std::uint32_t rows = 8U;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t kv_elems = static_cast<std::size_t>(kKvHeads) * kHeadDim;
  const std::size_t rel_elems = static_cast<std::size_t>(kHeads) * kRelDims;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems =
      static_cast<std::size_t>(kHeads) * kScoresStride;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::vector<float> h_q(rows * q_elems), h_k(rows * kv_elems),
      h_v(rows * kv_elems), h_rel(rows * rel_elems), h_sinks(rows * kHeads),
      h_gate(rows * q_elems), h_bias(kExtent * kRelDims);
  Fill(rng, &h_q, -2.0F, 2.0F);
  Fill(rng, &h_k, -2.0F, 2.0F);
  Fill(rng, &h_v, -2.0F, 2.0F);
  Fill(rng, &h_rel, -1.0F, 1.0F);
  Fill(rng, &h_sinks, -1.0F, 1.0F);
  Fill(rng, &h_gate, -2.0F, 2.0F);
  Fill(rng, &h_bias, -1.0F, 1.0F);
  std::vector<__half> h_kplane(plane_elems), h_vplane(plane_elems);
  {
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (__half& v : h_kplane) {
      v = __float2half(dist(rng));
    }
    for (__half& v : h_vplane) {
      v = __float2half(dist(rng));
    }
  }

  DevMem d_q1(q_elems * sizeof(float)), d_k1(kv_elems * sizeof(float)),
      d_v1(kv_elems * sizeof(float)), d_rel1(rel_elems * sizeof(float)),
      d_sinks1(kHeads * sizeof(float)), d_gate1(q_elems * sizeof(float)),
      d_table1(table_elems * sizeof(float)), d_out1(q_elems * sizeof(float)),
      d_scores1(scores_elems * sizeof(float)),
      d_partials1(partials_elems * sizeof(float)),
      d_bias(h_bias.size() * sizeof(float));
  DevMem d_qR(rows * q_elems * sizeof(float)),
      d_kR(rows * kv_elems * sizeof(float)),
      d_vR(rows * kv_elems * sizeof(float)),
      d_relR(rows * rel_elems * sizeof(float)),
      d_sinksR(rows * kHeads * sizeof(float)),
      d_gateR(rows * q_elems * sizeof(float)),
      d_tableR(rows * table_elems * sizeof(float)),
      d_outR(rows * q_elems * sizeof(float)),
      d_scoresR(rows * scores_elems * sizeof(float)),
      d_partialsR(rows * partials_elems * sizeof(float)),
      d_done(static_cast<std::size_t>(kKvHeads) * kMaxRows *
             sizeof(std::uint32_t));
  DevMem d_kplane(plane_elems * sizeof(__half)),
      d_vplane(plane_elems * sizeof(__half));
  CopyHtoD(d_bias.p, h_bias.data(), h_bias.size() * sizeof(float));
  {
    std::vector<std::uint32_t> zero(kKvHeads * kMaxRows, 0);
    CopyHtoD(d_done.p, zero.data(), zero.size() * sizeof(std::uint32_t));
  }
  hipStream_t stream = nullptr;
  hipEvent_t t0 = nullptr, t1 = nullptr;
  if (!HipOk(hipEventCreate(&t0), "event t0") ||
      !HipOk(hipEventCreate(&t1), "event t1")) {
    return false;
  }

  // Kernel-only timing (V2-V4 convention): all inputs are uploaded once
  // before the loop; the timed region holds only the launches. Repeats do
  // identical work (same shapes; the S2-family done counters reset via
  // their last-finisher tails), so the medians compare launch cost.
  CopyHtoD(d_kplane.p, h_kplane.data(), plane_elems * sizeof(__half));
  CopyHtoD(d_vplane.p, h_vplane.data(), plane_elems * sizeof(__half));
  CopyHtoD(d_q1.p, h_q.data(), q_elems * sizeof(float));
  CopyHtoD(d_k1.p, h_k.data(), kv_elems * sizeof(float));
  CopyHtoD(d_v1.p, h_v.data(), kv_elems * sizeof(float));
  CopyHtoD(d_rel1.p, h_rel.data(), rel_elems * sizeof(float));
  CopyHtoD(d_sinks1.p, h_sinks.data(), kHeads * sizeof(float));
  CopyHtoD(d_gate1.p, h_gate.data(), q_elems * sizeof(float));
  CopyHtoD(d_qR.p, h_q.data(), rows * q_elems * sizeof(float));
  CopyHtoD(d_kR.p, h_k.data(), rows * kv_elems * sizeof(float));
  CopyHtoD(d_vR.p, h_v.data(), rows * kv_elems * sizeof(float));
  CopyHtoD(d_relR.p, h_rel.data(), rows * rel_elems * sizeof(float));
  CopyHtoD(d_sinksR.p, h_sinks.data(), rows * kHeads * sizeof(float));
  CopyHtoD(d_gateR.p, h_gate.data(), rows * q_elems * sizeof(float));
  auto run_single = [&]() {
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t pos = pos0 + r;
      const std::uint32_t n_cells = NCells(pos, ring, window, plane_rows);
      superroc::hip::LaunchInkling2RelNormKv(
          static_cast<float*>(d_v1.p), static_cast<const float*>(d_k1.p),
          static_cast<__half*>(d_kplane.p), static_cast<__half*>(d_vplane.p),
          static_cast<const float*>(d_bias.p),
          static_cast<const float*>(d_rel1.p),
          static_cast<const float*>(d_sinks1.p),
          static_cast<float*>(d_table1.p), kKvHeads, kHeadDim, kRelDims,
          kExtent, kHeads, plane_rows, pos, kEps, stream);
      superroc::hip::LaunchInkling2DecodeAttentionV2(
          static_cast<const float*>(d_q1.p),
          static_cast<const __half*>(d_kplane.p),
          static_cast<const __half*>(d_vplane.p),
          static_cast<const float*>(d_table1.p),
          static_cast<float*>(d_scores1.p), kScoresStride,
          static_cast<float*>(d_out1.p), static_cast<float*>(d_partials1.p),
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream, static_cast<const float*>(d_gate1.p));
    }
  };
  auto run_rows = [&]() {
    superroc::hip::LaunchInkling2RelNormKvRows(
        static_cast<float*>(d_vR.p), static_cast<std::uint32_t>(kv_elems),
        static_cast<const float*>(d_kR.p), static_cast<std::uint32_t>(kv_elems),
        static_cast<__half*>(d_kplane.p), static_cast<__half*>(d_vplane.p),
        static_cast<const float*>(d_bias.p),
        static_cast<const float*>(d_relR.p),
        static_cast<std::uint32_t>(rel_elems),
        static_cast<const float*>(d_sinksR.p), kHeads,
        static_cast<float*>(d_tableR.p),
        static_cast<std::uint32_t>(table_elems), kKvHeads, kHeadDim, kRelDims,
        kHeads, kExtent, plane_rows, ring, pos0, rows, kEps, stream);
    superroc::hip::LaunchInkling2DecodeAttentionV2Rows(
        static_cast<const float*>(d_qR.p), static_cast<std::uint32_t>(q_elems),
        static_cast<const __half*>(d_kplane.p),
        static_cast<const __half*>(d_vplane.p),
        static_cast<const float*>(d_tableR.p),
        static_cast<std::uint32_t>(table_elems),
        static_cast<float*>(d_scoresR.p), kScoresStride,
        static_cast<std::uint32_t>(scores_elems), static_cast<float*>(d_outR.p),
        static_cast<std::uint32_t>(q_elems), static_cast<float*>(d_partialsR.p),
        static_cast<std::uint32_t>(partials_elems),
        static_cast<std::uint32_t*>(d_done.p), kHeads, kKvHeads, kHeadDim,
        plane_rows, ring, window, pos0, kExtent, rows, stream,
        static_cast<const float*>(d_gateR.p),
        static_cast<std::uint32_t>(q_elems));
  };

  std::vector<float> single_times, rows_times;
  for (int i = 0; i < 22; ++i) {
    const bool warm = i < 2;
    try {
      HIP_CHECK(hipEventRecord(t0, stream));
      run_single();
      HIP_CHECK(hipEventRecord(t1, stream));
      HIP_CHECK(hipEventSynchronize(t1));
      float ms = 0.0F;
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      if (!warm) {
        single_times.push_back(ms);
      }
      HIP_CHECK(hipEventRecord(t0, stream));
      run_rows();
      HIP_CHECK(hipEventRecord(t1, stream));
      HIP_CHECK(hipEventSynchronize(t1));
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      if (!warm) {
        rows_times.push_back(ms);
      }
    } catch (const std::exception& e) {
      Report("dattn-rows timing", false, std::string("threw: ") + e.what());
      (void)hipEventDestroy(t0);
      (void)hipEventDestroy(t1);
      return false;
    }
  }
  (void)hipEventDestroy(t0);
  (void)hipEventDestroy(t1);
  std::sort(single_times.begin(), single_times.end());
  std::sort(rows_times.begin(), rows_times.end());
  *single_ms = single_times[single_times.size() / 2];
  *rows_ms = rows_times[rows_times.size() / 2];
  return true;
}

}  // namespace

int main() {
  // This compares the rows kernels with the one-row kernels they came from;
  // inkling2_full_attention_test has the one-pass form that serves a row now.
  (void)::setenv("SUPERROC_INK_WINDOW_ONEPASS", "0", 0);
  std::mt19937 rng(0x1E55u);
  const std::uint32_t kPos0[] = {0, 700, 1023, 1024, 3000};
  for (int pk = 0; pk < 2; ++pk) {
    const std::string plane_name = pk == 0 ? "full" : "local";
    const std::uint32_t plane_rows = pk == 0 ? 4096U : 3072U;
    const std::uint32_t ring = pk == 0 ? 0U : 1U;
    const std::uint32_t window = pk == 0 ? 0U : 1024U;
    for (std::uint32_t pos0 : kPos0) {
      for (std::uint32_t rows = 1; rows <= 8; ++rows) {
        for (int g = 0; g < 2; ++g) {
          if (!RunCase(rng, plane_name, plane_rows, ring, window, pos0, rows,
                       g == 1)) {
            std::cout << "INKLING2_DATTN_ROWS FAIL\n";
            return 1;
          }
        }
      }
    }
  }
  // Refusal gates: rows 0 and 9 throw on both launchers.
  {
    int refused = 0;
    try {
      superroc::hip::LaunchInkling2RelNormKvRows(
          nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
          nullptr, 0, nullptr, 0, kKvHeads, kHeadDim, kRelDims, kHeads, kExtent,
          4096U, 0U, 0U, 9U, kEps, nullptr);
    } catch (const std::exception&) {
      ++refused;
    }
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV2Rows(
          nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, 0, 0, nullptr, 0,
          nullptr, 0, nullptr, kHeads, kKvHeads, kHeadDim, 4096U, 0U, 0U, 0U,
          kExtent, 0U, nullptr, nullptr, 0);
    } catch (const std::exception&) {
      ++refused;
    }
    Report("dattn-rows refusal rows=9/0", refused == 2,
           refused == 2 ? "both threw" : "MISSING throw");
    if (refused != 2) {
      return 1;
    }
  }
  double single_ms = 0.0, rows_ms = 0.0;
  if (!TimeCase(rng, &single_ms, &rows_ms)) {
    std::cout << "INKLING2_DATTN_ROWS FAIL\n";
    return 1;
  }
  char nums[256];
  std::snprintf(nums, sizeof(nums),
                "exact-cases=%d rows8 single-x8=%.6gms rows=%.6gms", g_cases,
                single_ms, rows_ms);
  Report("DATTN-ROWS-SUMMARY", true, nums);
  if (g_fail == 0) {
    std::cout << "INKLING2_DATTN_ROWS ALL PASS\n";
    return 0;
  }
  std::cout << "INKLING2_DATTN_ROWS FAIL\n";
  return 1;
}

#endif