// Inkling 2 prefill attention test: LaunchInkling2PrefillAttention against the
// the decode oracle (LaunchInkling2KvWrite for the T rows, then per token
// LaunchInkling2RelTable + LaunchInkling2DecodeAttention). Fixed-seed random
// inputs. Gate: max|diff| / (max|oracle| + 1e-6) <= 2e-5, one line per case.
// `--bench` runs the timings instead (T=2048, hipEvent, 3 warmups + 10
// timed). Exit 0 pass, 1 fail, 77 no HIP device.

#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_prefill_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kHeads = 24U;
constexpr std::uint32_t kKvHeads = 8U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kRelDims = 16U;
constexpr std::uint32_t kExtent = 1024U;
constexpr std::uint32_t kWindow = 1024U;
constexpr double kTol = 2e-5;
constexpr double kTolF16 = 1e-3;

float RoundHalf(float x) {
  return __half2float(__float2half(x));
}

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

std::string F(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

// One (T, pos0, window) case: zero the planes, write the T rows, run the
// prefill kernel, then run the per-token decode oracle and compare.
void RunCase(std::mt19937& rng, const std::string& name, std::uint32_t T,
             std::uint32_t pos0, std::uint32_t window, std::uint32_t ring,
             std::uint32_t plane_rows) {
  const std::size_t q_elems = static_cast<std::size_t>(T) * kHeads * kHeadDim;
  const std::size_t kv_tok_elems =
      static_cast<std::size_t>(T) * kKvHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(T) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(T) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), kt(kv_tok_elems), vt(kv_tok_elems), r(r_elems),
      bias(bias_elems), sinks(sink_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : kt)
    v = dist(rng);
  for (float& v : vt)
    v = dist(rng);
  for (float& v : r)
    v = dist(rng);
  for (float& v : bias)
    v = dist(rng);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_k = nullptr,
        *d_v = nullptr, *d_r = nullptr, *d_bias = nullptr, *d_sinks = nullptr,
        *d_out = nullptr, *d_ref = nullptr, *d_table = nullptr,
        *d_scores = nullptr;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      HipOk(hipMalloc(&d_kt, kv_tok_elems * sizeof(float)), "malloc kt") &&
      HipOk(hipMalloc(&d_vt, kv_tok_elems * sizeof(float)), "malloc vt") &&
      HipOk(hipMalloc(&d_k, plane_elems * sizeof(float)), "malloc k") &&
      HipOk(hipMalloc(&d_v, plane_elems * sizeof(float)), "malloc v") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc r") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc bias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)), "malloc sinks") &&
      HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") &&
      HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") &&
      HipOk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table");
  if (!ok) {
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_kt, kt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy kt") &&
       HipOk(hipMemcpy(d_vt, vt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy vt") &&
       HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy r") &&
       HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bias") &&
       HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy sinks") &&
       HipOk(hipMemset(d_k, 0, plane_elems * sizeof(float)), "zero k") &&
       HipOk(hipMemset(d_v, 0, plane_elems * sizeof(float)), "zero v");
  if (!ok) {
    return;
  }

  hipStream_t stream = nullptr;
  // Write the T rows, exactly as the oracle contract expects.
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t row = ring != 0 ? (pos0 + t) % plane_rows : pos0 + t;
    const std::size_t off = static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
    try {
      superroc::hip::LaunchInkling2KvWrite(d_kt + off, d_vt + off, d_k, d_v,
                                           kKvHeads, kHeadDim, plane_rows, row,
                                           stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " kvwrite threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2PrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " prefill threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  // Per-token decode oracle.
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t p = pos0 + t;
    const std::uint32_t n =
        window != 0 ? (p + 1 < window ? p + 1 : window) : p + 1;
    if (!HipOk(hipMalloc(&d_scores,
                         static_cast<std::size_t>(kHeads) * n * sizeof(float)),
               "malloc scores")) {
      ok = false;
      break;
    }
    try {
      superroc::hip::LaunchInkling2RelTable(
          d_bias, d_r + static_cast<std::size_t>(t) * kHeads * kRelDims,
          d_sinks + static_cast<std::size_t>(t) * kHeads, d_table, kRelDims,
          kExtent, kHeads, stream);
      superroc::hip::LaunchInkling2DecodeAttention(
          d_q + static_cast<std::size_t>(t) * kHeads * kHeadDim, d_k, d_v,
          d_table, d_scores, n,
          d_ref + static_cast<std::size_t>(t) * kHeads * kHeadDim, kHeads,
          kKvHeads, kHeadDim, n, plane_rows, ring, p, kExtent, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " oracle threw at t=" << t << ": "
                << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
    (void)hipFree(d_scores);
    d_scores = nullptr;
  }
  std::vector<float> got(q_elems), ref(q_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out") &&
         HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_kt);
  (void)hipFree(d_vt);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_out);
  (void)hipFree(d_ref);
  (void)hipFree(d_table);
  if (!ok) {
    return;
  }
  double max_diff = 0.0, max_ref = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    if (OrInf(d) > max_diff) {
      max_diff = OrInf(d);
    }
    const double a = std::fabs(static_cast<double>(ref[i]));
    if (a > max_ref) {
      max_ref = a;
    }
  }
  const double rel = max_diff / (max_ref + 1e-6);
  Report(name, rel <= kTol,
         "maxdiff=" + F(max_diff) + " maxoracle=" + F(max_ref) +
             " rel=" + F(rel) + " tol=" + F(kTol));
}

// One (T, pos0, window) F16 case: F32 planes hold f16-rounded tokens (the
// oracle input), F16 planes are written by LaunchInkling2KvWriteF16. The
// WMMA prefill is compared against the F32 prefill on the rounded planes,
// and the F16 decode against the F32 decode on the same planes.
// Gate: max|diff| / (max|oracle| + 1e-6) <= 1e-3, one line per kernel.
void RunCaseF16(std::mt19937& rng, const std::string& name, std::uint32_t T,
                std::uint32_t pos0, std::uint32_t window, std::uint32_t ring,
                std::uint32_t plane_rows) {
  const std::size_t q_elems = static_cast<std::size_t>(T) * kHeads * kHeadDim;
  const std::size_t kv_tok_elems =
      static_cast<std::size_t>(T) * kKvHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(T) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(T) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), kt(kv_tok_elems), vt(kv_tok_elems), r(r_elems),
      bias(bias_elems), sinks(sink_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : kt)
    v = RoundHalf(dist(rng));
  for (float& v : vt)
    v = RoundHalf(dist(rng));
  for (float& v : r)
    v = dist(rng);
  for (float& v : bias)
    v = dist(rng);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_k = nullptr,
        *d_v = nullptr, *d_r = nullptr, *d_bias = nullptr, *d_sinks = nullptr,
        *d_out = nullptr, *d_ref = nullptr, *d_table = nullptr,
        *d_scores = nullptr, *d_dec = nullptr, *d_dec_ref = nullptr;
  __half *d_kh = nullptr, *d_vh = nullptr;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc fq") &&
      HipOk(hipMalloc(&d_kt, kv_tok_elems * sizeof(float)), "malloc fkt") &&
      HipOk(hipMalloc(&d_vt, kv_tok_elems * sizeof(float)), "malloc fvt") &&
      HipOk(hipMalloc(&d_k, plane_elems * sizeof(float)), "malloc fk") &&
      HipOk(hipMalloc(&d_v, plane_elems * sizeof(float)), "malloc fv") &&
      HipOk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc fkh") &&
      HipOk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc fvh") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc fr") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc fbias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)), "malloc fsinks") &&
      HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc fout") &&
      HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc fref") &&
      HipOk(hipMalloc(&d_dec, q_elems * sizeof(float)), "malloc fdec") &&
      HipOk(hipMalloc(&d_dec_ref, q_elems * sizeof(float)), "malloc fdecref") &&
      HipOk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc ftable");
  if (!ok) {
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fq") &&
       HipOk(hipMemcpy(d_kt, kt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fkt") &&
       HipOk(hipMemcpy(d_vt, vt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fvt") &&
       HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fr") &&
       HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fbias") &&
       HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy fsinks") &&
       HipOk(hipMemset(d_k, 0, plane_elems * sizeof(float)), "zero fk") &&
       HipOk(hipMemset(d_v, 0, plane_elems * sizeof(float)), "zero fv") &&
       HipOk(hipMemset(d_kh, 0, plane_elems * sizeof(__half)), "zero fkh") &&
       HipOk(hipMemset(d_vh, 0, plane_elems * sizeof(__half)), "zero fvh");
  if (!ok) {
    return;
  }

  hipStream_t stream = nullptr;
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t row = ring != 0 ? (pos0 + t) % plane_rows : pos0 + t;
    const std::size_t off = static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
    try {
      superroc::hip::LaunchInkling2KvWrite(d_kt + off, d_vt + off, d_k, d_v,
                                           kKvHeads, kHeadDim, plane_rows, row,
                                           stream);
      superroc::hip::LaunchInkling2KvWriteF16(d_kt + off, d_vt + off, d_kh,
                                              d_vh, kKvHeads, kHeadDim,
                                              plane_rows, row, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " f16 kvwrite threw: " << e.what()
                << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2PrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_ref, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream);
      superroc::hip::Inkling2WmmaPrefillAttention(
          d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " f16 prefill threw: " << e.what()
                << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t p = pos0 + t;
    const std::uint32_t n =
        window != 0 ? (p + 1 < window ? p + 1 : window) : p + 1;
    if (!HipOk(hipMalloc(&d_scores,
                         static_cast<std::size_t>(kHeads) * n * sizeof(float)),
               "malloc fscores")) {
      ok = false;
      break;
    }
    try {
      superroc::hip::LaunchInkling2RelTable(
          d_bias, d_r + static_cast<std::size_t>(t) * kHeads * kRelDims,
          d_sinks + static_cast<std::size_t>(t) * kHeads, d_table, kRelDims,
          kExtent, kHeads, stream);
      superroc::hip::LaunchInkling2DecodeAttention(
          d_q + static_cast<std::size_t>(t) * kHeads * kHeadDim, d_k, d_v,
          d_table, d_scores, n,
          d_dec_ref + static_cast<std::size_t>(t) * kHeads * kHeadDim, kHeads,
          kKvHeads, kHeadDim, n, plane_rows, ring, p, kExtent, stream);
      superroc::hip::LaunchInkling2DecodeAttentionF16(
          d_q + static_cast<std::size_t>(t) * kHeads * kHeadDim, d_kh, d_vh,
          d_table, d_scores, n,
          d_dec + static_cast<std::size_t>(t) * kHeads * kHeadDim, kHeads,
          kKvHeads, kHeadDim, n, plane_rows, ring, p, kExtent, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " f16 decode threw at t=" << t << ": "
                << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
    (void)hipFree(d_scores);
    d_scores = nullptr;
  }
  std::vector<float> got(q_elems), ref(q_elems), dec(q_elems), dec_ref(q_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "fsync") &&
         HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy fout") &&
         HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy fref") &&
         HipOk(hipMemcpy(dec.data(), d_dec, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy fdec") &&
         HipOk(hipMemcpy(dec_ref.data(), d_dec_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy fdecref");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_kt);
  (void)hipFree(d_vt);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_out);
  (void)hipFree(d_ref);
  (void)hipFree(d_dec);
  (void)hipFree(d_dec_ref);
  (void)hipFree(d_table);
  if (!ok) {
    return;
  }
  double max_diff = 0.0, max_ref = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    if (OrInf(d) > max_diff) {
      max_diff = OrInf(d);
    }
    const double a = std::fabs(static_cast<double>(ref[i]));
    if (a > max_ref) {
      max_ref = a;
    }
  }
  Report(name + " prefill-f16", max_diff / (max_ref + 1e-6) <= kTolF16,
         "maxdiff=" + F(max_diff) + " maxoracle=" + F(max_ref) +
             " rel=" + F(max_diff / (max_ref + 1e-6)) + " tol=" + F(kTolF16));
  max_diff = 0.0;
  max_ref = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d = std::fabs(static_cast<double>(dec[i]) -
                               static_cast<double>(dec_ref[i]));
    if (OrInf(d) > max_diff) {
      max_diff = OrInf(d);
    }
    const double a = std::fabs(static_cast<double>(dec_ref[i]));
    if (a > max_ref) {
      max_ref = a;
    }
  }
  Report(name + " decode-f16", max_diff / (max_ref + 1e-6) <= kTolF16,
         "maxdiff=" + F(max_diff) + " maxoracle=" + F(max_ref) +
             " rel=" + F(max_diff / (max_ref + 1e-6)) + " tol=" + F(kTolF16));
}

// T=2048 at one (window, pos0); 3 warmups + 10 timed, mean ms per call.
void BenchOne(std::mt19937& rng, std::uint32_t window, std::uint32_t pos0) {
  constexpr std::uint32_t kT = 2048U;
  const std::uint32_t ring = window != 0 ? 1U : 0U;
  const std::uint32_t plane_rows = window != 0 ? kWindow + kT : pos0 + kT;
  const std::string name = std::string(window != 0 ? "local" : "full") +
                           " pos0=" + std::to_string(pos0) +
                           " T=" + std::to_string(kT);
  const std::size_t q_elems = static_cast<std::size_t>(kT) * kHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(kT) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(kT) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems);
  for (float& v : q)
    v = dist(rng);
  std::vector<float> kv(plane_elems);
  for (float& v : kv)
    v = dist(rng);
  std::vector<float> r(r_elems);
  for (float& v : r)
    v = dist(rng);
  std::vector<float> bias(bias_elems);
  for (float& v : bias)
    v = dist(rng);
  std::vector<float> sinks(sink_elems);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr,
        *d_bias = nullptr, *d_sinks = nullptr, *d_out = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc bq") &&
      HipOk(hipMalloc(&d_k, plane_elems * sizeof(float)), "malloc bk") &&
      HipOk(hipMalloc(&d_v, plane_elems * sizeof(float)), "malloc bv") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc br") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc bbias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)), "malloc bsinks") &&
      HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc bout");
  if (!ok) {
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bq") &&
       HipOk(hipMemcpy(d_k, kv.data(), plane_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bk") &&
       HipOk(hipMemcpy(d_v, kv.data(), plane_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bv") &&
       HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy br") &&
       HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bbias") &&
       HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bsinks");
  hipEvent_t start = nullptr, stop = nullptr;
  if (ok) {
    ok = HipOk(hipEventCreate(&start), "event start") &&
         HipOk(hipEventCreate(&stop), "event stop");
  }
  hipStream_t stream = nullptr;
  for (int i = 0; i < 3 && ok; ++i) {
    try {
      superroc::hip::LaunchInkling2PrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, kT, pos0, plane_rows, ring, window,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL bench " << name << " warmup threw: " << e.what()
                << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  float total_ms = 0.0F;
  for (int i = 0; i < 10 && ok; ++i) {
    float ms = 0.0F;
    try {
      ok = HipOk(hipEventRecord(start, stream), "record start");
      superroc::hip::LaunchInkling2PrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, kT, pos0, plane_rows, ring, window,
          stream);
      ok = ok && HipOk(hipEventRecord(stop, stream), "record stop") &&
           HipOk(hipEventSynchronize(stop), "sync stop") &&
           HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
    } catch (const std::exception& e) {
      std::cerr << "FAIL bench " << name << " threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
    total_ms += ms;
  }
  if (start != nullptr) {
    (void)hipEventDestroy(start);
  }
  if (stop != nullptr) {
    (void)hipEventDestroy(stop);
  }
  (void)hipFree(d_q);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_out);
  if (!ok) {
    return;
  }
  std::cout << "bench " << name << " ms=" << F(total_ms / 10.0F) << "\n";
}

// Same six points through the WMMA F16 kernel; K/V are f16-rounded.
void BenchOneWmma(std::mt19937& rng, std::uint32_t window, std::uint32_t pos0) {
  constexpr std::uint32_t kT = 2048U;
  const std::uint32_t ring = window != 0 ? 1U : 0U;
  const std::uint32_t plane_rows = window != 0 ? kWindow + kT : pos0 + kT;
  const std::string name = std::string(window != 0 ? "local" : "full") +
                           " pos0=" + std::to_string(pos0) +
                           " T=" + std::to_string(kT);
  const std::size_t q_elems = static_cast<std::size_t>(kT) * kHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(kT) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(kT) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems);
  for (float& v : q)
    v = dist(rng);
  std::vector<__half> kvh(plane_elems);
  for (__half& v : kvh)
    v = __float2half(dist(rng));
  std::vector<float> r(r_elems);
  for (float& v : r)
    v = dist(rng);
  std::vector<float> bias(bias_elems);
  for (float& v : bias)
    v = dist(rng);
  std::vector<float> sinks(sink_elems);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_r = nullptr, *d_bias = nullptr, *d_sinks = nullptr,
        *d_out = nullptr;
  __half *d_k = nullptr, *d_v = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc wbq") &&
      HipOk(hipMalloc(&d_k, plane_elems * sizeof(__half)), "malloc wbk") &&
      HipOk(hipMalloc(&d_v, plane_elems * sizeof(__half)), "malloc wbv") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc wbr") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc wbbias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)),
            "malloc wbsinks") &&
      HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc wbout");
  if (!ok) {
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy wbq") &&
       HipOk(hipMemcpy(d_k, kvh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy wbk") &&
       HipOk(hipMemcpy(d_v, kvh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy wbv") &&
       HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy wbr") &&
       HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy wbbias") &&
       HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy wbsinks");
  hipEvent_t start = nullptr, stop = nullptr;
  if (ok) {
    ok = HipOk(hipEventCreate(&start), "event wstart") &&
         HipOk(hipEventCreate(&stop), "event wstop");
  }
  hipStream_t stream = nullptr;
  for (int i = 0; i < 3 && ok; ++i) {
    try {
      superroc::hip::Inkling2WmmaPrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, kT, pos0, plane_rows, ring, window,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL bench_f16 " << name << " warmup threw: " << e.what()
                << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  float total_ms = 0.0F;
  for (int i = 0; i < 10 && ok; ++i) {
    float ms = 0.0F;
    try {
      ok = HipOk(hipEventRecord(start, stream), "record wstart");
      superroc::hip::Inkling2WmmaPrefillAttention(
          d_q, d_k, d_v, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, kT, pos0, plane_rows, ring, window,
          stream);
      ok = ok && HipOk(hipEventRecord(stop, stream), "record wstop") &&
           HipOk(hipEventSynchronize(stop), "sync wstop") &&
           HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed w");
    } catch (const std::exception& e) {
      std::cerr << "FAIL bench_f16 " << name << " threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
    total_ms += ms;
  }
  if (start != nullptr) {
    (void)hipEventDestroy(start);
  }
  if (stop != nullptr) {
    (void)hipEventDestroy(stop);
  }
  (void)hipFree(d_q);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_out);
  if (!ok) {
    return;
  }
  std::cout << "bench_f16 " << name << " ms=" << F(total_ms / 10.0F) << "\n";
}

void RunP2Cases(std::mt19937& rng, bool f16) {
  for (std::uint32_t t : {1U, 17U, 300U, 2048U}) {
    for (std::uint32_t pos0 : {0U, 1000U, 5000U}) {
      const std::string name =
          "full T=" + std::to_string(t) + " pos0=" + std::to_string(pos0);
      if (f16) {
        RunCaseF16(rng, name, t, pos0, 0U, 0U, pos0 + t);
      } else {
        RunCase(rng, name, t, pos0, 0U, 0U, pos0 + t);
      }
    }
  }
  for (std::uint32_t t : {1U, 16U, 513U, 2048U}) {
    for (std::uint32_t pos0 : {0U, 900U, 3000U}) {
      const std::string name =
          "local T=" + std::to_string(t) + " pos0=" + std::to_string(pos0);
      if (f16) {
        RunCaseF16(rng, name, t, pos0, kWindow, 1U, kWindow + t);
      } else {
        RunCase(rng, name, t, pos0, kWindow, 1U, kWindow + t);
      }
    }
  }
}

// bound-loop exactness. Variant(false) vs Variant(true) on the SAME
// fixed-seed random inputs: 0 differing bytes. Trailing key steps are exact
// no-ops, so the bounded sweep must reproduce the full sweep bit for bit.
// One PASS/FAIL line per case.
void RunBoundLoopCase(std::mt19937& rng, const std::string& name,
                      std::uint32_t T, std::uint32_t pos0, std::uint32_t window,
                      std::uint32_t ring, std::uint32_t plane_rows) {
  const std::size_t q_elems = static_cast<std::size_t>(T) * kHeads * kHeadDim;
  const std::size_t kv_tok_elems =
      static_cast<std::size_t>(T) * kKvHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(T) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(T) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), kt(kv_tok_elems), vt(kv_tok_elems), r(r_elems),
      bias(bias_elems), sinks(sink_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : kt)
    v = RoundHalf(dist(rng));
  for (float& v : vt)
    v = RoundHalf(dist(rng));
  for (float& v : r)
    v = dist(rng);
  for (float& v : bias)
    v = dist(rng);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_r = nullptr,
        *d_bias = nullptr, *d_sinks = nullptr, *d_out0 = nullptr,
        *d_out1 = nullptr;
  __half *d_kh = nullptr, *d_vh = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc bq") &&
      HipOk(hipMalloc(&d_kt, kv_tok_elems * sizeof(float)), "malloc bkt") &&
      HipOk(hipMalloc(&d_vt, kv_tok_elems * sizeof(float)), "malloc bvt") &&
      HipOk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc bkh") &&
      HipOk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc bvh") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc br") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc bbias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)), "malloc bsinks") &&
      HipOk(hipMalloc(&d_out0, q_elems * sizeof(float)), "malloc bout0") &&
      HipOk(hipMalloc(&d_out1, q_elems * sizeof(float)), "malloc bout1");
  if (ok) {
    ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy bq") &&
         HipOk(hipMemcpy(d_kt, kt.data(), kv_tok_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy bkt") &&
         HipOk(hipMemcpy(d_vt, vt.data(), kv_tok_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy bvt") &&
         HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy br") &&
         HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy bbias") &&
         HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy bsinks") &&
         HipOk(hipMemset(d_kh, 0, plane_elems * sizeof(__half)), "zero bkh") &&
         HipOk(hipMemset(d_vh, 0, plane_elems * sizeof(__half)), "zero bvh");
  }
  hipStream_t stream = nullptr;
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t row = ring != 0 ? (pos0 + t) % plane_rows : pos0 + t;
    const std::size_t off = static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
    try {
      superroc::hip::LaunchInkling2KvWriteF16(d_kt + off, d_vt + off, d_kh,
                                              d_vh, kKvHeads, kHeadDim,
                                              plane_rows, row, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " kvwrite threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    try {
      superroc::hip::Inkling2WmmaPrefillAttentionVariant(
          d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_out0, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream, false);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " full threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    try {
      superroc::hip::Inkling2WmmaPrefillAttentionVariant(
          d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_out1, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream, true);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " bound threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> got0(q_elems), got1(q_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "bsync") &&
         HipOk(hipMemcpy(got0.data(), d_out0, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy bout0") &&
         HipOk(hipMemcpy(got1.data(), d_out1, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy bout1");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_kt);
  (void)hipFree(d_vt);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_out0);
  (void)hipFree(d_out1);
  if (!ok) {
    return;
  }
  std::size_t diff = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    if (std::memcmp(&got0[i], &got1[i], sizeof(float)) != 0) {
      if (diff == 0) {
        first = i;
      }
      ++diff;
    }
  }
  Report(name, diff == 0,
         "diffbytes=" + std::to_string(diff * sizeof(float)) + "/" +
             std::to_string(q_elems * sizeof(float)) +
             (diff == 0 ? ""
                        : " first=" + std::to_string(first) + " full=" +
                              F(got0[first]) + " bound=" + F(got1[first])));
}

void RunBoundLoopCases(std::mt19937& rng) {
  for (std::uint32_t t : {1U, 37U, 64U, 500U, 2048U}) {
    for (std::uint32_t pos0 : {0U, 1000U, 3000U, 30000U}) {
      RunBoundLoopCase(rng,
                       "bound global T=" + std::to_string(t) +
                           " pos0=" + std::to_string(pos0),
                       t, pos0, 0U, 0U, pos0 + t);
      RunBoundLoopCase(rng,
                       "bound window T=" + std::to_string(t) +
                           " pos0=" + std::to_string(pos0),
                       t, pos0, kWindow, 1U, kWindow + t);
    }
  }
}

// REVIEW #2 (MEDIUM): each launch guard rejects a chunk the plane cannot
// hold. The throws happen before any kernel launch, so null buffers are
// safe here. One case per guard per kernel.
void RunRejectCases() {
  auto expect_throw = [](const std::string& name, bool wmma, std::uint32_t T,
                         std::uint32_t pos0, std::uint32_t plane_rows,
                         std::uint32_t ring) {
    bool threw = false;
    try {
      if (wmma) {
        superroc::hip::Inkling2WmmaPrefillAttention(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            kHeads, kKvHeads, kHeadDim, kRelDims, kExtent, T, pos0, plane_rows,
            ring, kWindow, nullptr);
      } else {
        superroc::hip::LaunchInkling2PrefillAttention(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            kHeads, kKvHeads, kHeadDim, kRelDims, kExtent, T, pos0, plane_rows,
            ring, kWindow, nullptr);
      }
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Report(name, threw, threw ? "rejected" : "NOT rejected");
  };
  // ring==0 needs plane_rows >= pos0+T: 100 < 100+16 rejects.
  expect_throw("reject f32 full overrun", false, 16U, 100U, 100U, 0U);
  // ring!=0 needs plane_rows >= window+T: 1024 < 1024+16 rejects.
  expect_throw("reject f32 ring overrun", false, 16U, 900U, kWindow, 1U);
  expect_throw("reject wmma full overrun", true, 16U, 100U, 100U, 0U);
  expect_throw("reject wmma ring overrun", true, 16U, 900U, kWindow, 1U);
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_prefill_attention_test: no HIP device; skipping\n";
    return 77;
  }
  const std::string arg = argc > 1 ? std::string(argv[1]) : "";
  std::mt19937 rng(20261122);
  if (arg == "--tiny") {
    // Smallest case alone first (per the 00:32Z ruling): one WMMA prefill
    // plus its decode-F16 check, no other GPU work in the ticket.
    RunCaseF16(rng, "full T=1 pos0=0", 1, 0, 0U, 0U, 1);
    return g_fail;
  }
  if (arg == "--bench") {
    for (std::uint32_t pos0 : {0U, 4096U, 30720U}) {
      BenchOne(rng, 0U, pos0);
    }
    for (std::uint32_t pos0 : {0U, 4096U, 30720U}) {
      BenchOne(rng, kWindow, pos0);
    }
    for (std::uint32_t pos0 : {0U, 4096U, 30720U}) {
      BenchOneWmma(rng, 0U, pos0);
    }
    for (std::uint32_t pos0 : {0U, 4096U, 30720U}) {
      BenchOneWmma(rng, kWindow, pos0);
    }
    return g_fail;
  }
  RunRejectCases();
  RunP2Cases(rng, false);
  RunP2Cases(rng, true);
  RunBoundLoopCases(rng);
  if (g_fail == 0) {
    std::cout << "inkling2_prefill_attention_test ALL PASS\n";
  }
  return g_fail;
}
#endif
