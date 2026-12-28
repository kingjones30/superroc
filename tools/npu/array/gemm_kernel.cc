// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// From AMD's example programming_examples/ml/block_datatypes/
// gemm_asymmetric_tile_buffering/config3/mm_bfp_mixed.cc (mlir-aie). Changed by
// Super ROC: the result is converted by a function of its own, which the core
// calls when it has added all steps, so that the number of steps is not compiled
// in.
//
// One core's part of C = A * B. A comes in 32 x 64 pieces, four of them for one
// 64 x 128 piece of B, and C is 128 x 128. C is added up in bf16: its first half
// stands in the output buffer, the second in a buffer here, and Finish writes
// both as groups of eight values with one exponent.

#include <aie_api/aie.hpp>

template <typename T, unsigned N, aie_dm_resource R>
using InBufStream = aie::block_vector_restrict_input_buffer_stream<T, N, R>;
template <typename T, unsigned N, aie_dm_resource R>
using OutBufStream = aie::block_vector_output_buffer_stream<T, N, R>;

constexpr int rho = 4;
constexpr int m = 128 / rho;
constexpr int k = 64;
constexpr int n = 128;

// One product of the vector unit: r x s by s x t gives r x t. C stands in blocks
// of 2r x 2t, four r x t parts one after the other.
constexpr int r = 8;
constexpr int s = 8;
constexpr int t = 8;

constexpr int vec = 64;
constexpr int half = m * rho * n / 2;

alignas(aie::vector_decl_align) bfloat16 c_second_half[half];

extern "C" {

// Which quarter of C the next call adds to.
static int quarter = 0;

void matmul_vectorized_bfp16(bfp16ebs8 *__restrict pA_in,
                             bfp16ebs8 *__restrict pB_in,
                             bfp16ebs8 *__restrict pC_bfp16) {
  event0();
  // The compiler's default for conversions is to round down.
  aie::set_rounding(aie::rounding_mode::conv_even);

  using AStream = InBufStream<bfp16ebs8, r * s, aie_dm_resource::a>;
  using BStream = InBufStream<bfp16ebs8, s * t, aie_dm_resource::b>;
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  using MMUL = aie::mmul<r, s, t, bfp16ebs8>;

  const bfp16ebs8 *pA_base = (const bfp16ebs8 *)pA_in;

  bfloat16 *const pC_sel = (quarter < 2)
                               ? (bfloat16 *)pC_bfp16 + quarter * (m * n)
                               : c_second_half + (quarter - 2) * (m * n);
  quarter = (quarter == rho - 1) ? 0 : quarter + 1;
  CPtr const pC_base = (CPtr)pC_sel;

  for (int br = 0; br < m / (2 * r); br++) {
    BStream b_stream(pB_in);
    {
      CPtr pC = pC_base + br * (n / (2 * t)) * (4 * r * t);

      aie::vector<bfloat16, r * t> c0 = aie::load_v<r * t>(pC);
      aie::vector<bfloat16, r * t> c1 = aie::load_v<r * t>(pC + r * t);
      for (int blk = 0; blk < n / (2 * t); blk++) {
        CPtr pCb = pC + blk * (4 * r * t);
        CPtr pNext = (blk < n / (2 * t) - 1) ? pCb + 4 * r * t : pCb;

        MMUL acc0((aie::accum<accfloat, r * t>(c0)));
        MMUL acc1((aie::accum<accfloat, r * t>(c1)));
        MMUL acc2(
            (aie::accum<accfloat, r * t>(aie::load_v<r * t>(pCb + 2 * r * t))));
        MMUL acc3(
            (aie::accum<accfloat, r * t>(aie::load_v<r * t>(pCb + 3 * r * t))));

        // The next block's first two parts, loaded while this one computes.
        c0 = aie::load_v<r * t>(pNext);
        c1 = aie::load_v<r * t>(pNext + r * t);

        // Every block reads the same rows of A again.
        AStream a_stream(pA_base);
        a_stream.seek(br * (2 * k / s));

        // Two parts of A and two of B, four products. Where the stream of B has
        // to be filled, B comes first.
        auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
          aie::block_vector<bfp16ebs8, r * s> A0, A1;
          aie::block_vector<bfp16ebs8, s * t> B0, B1;
          if constexpr (BFILL) {
            B0 = b_stream.pop();
            B1 = b_stream.pop();
            A0 = a_stream.pop();
            A1 = a_stream.pop();
          } else {
            A0 = a_stream.pop();
            A1 = a_stream.pop();
            B0 = b_stream.pop();
            B1 = b_stream.pop();
          }
          acc0.mac(A0, aie::op_transpose(B0));
          acc1.mac(A0, aie::op_transpose(B1));
          acc2.mac(A1, aie::op_transpose(B0));
          acc3.mac(A1, aie::op_transpose(B1));
        };
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();

        aie::store_v(pCb, acc0.template to_vector<bfloat16>());
        aie::store_v(pCb + r * t, acc1.template to_vector<bfloat16>());
        aie::store_v(pCb + 2 * r * t, acc2.template to_vector<bfloat16>());
        aie::store_v(pCb + 3 * r * t, acc3.template to_vector<bfloat16>());
      }
    }
  }
  event1();
}

// Both halves of C as groups of eight with one exponent, the first in its own
// place: 128 bytes are read for every 72 written, so the reads stay ahead.
void finish_kernel(bfp16ebs8 *__restrict pC) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  OutBufStream<bfp16ebs8, r * t, aie_dm_resource::c> out(pC);
  CPtr first = (CPtr)pC;
  for (int i = 0; i < half / vec; i++) {
    aie::accum<accfloat, vec> v(aie::load_v<vec>(first + i * vec));
    out.push(v.template to_vector<bfp16ebs8>());
  }
  CPtr second = (CPtr)c_second_half;
  for (int i = 0; i < half / vec; i++) {
    aie::accum<accfloat, vec> v(aie::load_v<vec>(second + i * vec));
    out.push(v.template to_vector<bfp16ebs8>());
  }
}

void zero_kernel(bfp16ebs8 *__restrict pC) {
  // Each C tile starts with the first 32 rows, even if the loader
  // left .bss untouched or a previous run stopped midway.
  quarter = 0;
  const aie::vector<bfloat16, vec> zeros = aie::zeros<bfloat16, vec>();
  bfloat16 __aie_dm_resource_c *__restrict first =
      (bfloat16 __aie_dm_resource_c *)pC;
  for (int i = 0; i < half / vec; i++)
    aie::store_v(first + i * vec, zeros);
  bfloat16 *__restrict second = c_second_half;
  for (int i = 0; i < half / vec; i++)
    aie::store_v(second + i * vec, zeros);
}
}
