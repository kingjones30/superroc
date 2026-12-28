# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# From AMD's example programming_examples/ml/block_datatypes/
# gemm_asymmetric_tile_buffering/config3/n32_core.py (mlir-aie). Changed by
# Super ROC: the rows M and the width K of a run are parameters that its
# instruction stream writes, so one image serves every shape.
"""C = A * B on 32 cores (8 columns, 4 rows), M x K by K x 1024.

A core computes a 128 x 128 tile of C at a time from 64 values of K after the
other. All numbers stand in groups of eight with one exponent (bfp16ebs8), in the
order that src/npu/qwen_codecs.hpp describes.

Always give --dev npu2: without it the library asks the machine for its NPU.
"""

import argparse
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorTiler2D
from aie.iron import (
    Buffer,
    CompileTime,
    ExternalFunction,
    In,
    Kernel,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
)
from aie.iron.controlflow import range_
from aie.utils.hostruntime.argparse import add_compile_args, device_from_args
from aie.utils.hostruntime.cli import run_design_cli

KERNEL = Path(__file__).resolve().parent / "gemm_kernel.cc"

COLUMNS, ROWS = 8, 4  # of cores
TILE_M, TILE_K, TILE_N = 128, 64, 128
PIECES = 4  # of A for one piece of B
IN_FLIGHT = 4  # blocks of 512 rows whose transfers are queued at once


def groups(*shape):
    return np.ndarray[shape, np.dtype[v8bfp16ebs8]]


@iron.jit(aiecc_flags=["--dynamic-objFifos"])
def gemm_array(
    A: In,
    B: In,
    C: Out,
    *,
    M: CompileTime[int] = 4096,
    K: CompileTime[int] = 5120,
    N: CompileTime[int] = 1024,
):
    # A tile of 64 values (8 groups) is one element of the type below.
    a_l2 = groups(TILE_M, TILE_K // 8)
    a_l1 = groups(TILE_M // PIECES, TILE_K // 8)
    b_tile = groups(TILE_K, TILE_N // 8)
    c_l1 = groups(TILE_M, TILE_N // 8)
    c_l2 = groups(ROWS * TILE_M, TILE_N // 8)

    matmul = ExternalFunction(
        "matmul_vectorized_bfp16",
        object_file_name="gemm_kernel.o",
        source_file=str(KERNEL),
        arg_types=[a_l1, b_tile, c_l1],
    )
    # One object file: they share the second half of C.
    zero = Kernel("zero_kernel", "gemm_kernel.o", [c_l1])
    finish = Kernel("finish_kernel", "gemm_kernel.o", [c_l1])

    a_in = [ObjectFifo(a_l2, name=f"A_in_{r}", depth=2) for r in range(ROWS)]
    a_core = [
        f.cons().forward(obj_type=a_l1, name=f"A_core_{r}", depth=2)
        for r, f in enumerate(a_in)
    ]
    b_in = [ObjectFifo(b_tile, name=f"B_in_{c}", depth=2) for c in range(COLUMNS)]
    b_core = [
        f.cons().forward(obj_type=b_tile, name=f"B_core_{c}", depth=2)
        for c, f in enumerate(b_in)
    ]
    c_out = [ObjectFifo(c_l2, name=f"C_out_{c}", depth=2) for c in range(COLUMNS)]
    c_core = [
        f.prod().join(
            [TILE_M * TILE_N // 8 * r for r in range(ROWS)],
            obj_types=[c_l1] * ROWS,
            names=[f"C_core_{c}_{r}" for r in range(ROWS)],
            depths=[1] * ROWS,
        )
        for c, f in enumerate(c_out)
    ]

    # What a run's instruction stream tells every core: how many steps of K a
    # tile of C has after its first one.
    shape = [
        Buffer(
            np.ndarray[(1,), np.dtype[np.int32]],
            name=f"shape_{r}_{c}",
            use_write_rtp=True,
        )
        for r in range(ROWS)
        for c in range(COLUMNS)
    ]

    def core(in_a, in_b, out_c, run, zero, matmul, finish):
        c = out_c.acquire(1)
        zero(c)
        # The number is read when the tile's first piece of B is there: the
        # stream writes it before it starts the transfers. A start signal does
        # not do: a core passed it early and went on with the width of the run
        # before.
        b = in_b.acquire(1)
        steps = run[0]
        for _ in range(PIECES):
            a = in_a.acquire(1)
            matmul(a, b, c)
            in_a.release(1)
        in_b.release(1)
        for _ in range_(steps):
            b = in_b.acquire(1)
            for _ in range(PIECES):
                a = in_a.acquire(1)
                matmul(a, b, c)
                in_a.release(1)
            in_b.release(1)
        finish(c)
        out_c.release(1)

    workers = [
        Worker(
            core,
            [
                a_core[r].cons(),
                b_core[c].cons(),
                c_core[c][r].prod(),
                shape[r * COLUMNS + c],
                zero,
                matmul,
                finish,
            ],
            stack_size=0x400,
            # The second half of C and the counter stand outside the stack.
            data_size=TILE_M * TILE_N // 2 * 2 + 64,
        )
        for r in range(ROWS)
        for c in range(COLUMNS)
    ]

    def tiles_of(values, tile):
        return TensorTiler2D.group_tiler((1, values // 8), (1, tile // 8), (1, 1))

    a_taps = tiles_of(M * K, TILE_M * K)
    b_taps = tiles_of(K * N, TILE_N * K)
    c_taps = tiles_of(M * N, ROWS * TILE_M * TILE_N)
    blocks = [
        (row, column)
        for row in range(M // TILE_M // ROWS)
        for column in range(N // TILE_N // COLUMNS)
    ]

    def sequence(a, b, c, a_to, b_to, c_from):
        for s in shape:
            s[0] = K // TILE_K - 1
        open_groups = []
        for i, (row, column) in enumerate(blocks):
            if len(open_groups) == IN_FLIGHT:
                open_groups.pop(0).finish()
            group = TaskGroup()
            open_groups.append(group)
            for r in range(ROWS):
                a_to[r].fill(a, tap=a_taps[row * ROWS + r], group=group, wait=False)
            for x in range(COLUMNS):
                b_to[x].fill(
                    b, tap=b_taps[column * COLUMNS + x], group=group, wait=False
                )
            for x in range(COLUMNS):
                c_from[x].drain(
                    c, tap=c_taps[i * COLUMNS + x], group=group, wait=True
                )
        for group in open_groups:
            group.finish()

    return Program(
        iron.get_current_device(),
        Runtime(
            sequence,
            [
                groups(M * K // 8),
                groups(K * N // 8),
                groups(M * N // 8),
                [f.prod() for f in a_in],
                [f.prod() for f in b_in],
                [f.cons() for f in c_out],
            ],
        ),
        workers=workers,
    ).resolve_program()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_compile_args(p)
    p.add_argument("-M", type=int, default=4096, help="rows, a multiple of 512")
    p.add_argument("-K", type=int, default=5120, help="a multiple of 64")
    p.add_argument("-N", type=int, default=1024, help="a multiple of 1024")
    opts = p.parse_args()
    if opts.dev is None:
        p.error("--dev npu2 is needed")
    if opts.M % 512 or opts.K % TILE_K or opts.N % 1024:
        p.error("not a shape of whole tiles")
    run_design_cli(
        gemm_array,
        opts,
        compile_kwargs=lambda o: {"M": o.M, "K": o.K, "N": o.N},
        device=lambda o: device_from_args(o, n_cols=None),
    )


if __name__ == "__main__":
    main()
