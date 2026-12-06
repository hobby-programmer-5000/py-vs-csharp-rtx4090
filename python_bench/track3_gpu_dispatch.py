#!/usr/bin/env python3
"""
Track 3 (GPU Tiny Kernel Dispatch Latency):
Measures CPU->GPU host kernel launch overhead when firing 10,000 tiny ops on N=1024 float32 GPU vectors.
Compares:
  - PyTorch CUDA Eager (individual Python dispatches)
  - PyTorch CUDA Graph (captured replay — shows how Python eliminates host dispatch!)
  - CuPy RawKernel (individual launches)
  - Numba CUDA (individual launches)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bench_utils import BenchRecord, run_bench, save_results

try:
    import cupy as cp
except ImportError:
    cp = None

try:
    from numba import cuda as nb_cuda
except ImportError:
    nb_cuda = None


TINY_N = 1024
STEPS = 10_000
ALPHA = 0.9999
BETA = 0.0001


if nb_cuda is not None:
    @nb_cuda.jit
    def _nb_tiny_step(x, y, a, b):
        i = nb_cuda.grid(1)
        if i < x.size:
            y[i] = x[i] * a + b


CUPY_TINY_SRC = r"""
extern "C" __global__
void tiny_step(const float* __restrict__ x, float* __restrict__ y, float a, float b, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) y[i] = x[i] * a + b;
}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "py_track3_gpu_dispatch.json")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 3.")

    print(f"=== [Python] Track 3: Tiny GPU Kernel Dispatch ({STEPS:,} launches, N={TINY_N}) ===")
    records: list[BenchRecord] = []
    sync_torch = torch.cuda.synchronize

    init_np = np.linspace(0.0, 2.0, TINY_N, dtype=np.float32)
    init_gpu = torch.from_numpy(init_np).cuda()

    # 1) PyTorch Eager (10,000 steps = 20,000 tiny op dispatches from Python)
    def run_torch_eager() -> str:
        buf = init_gpu.clone()
        for _ in range(STEPS):
            buf.mul_(ALPHA).add_(BETA)
        return f"mean={float(buf.mean().item()):.5f}"

    records.append(run_bench(
        track="Track3_GPU_Dispatch",
        workload="3A_tiny_launch_10k_steps",
        implementation="Python PyTorch Eager (20k ops)",
        fn=run_torch_eager,
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=STEPS,
        throughput_unit="steps/s",
        torch_mod=torch,
        notes="10k steps of x = x*0.9999 + 0.0001 on N=1024 GPU vector",
    ))

    # 2) PyTorch CUDA Graph (capture 10,000 steps once, then replay!)
    static_buf = init_gpu.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            static_buf.mul_(ALPHA).add_(BETA)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    static_buf.copy_(init_gpu)
    with torch.cuda.graph(g):
        for _ in range(STEPS):
            static_buf.mul_(ALPHA).add_(BETA)
    sync_torch()

    def run_torch_cudagraph() -> str:
        static_buf.copy_(init_gpu)
        g.replay()
        return f"mean={float(static_buf.mean().item()):.5f}"

    records.append(run_bench(
        track="Track3_GPU_Dispatch",
        workload="3A_tiny_launch_10k_steps",
        implementation="Python PyTorch CUDA Graph",
        fn=run_torch_cudagraph,
        sync_fn=sync_torch,
        warmups=2,
        repeats=args.repeats,
        throughput_items=STEPS,
        throughput_unit="steps/s",
        torch_mod=torch,
        notes="Eliminates per-op Python host launch overhead via CUDA Graph replay",
    ))

    # 3) CuPy RawKernel (10,000 single-kernel launches)
    if cp is not None:
        tiny_k = cp.RawKernel(CUPY_TINY_SRC, "tiny_step")
        init_cp = cp.asarray(init_np)
        buf_a = cp.empty_like(init_cp)
        buf_b = cp.empty_like(init_cp)
        tpb = 256
        bpg = (TINY_N + tpb - 1) // tpb
        a_f = np.float32(ALPHA)
        b_f = np.float32(BETA)

        def run_cupy_launch() -> str:
            buf_a[...] = init_cp
            cur, nxt = buf_a, buf_b
            for _ in range(STEPS):
                tiny_k((bpg,), (tpb,), (cur, nxt, a_f, b_f, TINY_N))
                cur, nxt = nxt, cur
            cp.cuda.Stream.null.synchronize()
            return f"mean={float(cp.mean(cur).item()):.5f}"

        records.append(run_bench(
            track="Track3_GPU_Dispatch",
            workload="3A_tiny_launch_10k_steps",
            implementation="Python CuPy RawKernel (10k)",
            fn=run_cupy_launch,
            sync_fn=cp.cuda.Stream.null.synchronize,
            warmups=2,
            repeats=args.repeats,
            throughput_items=STEPS,
            throughput_unit="steps/s",
        ))

    # 4) Numba CUDA (10,000 single-kernel launches)
    if nb_cuda is not None:
        init_nb = nb_cuda.to_device(init_np)
        nb_a = nb_cuda.device_array(TINY_N, dtype=np.float32)
        nb_b = nb_cuda.device_array(TINY_N, dtype=np.float32)
        tpb = 256
        bpg = (TINY_N + tpb - 1) // tpb

        def run_numba_launch() -> str:
            nb_a.copy_to_device(init_nb)
            cur, nxt = nb_a, nb_b
            for _ in range(STEPS):
                _nb_tiny_step[bpg, tpb](cur, nxt, np.float32(ALPHA), np.float32(BETA))
                cur, nxt = nxt, cur
            nb_cuda.synchronize()
            return f"mean={float(cur.copy_to_host().mean()):.5f}"

        records.append(run_bench(
            track="Track3_GPU_Dispatch",
            workload="3A_tiny_launch_10k_steps",
            implementation="Python Numba CUDA (10k)",
            fn=run_numba_launch,
            sync_fn=nb_cuda.synchronize,
            warmups=2,
            repeats=args.repeats,
            throughput_items=STEPS,
            throughput_unit="steps/s",
        ))

    save_results(args.out, records, meta={"gpu": torch.cuda.get_device_name(0), "steps": STEPS, "vector_n": TINY_N})


if __name__ == "__main__":
    main()
