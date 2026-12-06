#!/usr/bin/env python3
"""
Track 2 (GPU Custom Kernels): Triton vs Numba CUDA vs CuPy RawKernel vs PyTorch Baseline
- 2A: Black-Scholes Option Pricing (10M FP32 options, compute-bound math kernel, identical A&S 7.1.26 norm_cdf)
- 2B: 2D 5x5 Gaussian Convolution (4096x4096 FP32 image, stencil memory-bound kernel)
- 2C: Batch Cosine Similarity (32 x 200k x 768 dot products on GPU)
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bench_utils import BenchRecord, make_gpu_l2_flusher, run_bench, save_results

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

try:
    import cupy as cp
except ImportError:
    cp = None

try:
    from numba import cuda as nb_cuda
except ImportError:
    nb_cuda = None


# 5x5 Gaussian weights (sum = 256 -> normalized)
GAUSS_5X5 = np.array(
    [
        [1, 4, 6, 4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1, 4, 6, 4, 1],
    ],
    dtype=np.float32,
) / np.float32(256.0)


def load_black_scholes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        (n,) = struct.unpack("<i", f.read(4))
        raw = np.frombuffer(f.read(), dtype=np.float32)
    return (
        raw[0:n].copy(),
        raw[n : 2 * n].copy(),
        raw[2 * n : 3 * n].copy(),
        raw[3 * n : 4 * n].copy(),
        raw[4 * n : 5 * n].copy(),
    )


def load_f32_matrix(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        h, w = struct.unpack("<ii", f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(h, w).copy()


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), np.float32(1e-12))
    return (mat / norms).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 2A. Black-Scholes (identical A&S 7.1.26 polynomial CDF across Python & C#)
# ---------------------------------------------------------------------------
def bs_pytorch(S, K, T, r, v):
    inv_sqrt2 = 0.7071067811865475
    sqrt_t = torch.sqrt(T)
    d1 = (torch.log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t

    def ncdf(x):
        ax = torch.abs(x) * inv_sqrt2
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        erfc_ax = poly * torch.exp(-ax * ax)
        return torch.where(x >= 0.0, 1.0 - 0.5 * erfc_ax, 0.5 * erfc_ax)

    return S * ncdf(d1) - K * torch.exp(-r * T) * ncdf(d2)


if triton is not None:
    @triton.jit
    def _triton_bs_kernel(S_ptr, K_ptr, T_ptr, r_ptr, v_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        S = tl.load(S_ptr + offs, mask=mask, other=1.0)
        K = tl.load(K_ptr + offs, mask=mask, other=1.0)
        T = tl.load(T_ptr + offs, mask=mask, other=1.0)
        r = tl.load(r_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.2)

        sqrt_t = tl.sqrt(T)
        d1 = (tl.log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt_t)
        d2 = d1 - v * sqrt_t

        ax1 = tl.abs(d1) * 0.7071067811865475
        t1 = 1.0 / (1.0 + 0.3275911 * ax1)
        p1 = t1 * (0.254829592 + t1 * (-0.284496736 + t1 * (1.421413741 + t1 * (-1.453152027 + t1 * 1.061405429))))
        e1 = p1 * tl.exp(-ax1 * ax1)
        c1 = tl.where(d1 >= 0.0, 1.0 - 0.5 * e1, 0.5 * e1)

        ax2 = tl.abs(d2) * 0.7071067811865475
        t2 = 1.0 / (1.0 + 0.3275911 * ax2)
        p2 = t2 * (0.254829592 + t2 * (-0.284496736 + t2 * (1.421413741 + t2 * (-1.453152027 + t2 * 1.061405429))))
        e2 = p2 * tl.exp(-ax2 * ax2)
        c2 = tl.where(d2 >= 0.0, 1.0 - 0.5 * e2, 0.5 * e2)

        call = S * c1 - K * tl.exp(-r * T) * c2
        tl.store(out_ptr + offs, call, mask=mask)

    @triton.jit
    def _triton_conv5x5_kernel(inp_ptr, out_ptr, H, W, BLOCK_Y: tl.constexpr, BLOCK_X: tl.constexpr):
        py = tl.program_id(0)
        px = tl.program_id(1)
        ys = py * BLOCK_Y + tl.arange(0, BLOCK_Y)
        xs = px * BLOCK_X + tl.arange(0, BLOCK_X)
        y_grid = ys[:, None]
        x_grid = xs[None, :]
        valid = (y_grid >= 2) & (y_grid < H - 2) & (x_grid >= 2) & (x_grid < W - 2)

        # Unrolled 5x5 Gaussian weights (1,4,6,4,1 outer product / 256)
        acc = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.float32)
        for dy in tl.static_range(-2, 3):
            wy = 1.0 if (dy == -2 or dy == 2) else (4.0 if (dy == -1 or dy == 1) else 6.0)
            for dx in tl.static_range(-2, 3):
                wx = 1.0 if (dx == -2 or dx == 2) else (4.0 if (dx == -1 or dx == 1) else 6.0)
                val = tl.load(inp_ptr + (y_grid + dy) * W + (x_grid + dx), mask=valid, other=0.0)
                acc += val * (wy * wx * (1.0 / 256.0))
        tl.store(out_ptr + y_grid * W + x_grid, acc, mask=valid)

    @triton.jit
    def _triton_cosine_kernel(C_ptr, Q_ptr, Out_ptr, N, Q_CNT, D: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_q = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(0, D, 64):
            offs_k = k + tl.arange(0, 64)
            q_tile = tl.load(Q_ptr + pid_q * D + offs_k)
            c_tile = tl.load(C_ptr + offs_n[:, None] * D + offs_k[None, :], mask=mask_n[:, None], other=0.0)
            acc += tl.sum(c_tile * q_tile[None, :], axis=1)
        tl.store(Out_ptr + pid_q * N + offs_n, acc, mask=mask_n)


if nb_cuda is not None:
    @nb_cuda.jit
    def _numba_bs_kernel(S, K, T, r, v, out):
        i = nb_cuda.grid(1)
        if i < S.size:
            s_i = S[i]
            k_i = K[i]
            t_i = T[i]
            r_i = r[i]
            v_i = v[i]
            sqrt_t = math.sqrt(t_i)
            d1 = (math.log(s_i / k_i) + (r_i + 0.5 * v_i * v_i) * t_i) / (v_i * sqrt_t)
            d2 = d1 - v_i * sqrt_t

            ax1 = abs(d1) * 0.7071067811865475
            tt1 = 1.0 / (1.0 + 0.3275911 * ax1)
            p1 = tt1 * (0.254829592 + tt1 * (-0.284496736 + tt1 * (1.421413741 + tt1 * (-1.453152027 + tt1 * 1.061405429))))
            e1 = p1 * math.exp(-ax1 * ax1)
            c1 = (1.0 - 0.5 * e1) if d1 >= 0.0 else (0.5 * e1)

            ax2 = abs(d2) * 0.7071067811865475
            tt2 = 1.0 / (1.0 + 0.3275911 * ax2)
            p2 = tt2 * (0.254829592 + tt2 * (-0.284496736 + tt2 * (1.421413741 + tt2 * (-1.453152027 + tt2 * 1.061405429))))
            e2 = p2 * math.exp(-ax2 * ax2)
            c2 = (1.0 - 0.5 * e2) if d2 >= 0.0 else (0.5 * e2)

            out[i] = s_i * c1 - k_i * math.exp(-r_i * t_i) * c2

    @nb_cuda.jit
    def _numba_conv5x5_kernel(inp, out, H, W):
        x, y = nb_cuda.grid(2)
        if 2 <= y < H - 2 and 2 <= x < W - 2:
            acc = 0.0
            for dy in range(-2, 3):
                wy = 1.0 if (dy == -2 or dy == 2) else (4.0 if (dy == -1 or dy == 1) else 6.0)
                for dx in range(-2, 3):
                    wx = 1.0 if (dx == -2 or dx == 2) else (4.0 if (dx == -1 or dx == 1) else 6.0)
                    acc += inp[y + dy, x + dx] * (wy * wx * (1.0 / 256.0))
            out[y, x] = acc


CUPY_BS_SRC = r"""
__device__ static inline float ncdf_as(float x) {
    float ax = fabsf(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float e = p * expf(-ax * ax);
    return x >= 0.0f ? (1.0f - 0.5f * e) : (0.5f * e);
}

extern "C" __global__
void bs_kernel(const float* __restrict__ S, const float* __restrict__ K,
               const float* __restrict__ T, const float* __restrict__ r,
               const float* __restrict__ v, float* __restrict__ out, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float s_i = S[i], k_i = K[i], t_i = T[i], r_i = r[i], v_i = v[i];
    float sqrt_t = sqrtf(t_i);
    float d1 = (logf(s_i / k_i) + (r_i + 0.5f * v_i * v_i) * t_i) / (v_i * sqrt_t);
    float d2 = d1 - v_i * sqrt_t;
    out[i] = s_i * ncdf_as(d1) - k_i * expf(-r_i * t_i) * ncdf_as(d2);
}
"""

CUPY_CONV_SRC = r"""
extern "C" __global__
void conv5x5_kernel(const float* __restrict__ inp, float* __restrict__ out, int H, int W) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (y < 2 || y >= H - 2 || x < 2 || x >= W - 2) return;
    const float w[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        float wy = w[dy + 2];
        #pragma unroll
        for (int dx = -2; dx <= 2; ++dx) {
            acc += inp[(y + dy) * W + (x + dx)] * (wy * w[dx + 2] * (1.0f / 256.0f));
        }
    }
    out[y * W + x] = acc;
}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "py_track2_gpu_kernel.json")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 2.")

    print(f"=== [Python] Track 2: Custom GPU Kernels on {torch.cuda.get_device_name(0)} (256MB L2 flush + cuda.Event) ===")
    records: list[BenchRecord] = []
    sync_torch = torch.cuda.synchronize
    flush_l2 = make_gpu_l2_flusher(torch, size_mb=256)

    # --- 2A. Black-Scholes ---
    S_np, K_np, T_np, r_np, v_np = load_black_scholes(args.data_dir / "bs_inputs.bin")
    n_opt = len(S_np)
    S_t = torch.from_numpy(S_np).cuda()
    K_t = torch.from_numpy(K_np).cuda()
    T_t = torch.from_numpy(T_np).cuda()
    r_t = torch.from_numpy(r_np).cuda()
    v_t = torch.from_numpy(v_np).cuda()
    out_t = torch.empty_like(S_t)

    def run_bs_torch():
        y = bs_pytorch(S_t, K_t, T_t, r_t, v_t)
        return y

    bs_ref_mean = float(run_bs_torch().mean().item())
    sync_torch()

    records.append(run_bench(
        track="Track2_GPU_Kernel",
        workload="2A_black_scholes_10M",
        implementation="Python PyTorch Eager CUDA",
        fn=lambda: (bs_pytorch(S_t, K_t, T_t, r_t, v_t), f"mean={bs_ref_mean:.5f}")[1],
        sync_fn=sync_torch,
        pre_iter_fn=flush_l2,
        use_cuda_events=True,
        warmups=5,
        repeats=args.repeats,
        throughput_items=n_opt,
        throughput_unit="opts/s",
        torch_mod=torch,
    ))

    bs_compiled = torch.compile(bs_pytorch)
    bs_comp_mean = float(bs_compiled(S_t, K_t, T_t, r_t, v_t).mean().item())
    sync_torch()
    records.append(run_bench(
        track="Track2_GPU_Kernel",
        workload="2A_black_scholes_10M",
        implementation="Python PyTorch torch.compile",
        fn=lambda: (bs_compiled(S_t, K_t, T_t, r_t, v_t), f"mean={bs_comp_mean:.5f}")[1],
        sync_fn=sync_torch,
        pre_iter_fn=flush_l2,
        use_cuda_events=True,
        warmups=5,
        repeats=args.repeats,
        throughput_items=n_opt,
        throughput_unit="opts/s",
        torch_mod=torch,
        notes="Steady-state after compile; L2 flushed + cuda.Event",
    ))

    if triton is not None:
        grid = (triton.cdiv(n_opt, 1024),)
        _triton_bs_kernel[grid](S_t, K_t, T_t, r_t, v_t, out_t, n_opt, BLOCK=1024)
        tr_bs_mean = float(out_t.mean().item())
        sync_torch()

        def run_bs_triton():
            _triton_bs_kernel[grid](S_t, K_t, T_t, r_t, v_t, out_t, n_opt, BLOCK=1024)
            return f"mean={tr_bs_mean:.5f}"

        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2A_black_scholes_10M",
            implementation="Python Triton Custom Kernel",
            fn=run_bs_triton,
            sync_fn=sync_torch,
            pre_iter_fn=flush_l2,
            use_cuda_events=True,
            warmups=5,
            repeats=args.repeats,
            throughput_items=n_opt,
            throughput_unit="opts/s",
            torch_mod=torch,
        ))

    if nb_cuda is not None:
        S_nb, K_nb, T_nb, r_nb, v_nb = map(nb_cuda.to_device, (S_np, K_np, T_np, r_np, v_np))
        out_nb = nb_cuda.device_array(n_opt, dtype=np.float32)
        tpb = 256
        bpg = (n_opt + tpb - 1) // tpb

        _numba_bs_kernel[bpg, tpb](S_nb, K_nb, T_nb, r_nb, v_nb, out_nb)
        nb_mean = float(out_nb.copy_to_host().mean())
        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2A_black_scholes_10M",
            implementation="Python Numba CUDA Kernel",
            fn=lambda: (_numba_bs_kernel[bpg, tpb](S_nb, K_nb, T_nb, r_nb, v_nb, out_nb), f"mean={nb_mean:.5f}")[1],
            sync_fn=nb_cuda.synchronize,
            pre_iter_fn=flush_l2,
            warmups=5,
            repeats=args.repeats,
            throughput_items=n_opt,
            throughput_unit="opts/s",
        ))

    if cp is not None:
        S_cp, K_cp, T_cp, r_cp, v_cp = map(cp.asarray, (S_np, K_np, T_np, r_np, v_np))
        out_cp = cp.empty_like(S_cp)
        bs_raw = cp.RawKernel(CUPY_BS_SRC, "bs_kernel", options=("--std=c++17", "--use_fast_math"))
        tpb = 256
        bpg = (n_opt + tpb - 1) // tpb
        bs_raw((bpg,), (tpb,), (S_cp, K_cp, T_cp, r_cp, v_cp, out_cp, n_opt))
        cp_mean = float(cp.mean(out_cp).item())

        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2A_black_scholes_10M",
            implementation="Python CuPy RawKernel (CUDA C)",
            fn=lambda: (bs_raw((bpg,), (tpb,), (S_cp, K_cp, T_cp, r_cp, v_cp, out_cp, n_opt)), f"mean={cp_mean:.5f}")[1],
            sync_fn=cp.cuda.Stream.null.synchronize,
            pre_iter_fn=flush_l2,
            warmups=5,
            repeats=args.repeats,
            throughput_items=n_opt,
            throughput_unit="opts/s",
            notes="Compiled with --use_fast_math; 256MB L2 flush",
        ))

    # --- 2B. 2D 5x5 Gaussian Convolution (4096 x 4096) ---
    img_np = load_f32_matrix(args.data_dir / "image_2d.bin")
    H, W = img_np.shape
    pixels = (H - 4) * (W - 4)
    img_t = torch.from_numpy(img_np).cuda()
    out_img_t = torch.zeros_like(img_t)
    w_t = torch.from_numpy(GAUSS_5X5).cuda().view(1, 1, 5, 5)
    img_4d = img_t.view(1, 1, H, W)

    conv_ref = F.conv2d(img_4d, w_t, padding=0)
    conv_ref_mean = float(conv_ref.mean().item())
    sync_torch()

    records.append(run_bench(
        track="Track2_GPU_Kernel",
        workload="2B_conv2d_5x5_4k",
        implementation="Python PyTorch F.conv2d (cuDNN)",
        fn=lambda: (F.conv2d(img_4d, w_t, padding=0), f"mean={conv_ref_mean:.5f}")[1],
        sync_fn=sync_torch,
        pre_iter_fn=flush_l2,
        use_cuda_events=True,
        warmups=5,
        repeats=args.repeats,
        throughput_items=pixels,
        throughput_unit="pix/s",
        torch_mod=torch,
    ))

    if triton is not None:
        grid_c = (triton.cdiv(H, 16), triton.cdiv(W, 32))
        _triton_conv5x5_kernel[grid_c](img_t, out_img_t, H, W, BLOCK_Y=16, BLOCK_X=32)
        tr_mean = float(out_img_t[2 : H - 2, 2 : W - 2].mean().item())
        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2B_conv2d_5x5_4k",
            implementation="Python Triton Custom Kernel",
            fn=lambda: (_triton_conv5x5_kernel[grid_c](img_t, out_img_t, H, W, BLOCK_Y=16, BLOCK_X=32), f"mean={tr_mean:.5f}")[1],
            sync_fn=sync_torch,
            pre_iter_fn=flush_l2,
            use_cuda_events=True,
            warmups=5,
            repeats=args.repeats,
            throughput_items=pixels,
            throughput_unit="pix/s",
            torch_mod=torch,
        ))

    if nb_cuda is not None:
        img_nb = nb_cuda.to_device(img_np)
        out_nb2 = nb_cuda.to_device(np.zeros_like(img_np))
        tpb2 = (16, 16)
        bpg2 = ((W + 15) // 16, (H + 15) // 16)
        _numba_conv5x5_kernel[bpg2, tpb2](img_nb, out_nb2, H, W)
        nb2_mean = float(out_nb2.copy_to_host()[2 : H - 2, 2 : W - 2].mean())
        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2B_conv2d_5x5_4k",
            implementation="Python Numba CUDA Kernel",
            fn=lambda: (_numba_conv5x5_kernel[bpg2, tpb2](img_nb, out_nb2, H, W), f"mean={nb2_mean:.5f}")[1],
            sync_fn=nb_cuda.synchronize,
            pre_iter_fn=flush_l2,
            warmups=5,
            repeats=args.repeats,
            throughput_items=pixels,
            throughput_unit="pix/s",
        ))

    if cp is not None:
        img_cp = cp.asarray(img_np)
        out_cp2 = cp.zeros_like(img_cp)
        conv_raw = cp.RawKernel(CUPY_CONV_SRC, "conv5x5_kernel")
        tpb2 = (16, 16)
        bpg2 = ((W + 15) // 16, (H + 15) // 16)
        conv_raw(bpg2, tpb2, (img_cp, out_cp2, H, W))
        cp2_mean = float(cp.mean(out_cp2[2 : H - 2, 2 : W - 2]).item())
        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2B_conv2d_5x5_4k",
            implementation="Python CuPy RawKernel (CUDA C)",
            fn=lambda: (conv_raw(bpg2, tpb2, (img_cp, out_cp2, H, W)), f"mean={cp2_mean:.5f}")[1],
            sync_fn=cp.cuda.Stream.null.synchronize,
            pre_iter_fn=flush_l2,
            warmups=5,
            repeats=args.repeats,
            throughput_items=pixels,
            throughput_unit="pix/s",
        ))

    # --- 2C. Batch Cosine Similarity on GPU (32 x 200k x 768) ---
    corpus_np = normalize_rows(load_f32_matrix(args.data_dir / "rag_corpus.bin"))
    queries_np = normalize_rows(load_f32_matrix(args.data_dir / "rag_queries.bin"))
    N, D = corpus_np.shape
    Q_cnt = queries_np.shape[0]
    C_t = torch.from_numpy(corpus_np).cuda()
    Q_t = torch.from_numpy(queries_np).cuda()
    scores_t = torch.empty((Q_cnt, N), dtype=torch.float32, device="cuda")

    ref_scores = Q_t @ C_t.T
    top1_idx_sum = int(ref_scores.argmax(dim=1).sum().item())
    top1_val_sum = float(ref_scores.max(dim=1).values.sum().item())
    sync_torch()

    records.append(run_bench(
        track="Track2_GPU_Kernel",
        workload="2C_gpu_rag_cosine_200kx768",
        implementation="Python PyTorch cuBLAS GEMM",
        fn=lambda: (torch.mm(Q_t, C_t.T, out=scores_t), f"top1_idx={top1_idx_sum},top1_sum={top1_val_sum:.4f}")[1],
        sync_fn=sync_torch,
        pre_iter_fn=flush_l2,
        use_cuda_events=True,
        warmups=5,
        repeats=args.repeats,
        throughput_items=N * Q_cnt,
        throughput_unit="dots/s",
        torch_mod=torch,
    ))

    if triton is not None:
        grid_rag = (triton.cdiv(N, 64), Q_cnt)
        _triton_cosine_kernel[grid_rag](C_t, Q_t, scores_t, N, Q_cnt, D=D, BLOCK_N=64)
        tr_idx_sum = int(scores_t.argmax(dim=1).sum().item())
        tr_val_sum = float(scores_t.max(dim=1).values.sum().item())
        records.append(run_bench(
            track="Track2_GPU_Kernel",
            workload="2C_gpu_rag_cosine_200kx768",
            implementation="Python Triton Custom Kernel",
            fn=lambda: (_triton_cosine_kernel[grid_rag](C_t, Q_t, scores_t, N, Q_cnt, D=D, BLOCK_N=64), f"top1_idx={tr_idx_sum},top1_sum={tr_val_sum:.4f}")[1],
            sync_fn=sync_torch,
            pre_iter_fn=flush_l2,
            use_cuda_events=True,
            warmups=5,
            repeats=args.repeats,
            throughput_items=N * Q_cnt,
            throughput_unit="dots/s",
            torch_mod=torch,
        ))

    save_results(args.out, records, meta={"gpu": torch.cuda.get_device_name(0), "bs_options": n_opt, "conv_shape": [H, W], "rag_shape": [N, D]})


if __name__ == "__main__":
    main()
