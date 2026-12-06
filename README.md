# Python vs Modern C# on an RTX 4090: 89 Benchmarks from CPU Parsing to Transformer Training

[한국어](README.ko.md) · [Web Article](https://hobby-programmer-5000.github.io/articles/python-vs-csharp-rtx4090/) · [Interactive 89-Run Explorer](https://hobby-programmer-5000.github.io/py-vs-csharp-rtx4090/)

This started from a joke after reading [how-fast-is-csharp](https://devmobasa.github.io/how-fast-is-csharp/): if .NET 11 and NativeAOT run alongside C, C++, and Rust on CPU data structures, should someone rewrite PyTorch in C#?

The short answer is no. PyTorch already runs its math in C++ and CUDA.

The more useful question is where Python and modern C# actually pull apart when both sides bring real production tools. We rented ephemeral RunPod `RTX 4090` / `AMD EPYC 75F3` pods (~22 minutes total across two pods, **~$0.32** combined), timed **19 workloads across 5 tracks (89 individual runs)**, checked every cross-language checksum, and kept all raw JSON timings in [`results/`](results/).

No strawman pure-Python matrix loops, and no hiding deep learning training. Python used NumPy, Numba (`@njit`, `nogil`, `prange`), `orjson`, Triton, CuPy, ONNX Runtime GPU, and `torch.compile`. C# used .NET 11 CoreCLR JIT and NativeAOT, both idiomatic standard code and Span/SIMD-tuned code (`Utf8JsonReader`, `GeneratedRegex`, `SearchValues<char>`, `TensorPrimitives`, `PriorityQueue`, `Channel<T>`), plus ILGPU, `OnnxRuntime.Gpu`, and TorchSharp.

---

## Scoreboard at a Glance

Out of 19 workloads, **6 tied within 2%** (calling the same NVIDIA libraries), **C# won 7 clearly**, and **Python won 6 clearly**.

| Track | Workload | Fastest Python | Py (ms) | Fastest C# | C# (ms) | Result |
|---|---|---|---:|---|---:|---|
| **T1 CPU** | NDJSON parse & aggregate (250k lines) | `orjson` (Rust) | 269.84 | JIT `Utf8JsonReader` | 95.97 | **C# 2.81×** |
| **T1 CPU** | Regex log extract (250k lines) | stdlib `re` | 94.88 | JIT `GenRegex ZeroAlloc` | 17.02 | **C# 5.57×** |
| **T1 CPU** | RAG cosine Top-10 (200k × 768, 32Q) | NumPy BLAS (14T) | 32.71 | JIT CacheBlocked SIMD | 38.06 | **Python 1.16×** |
| **T1 CPU** | Custom tokenizer & vocab (4.75M toks) | `translate+split+Counter` | 780.50 | JIT `SearchValues+Span` | 247.16 | **C# 3.16×** |
| **T1 CPU** | CSR Dijkstra (150k nodes, 900k edges) | Numba `@njit` heap | 48.44 | JIT Custom StructHeap | 41.58 | **C# 1.17×** |
| **T1 CPU** | Multi-core & async pipeline (4,096 × 8 KB) | Numba `@njit prange` | 1.31 | NativeAOT `Parallel.For` | 1.41 | **Python 1.07×** *(see T1F)* |
| **T2 GPU** | Black-Scholes (10M options) | CuPy RawKernel | 0.30 | ILGPU O2+FastMath | 0.30 | **Tie (1.02×)** |
| **T2 GPU** | 4K 5×5 Gaussian Conv2D | CuPy RawKernel | 0.18 | ILGPU SharedMem Tiled | 0.33 | **Python 1.82×** |
| **T2 GPU** | GPU RAG cosine (200k × 768, 32Q) | PyTorch cuBLAS | 0.79 | TorchSharp cuBLAS | 0.77 | **Tie (1.02×)** |
| **T3 GPU** | 10,000 tiny GPU ops (`N=1024`) | PyTorch CUDA Graph | 16.73 | ILGPU (10k launches) | 25.84 | **Python 1.54×** |
| **T4 Infer** | Vision CNN pure GPU (`B=1 × 100`) | ORT GPU IoBinding | 41.88 | ORT GPU IoBinding | 35.99 | **C# 1.16×** |
| **T4 Infer** | Vision CNN pure GPU (`B=64 × 10`) | PyTorch `torch.compile` | 52.86 | ORT GPU IoBinding | 60.33 | **Python 1.14×** |
| **T4 Infer** | 6L Transformer pure GPU (`B=32 × 20`) | ORT GPU IoBinding | 49.86 | ORT GPU IoBinding | 49.48 | **Tie (1.01×)** |
| **T4 Infer** | End-to-end serving, 256 imgs (1T) | NumPy + ORT GPU | 311.74 | `ArrayPool` + ORT GPU | 129.26 | **C# 2.41×** |
| **T4 Infer** | End-to-end serving, 256 imgs (8T) | NumPy + ORT GPU | 128.84 | `Parallel` + ORT GPU | 40.13 | **C# 3.21×** |
| **T5 Train** | ConvNet + CPU DataLoader (strict FP32) | PyTorch Eager (4W) | 748.22 | TorchSharp Eager (Par) | 744.48 | **Tie (1.01×)** |
| **T5 Train** | 6L Mini-GPT (strict FP32) | PyTorch Eager | 1238.69 | TorchSharp Eager | 1251.23 | **Tie (1.01×)** |
| **T5 Train** | ConvNet + DataLoader (full power) | PyTorch `compile`+BF16 | 566.90 | TorchSharp TF32+BF16 | 566.46 | **Tie (1.00×)** |
| **T5 Train** | 6L Mini-GPT (full power) | PyTorch `compile`+SDPA+BF16 | 455.16 | TorchSharp SDPA+TF32+BF16 | 936.74 | **Python 2.06×** |

All 89 runs across 19 workloads matched cross-language checksums with **0 warnings** (`results/summary.json`).

---

## What Actually Happened in Each Track

### Track 1 (CPU, 6 Workloads): Strings and App Logic Go to C#; BLAS and Numba Match C# on Numeric Loops

To avoid cherry-picking, every Track 1 workload includes both **idiomatic standard C#** and **Span/SIMD-tuned C#** alongside Python's standard and compiled libraries (`orjson`, NumPy, Numba), all pinned to the container's exact cgroup v2 limit of **14 threads**.

- **1A — NDJSON parse & aggregate (250k lines, 34.7 MB):** C# JIT `Utf8JsonReader` finished in **95.97 ms** (2.60M lines/s), and even plain `System.Text.Json` source generation hit **145.68 ms**. Rust-backed Python `orjson` took **269.84 ms** (2.81× slower than `Utf8JsonReader`) because after Rust parses each line, Python still allocates a `dict` per row and runs the filter loop in the interpreter. Standard `json` took **804.57 ms**.
- **1B — Regex log extraction (250k lines):** Plain `[GeneratedRegex]` with `rx.Matches` allocated 83,588 `Match`/`Group` objects and ran at **119.52 ms** (JIT) / **100.47 ms** (NativeAOT) — *slower* than Python `re` (**94.88 ms**). Switching to zero-alloc `EnumerateMatches(ReadOnlySpan<char>)` dropped runtime to **17.02 ms** (JIT) / **19.71 ms** (NativeAOT), **5.57× faster than Python**.
- **1C — RAG Cosine Top-10 (200k × 768, 32 queries) and the container thread trap:**
  - On our first unpinned run, OpenBLAS ignored the container's cgroup v2 CPU quota (`1360000 100000` = 14 vCPUs) and spawned 128 threads for the host's dual-socket EPYC, thrashing to **109.41 ms** while cgroup-aware .NET ran cleanly on 14 threads.
  - Once we pinned `OPENBLAS_NUM_THREADS=14` and `OMP_NUM_THREADS=14`, **Python NumPy BLAS GEMM dropped 3.3× to 32.71 ms (195.7M dots/s)** — beating C# JIT CacheBlocked SIMD (**38.06 ms**) by **1.16×** in 11 lines of code versus 89.
  - Naive per-query C# `TensorPrimitives.Dot` (scanning the 586 MB corpus 32 separate times) took **213.55 ms** (NativeAOT) / **315.93 ms** (JIT); L2 cache-blocking 256 vectors at a time sped C# up 8.3×. Numba `@njit(parallel=True)` trailed at **351.29 ms** (plus a **1.75 s** LLVM cold start).
- **1D — Custom delimiter tokenizer & vocab count (4.75M tokens, 681,747 unique terms):** When no C library has a one-call match, C# pulls away even without tuning. Plain C# `string.Split` + `Dictionary` ran in **526.68 ms** (JIT) / **554.15 ms** (NativeAOT) vs Python `str.translate` + `split` + `Counter` (**780.50 ms**) and `re.findall` + `Counter` (**1,087.78 ms**). Adding SIMD `SearchValues<char>` + `Dictionary.GetAlternateLookup<ReadOnlySpan<char>>` cut C# to **247.16 ms** (JIT) / **286.90 ms** (NativeAOT), **3.16× faster than the best Python version**.
- **1E — Large CSR Dijkstra shortest path (150k nodes, 900k weighted edges):** Python `stdlib heapq` took **551.36 ms**. Rewriting the entire binary heap as flat NumPy arrays inside Numba `@njit` cut Python to **48.44 ms** (11.4× faster, at the cost of a **534.5 ms** LLVM compile cold start and 72 lines of manual heap code). C# JIT `Custom StructHeap` hit **41.58 ms** (cold 49.2 ms), and standard BCL `PriorityQueue<int, double>` hit **43.97 ms** (JIT) / **44.80 ms** (NativeAOT, cold 47.2 ms) — only 6% behind a hand-rolled heap in 36 lines.
- **1F — Multi-core & async producer-consumer pipeline (4,096 × 8 KB FNV-1a chunks, 14 threads):** This single benchmark shows both sides of Python concurrency clearly:
  - **Inside Python's own concurrency primitives, C# wins by two orders of magnitude:** C# NativeAOT `Parallel.For` took **1.41 ms** (cold **1.8 ms**), and bounded `Channel<int>` + `async/await` took **3.76 ms** (cold **4.9 ms**). Python's pre-warmed `multiprocessing` pool took **170.54 ms** (45× slower than `Channel+async`, 121× slower than `Parallel.For`), `asyncio.Queue` took **1,478.87 ms** (393× slower than `Channel+async`), and 14-thread `threading` hit GIL contention at **2,608.27 ms** (slower than single-threaded `asyncio`). Even calling `@njit(nogil=True)` per chunk through a reused `ThreadPoolExecutor` took **179.30 ms** because crossing the Python↔native future boundary 4,096 times dominated compute.
  - **Moving the whole loop into Numba `@njit(parallel=True)` + `prange` flips the raw compute time to 1.31 ms** (slightly ahead of C# NativeAOT's 1.41 ms), provided the workload fits a flat numeric array and you can pay a **643.3 ms** LLVM compile cold start (vs 1.8 ms for NativeAOT).

One consistent .NET 11 pattern across Track 1: **CoreCLR JIT with Dynamic PGO beat NativeAOT in steady-state speed on 5 of 6 CPU workloads** (by 9–23%), while **NativeAOT won RAM (117–1,455 MB vs 150–1,534 MB), cold start, and `1F` multi-core `Parallel.For` / `Channel+async`** (2×–4× faster than JIT on `1F`).

### Track 2 (Custom GPU Kernels): Pure C# PTX Runs With Triton and CUDA C

All Track 2 timings flushed a 256 MB GPU dummy buffer before every iteration so the RTX 4090's 72 MB L2 cache wouldn't inflate memory bandwidth.

- **Black-Scholes, 10M options (`2A`):** Pure C# compiled straight to NVIDIA PTX via ILGPU (`OptimizationLevel.O2` + `MathMode.Fast`) hit **0.30 ms** (**33.36B options/s**). CuPy RawKernel (CUDA C with `--use_fast_math`) hit **0.30 ms** (32.76B/s), Triton hit **0.33 ms**, and `torch.compile` hit **0.35 ms**. Numba CUDA sat at **1.69 ms**, and eager PyTorch took **5.34 ms** from launching separate kernels per op.
- **4K 5×5 Gaussian Conv2D (`2B`):** Naive ILGPU took **4.42 ms**. Adding a 16×16 thread-block kernel that stages a 20×20 halo tile in `SharedMemory` sped ILGPU up **13.4×** to **0.33 ms** (50.85B pixels/s), slightly ahead of PyTorch `F.conv2d`/cuDNN (**0.36 ms**). CuPy CUDA C (**0.18 ms**) and Triton (**0.21 ms**) stayed fastest.
- **GPU RAG Cosine (`2C`):** Both PyTorch (**0.79 ms**) and TorchSharp (**0.77 ms**) call cuBLAS GEMM and tied. Hand-written Triton (**20.76 ms**) and ILGPU (**72.30 ms**) showed why you don't hand-roll GEMM when cuBLAS exists.

### Track 3 (Tiny Kernel Dispatch): CUDA Graphs Beat Everything; ILGPU Beats Python Eager

Running 10,000 sequential steps (`y = 0.9999 * x + 0.0001`) on a GPU-resident `N=1024` vector measures host launch overhead:

- **PyTorch CUDA Graph (`16.73 ms`):** Replaying the captured 10k-op graph on the GPU takes the host language out of the loop completely.
- **C# ILGPU (`25.84 ms`):** For individual host-driven launches without a graph, C# beat CuPy (**45.43 ms**), PyTorch Eager (**101.61 ms**), and Numba CUDA (**301.54 ms**).
- **TorchSharp Eager (`99.27 ms`) vs PyTorch Eager (`101.61 ms`):** Effectively tied — LibTorch's C++ eager dispatcher dominates both.

### Track 4 (GPU Inference Serving): Pure GPU Ties With `IoBinding`; C# Pulls Away End-to-End

Both languages ran the same exported `vision_net.onnx` (ResNet-style CNN) and `embed_net.onnx` (6-layer Transformer):

- **Zero-copy `IoBinding` matters more than language on pure GPU:** Binding CUDA buffers cut Batch=64 ORT latency nearly in half for Python (**119.33 ms → 60.28 ms**) and by a third for C# (**91.15 ms → 60.33 ms**). On Batch=1 (`4A`), C# ORT `IoBinding` (**35.99 ms**) beat Python ORT `IoBinding` (**41.88 ms**) and ran **2.81× faster than PyTorch `torch.compile`** (**101.05 ms**). On Batch=64 (`4A`), `torch.compile` won (**52.86 ms**, after a 3.66 s compile). On the 6-layer Transformer (`4B`), C# (**49.48 ms**) and Python (**49.86 ms**) tied within 1%.
- **End-to-end serving (`4C`) separates the two languages:** Processing 256 raw `uint8` 224×224 images through `CPU HWC→NCHW normalize → GPU ORT → CPU Softmax/Top-5`:
  - **1 thread:** C# **129.26 ms** (1,980 req/s) vs Python **311.74 ms** (821 req/s) → **C# 2.41× faster**.
  - **8 threads:** C# **40.13 ms** (6,379 req/s) vs Python **128.84 ms** (1,987 req/s) → **C# 3.21× faster**, using 783 MB less host RAM (1,144 MB vs 1,927 MB).

### Track 5 (GPU Deep Learning Training): Strict FP32 Ties; `torch.compile` + AMP Wins 2× on Transformers

- **5A Strict FP32 (`allow_tf32 = false` on both):**
  - ConvNet + CPU image augmentation DataLoader: C# TorchSharp **744.48 ms** vs Python PyTorch **748.22 ms** (**tie**).
  - 6-layer Mini-GPT (`vocab=4096, d=384, L=6, H=6, seq=256`): Python **1238.69 ms** vs C# **1251.23 ms** (**tie**).
- **5B Full Power (`allow_tf32 = true` + native `scaled_dot_product_attention` on both):**
  - ConvNet + DataLoader: C# TF32+BF16 **566.46 ms** (cold start 0.88 s) vs Python `torch.compile`+BF16 **566.90 ms** (cold start 8.26 s). Tied because CPU augmentation and cuDNN convs already saturate the step.
  - 6-layer Mini-GPT: **Python `torch.compile` + SDPA + BF16 AMP + fused AdamW hit 455.16 ms (719.9k tok/s)**. C# TorchSharp (SDPA + TF32 + pure BF16, no compiler or AMP) ran at **936.74 ms (349.8k tok/s)** — **2.06× slower**.

---

## Code Conciseness (LoC) & Peak Memory / VRAM

Speed alone hides how much code you have to write to reach it. Below are exact non-blank, non-comment line counts from the benchmark sources.

### Track 1: Function-Level LoC — Idiomatic C# vs Tuned C# vs Python

| Workload | Python Best (LoC) | Idiomatic C# (LoC / ms) | Span/SIMD-Tuned C# (LoC / ms) |
|---|---:|---:|---:|
| **1A NDJSON** | `orjson`: **21** (269.84 ms) | STJ SourceGen: **33** (145.68 ms) | `Utf8JsonReader`: **51** (95.97 ms) |
| **1B Regex** | stdlib `re`: **9** (94.88 ms) | `GeneratedRegex`: **14** (100.47 ms) | `EnumerateMatches`: **21** (17.02 ms) |
| **1C RAG Top-10** | NumPy BLAS: **11** (32.71 ms) | `TensorPrimitives`: **41** (213.55 ms) | CacheBlocked SIMD: **89** (38.06 ms) |
| **1D Tokenizer** | `translate+split`: **5** (780.50 ms) | `Split+Dictionary`: **14** (526.68 ms) | `SearchValues+Span`: **23** (247.16 ms) |
| **1E Dijkstra** | `heapq`: **30** (551.36 ms) / Numba: **72** (48.44 ms) | `PriorityQueue`: **36** (43.97 ms) | Custom `StructHeap`: **97** (41.58 ms) |
| **1F Concurrency** | `multiproc`: **15** (170.54 ms) / Numba `prange`: **19** (1.31 ms) | `Parallel.For`: **22** (1.41 ms) | `Channel+async`: **44** (3.76 ms) |

### Full-File LoC Across All 5 Tracks

| Track | Python File LoC | C# File LoC | C# / Py Ratio | Note |
|---|---:|---:|---:|---|
| Track 1 (`1A`–`1F` CPU) | 522 | 728 | 1.39× | C# includes both idiomatic + tuned variants for all 6 workloads |
| Track 2 (`2A`–`2C` GPU Kernels) | 445 | 371 | 0.83× | Python tests 4 backends (PyTorch, Triton, Numba, CuPy) vs 2 in C# |
| Track 3 (`3A` GPU Dispatch) | 156 | 96 | 0.62× | Python tests 4 backends vs 2 in C# |
| Track 4 (`4A`–`4C` GPU Inference) | 335 | 300 | 0.90× | Same ORT `IoBinding` + E2E serving pipeline |
| Track 5 (`5A`–`5B` GPU Training) | 312 | 375 | 1.20× | C# adds explicit `NewDisposeScope` & module boilerplate |
| Shared Harness | 174 | 191 | 1.10× | Timing, RSS/VRAM queries, binary loaders |

### Track 5 Training: Speed, Cold Start, Host RAM & Peak VRAM

| Workload | Lang | Implementation | Median (ms) | Cold Start (ms) | Peak RAM (MB) | Reported VRAM (MB)* |
|---|---|---|---:|---:|---:|---:|
| **5A ConvNet FP32** | Python | PyTorch Eager (4W) | 748.22 | 1,150.1 | 1,447 | 753 *(alloc)* |
| **5A ConvNet FP32** | C# | TorchSharp Eager (Par) | 744.48 | 1,258.9 | 1,223 | 1,620 *(smi)* |
| **5A Mini-GPT FP32** | Python | PyTorch Eager | 1,238.69 | 1,394.9 | 1,530 | 2,171 *(alloc)* |
| **5A Mini-GPT FP32** | C# | TorchSharp Eager | 1,251.23 | 1,304.3 | 1,306 | 3,076 *(smi)* |
| **5B ConvNet Full** | Python | PyTorch `compile`+BF16 | 566.90 | 8,261.8 | 1,934 | 659 *(alloc)* |
| **5B ConvNet Full** | C# | TorchSharp TF32+BF16 | 566.46 | 881.3 | 1,593 | 3,086 *(smi)* |
| **5B Mini-GPT Full** | Python | PyTorch `compile`+SDPA+BF16 | **455.16** | 8,921.0 | 1,987 | **1,505** *(alloc)* |
| **5B Mini-GPT Full** | C# | TorchSharp SDPA+TF32+BF16 | 936.74 | 890.8 | 1,593 | 3,104 *(smi)* |

*\*VRAM measurement note:* Python reports `torch.cuda.max_memory_allocated()` (live tensor peak, reset before each workload — showing `torch.compile` + BF16 AMP cut Mini-GPT live tensor peak by **30.7%**, from 2,171 MB down to 1,505 MB). TorchSharp `0.107.0` does not expose `max_memory_allocated()`, so C# reports process-wide `nvidia-smi` reserved GPU memory (which includes the CUDA context and LibTorch's persistent caching allocator high-water mark from earlier runs in the same process). Do not compare those raw MB columns directly 1:1; the real memory takeaway is Python's 31% active-memory drop under graph fusion + AMP.

---

## Rough Edges We Hit in C# GPU Code

Writing Tracks 3–5 in TorchSharp `0.107.0` surfaced three real ergonomic traps you don't deal with in Python:

1. **Manual VRAM scopes (`NewDisposeScope`):** The .NET GC only sees small managed wrapper objects, not gigabytes of CUDA tensors. Miss `using var _ = torch.NewDisposeScope()` inside a training step and you hit OOM quickly.
2. **In-place handle disposal traps:** Writing `using var t = buf.mul_(alpha)` disposes `buf` itself on iteration 0 (`Tensor invalid -- empty handle`), while holding 20,000 handles inside one scope requires explicit `MoveToOuterDisposeScope()` + `DisposeEverythingBut(buf)` calls.
3. **Missing compiler & AMP parity:** Inspecting `TorchSharp.dll 0.107.0` confirmed there is no `torch.compile` and no `torch.amp.autocast` / `GradScaler` yet — and `scaled_dot_product_attention`'s causal parameter is literally misspelled `is_casual` in `0.107.0` (we passed `true` positionally).

---

## Practical Takeaway

Don't rewrite PyTorch in C#, and don't assume Python is fine for everything surrounding the GPU either.

- **Keep model training, custom CUDA kernels, and BLAS-heavy linear algebra in Python.** `torch.compile`, BF16 AMP, fused AdamW, CUDA Graphs, Triton/CuPy, and OpenBLAS-backed NumPy (once you pin `OPENBLAS_NUM_THREADS` to your container's cgroup quota) give you 1.5–2× speedups with less boilerplate.
- **Use modern C# (.NET 11) for the software around the model:** multi-threaded ONNX GPU serving with real CPU pre/post-processing (`3.21×` faster at 8 threads, 783 MB less host RAM), string/JSON/tokenizer/graph CPU pipelines (`2.8–5.6×` faster than `orjson`/`re`/`Counter`), true shared-memory concurrency (`Parallel.For` + `Channel<T>` at 1.4–3.8 ms without GIL or pickle IPC), and single-binary NativeAOT tools with ~2 ms cold start.

---

## Hardware, Versions & Cost

- **Machine:** RunPod Secure Cloud (`US-NC-1`), `NVIDIA GeForce RTX 4090` (24 GB VRAM), Driver `595.112.07`, CUDA `12.8.93`, `AMD EPYC 75F3` (**14 container CPU threads** under cgroup v2 / 62 GB RAM), Ubuntu 24.04. Tracks 2–5 ran on Pod 1 (`$0.90/hr`, ~13 min ≈ `$0.19`); the complete 6-workload Track 1 suite ran on Pod 2 on the identical `US-NC-1` `AMD EPYC 75F3` 14-thread spec (`$0.89/hr`, ~9 min ≈ `$0.13`). **Total RunPod spend: ~$0.32.**
- **Python stack:** Python `3.12.3`, PyTorch `2.8.0+cu128`, Triton `3.4.0`, CuPy `14.2.0`, NumPy `2.5.4`, Numba `0.68.1`, `orjson 3.13.0`, `onnxruntime-gpu 1.26.0` (with `OPENBLAS_NUM_THREADS=14`, `OMP_NUM_THREADS=14`, `NUMBA_NUM_THREADS=14`).
- **C# stack:** .NET SDK `11.0.100` (Runtime `11.0.0`, CoreCLR JIT + NativeAOT `IlcInstructionSet=native`), `System.Numerics.Tensors 10.0.15`, `ILGPU 1.5.3`, `Microsoft.ML.OnnxRuntime.Gpu.Linux 1.26.0`, `TorchSharp-cuda-linux 0.107.0` (LibTorch `2.10.0` CUDA 12.8).

---

## Reproduce It Yourself

```bash
bash setup.sh       # installs .NET 11 SDK, clang, Python GPU deps, builds JIT + NativeAOT + TrackGpu
bash run_all.sh     # auto-sets cgroup thread limits, generates data/ONNX, runs all 89 timings, builds reports
```

- Raw JSON timings & generated reports: [`results/`](results/) ([`results/report.md`](results/report.md), [`results/summary.json`](results/summary.json))
- Interactive EN/KO web article: [`index.html`](index.html)
- Pre-run methodology audit: [`docs/benchmark_research_audit.html`](docs/benchmark_research_audit.html)
