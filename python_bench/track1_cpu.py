#!/usr/bin/env python3
"""
Track 1 (CPU — Complete Fair 5-Round Matchup):
- 1A (R2): NDJSON log parsing, filtering, and aggregation (stdlib json vs orjson)
- 1B (R3a): Regex log pattern extraction (stdlib re)
- 1C (R1): Multi-core RAG Cosine Top-10 search on 200k x 768 corpus (NumPy BLAS vs Numba parallel)
- 1D (R3b): Custom text tokenizer & vocab frequency counting (Pure Python loop vs regex/Counter)
- 1E (R4): Large CSR graph Dijkstra shortest paths (Pure Python heapq vs Numba @njit)
- 1F (R5): Multi-core & async producer-consumer pipeline (threading vs multiprocessing vs asyncio)
"""
from __future__ import annotations

import argparse
import asyncio
import heapq
import json
import os
import re
import struct
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bench_utils import BenchRecord, run_bench, save_results

try:
    import orjson
except ImportError:
    orjson = None

try:
    from numba import njit, prange
except ImportError:
    njit = None
    prange = None


# ---------------------------------------------------------------------------
# 1A. NDJSON Parse & Aggregate
# ---------------------------------------------------------------------------
def bench_ndjson_stdlib(raw_bytes: bytes) -> str:
    counts: dict[str, int] = defaultdict(int)
    lat_sum: dict[str, float] = defaultdict(float)
    lat_max: dict[str, float] = defaultdict(float)
    byte_sum: dict[str, int] = defaultdict(int)

    for line in raw_bytes.splitlines():
        if not line:
            continue
        obj = json.loads(line)
        lvl = obj["level"]
        lat = obj["latency_ms"]
        if lvl == "WARN" or lvl == "ERROR" or lat > 250.0:
            svc = obj["service"]
            counts[svc] += 1
            lat_sum[svc] += lat
            if lat > lat_max[svc]:
                lat_max[svc] = lat
            byte_sum[svc] += obj["bytes"]

    return f"cnt={sum(counts.values())},bytes={sum(byte_sum.values())},lat={sum(lat_sum.values()):.2f}"


def bench_ndjson_orjson(raw_bytes: bytes) -> str:
    assert orjson is not None
    counts: dict[str, int] = defaultdict(int)
    lat_sum: dict[str, float] = defaultdict(float)
    lat_max: dict[str, float] = defaultdict(float)
    byte_sum: dict[str, int] = defaultdict(int)

    loads = orjson.loads
    for line in raw_bytes.splitlines():
        if not line:
            continue
        obj = loads(line)
        lvl = obj["level"]
        lat = obj["latency_ms"]
        if lvl == "WARN" or lvl == "ERROR" or lat > 250.0:
            svc = obj["service"]
            counts[svc] += 1
            lat_sum[svc] += lat
            if lat > lat_max[svc]:
                lat_max[svc] = lat
            byte_sum[svc] += obj["bytes"]

    return f"cnt={sum(counts.values())},bytes={sum(byte_sum.values())},lat={sum(lat_sum.values()):.2f}"


# ---------------------------------------------------------------------------
# 1B. Regex Log Extract
# ---------------------------------------------------------------------------
LOG_RE = re.compile(r'"service":"([a-z]+)","level":"(WARN|ERROR)","latency_ms":([0-9]+\.[0-9]+),"bytes":([0-9]+),"user_id":([0-9]+)')


def bench_regex_scan(text: str) -> str:
    matched = 0
    uid_xor = 0
    byte_sum = 0
    for m in LOG_RE.finditer(text):
        matched += 1
        byte_sum += int(m.group(4))
        uid_xor ^= int(m.group(5))
    return f"cnt={matched},bytes={byte_sum},xor={uid_xor}"


# ---------------------------------------------------------------------------
# 1C. RAG Cosine Top-10
# ---------------------------------------------------------------------------
def load_f32_matrix(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        rows, cols = struct.unpack("<ii", f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols).copy()


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), np.float32(1e-12))
    return (mat / norms).astype(np.float32, copy=False)


def bench_rag_numpy(corpus_norm: np.ndarray, queries_norm: np.ndarray, k: int = 10) -> str:
    scores = queries_norm @ corpus_norm.T
    idx_sum = 0
    score_sum = 0.0
    for q in range(scores.shape[0]):
        row = scores[q]
        top_idx = np.argpartition(row, -k)[-k:]
        top_vals = row[top_idx]
        idx_sum += int(top_idx.sum())
        score_sum += float(top_vals.sum())
    return f"idx={idx_sum},score={score_sum:.4f}"


if njit is not None:
    @njit(parallel=True, fastmath=True)
    def _numba_cosine_topk(corpus: np.ndarray, queries: np.ndarray, k: int):
        n, d = corpus.shape
        qn = queries.shape[0]
        out_idx = np.empty((qn, k), dtype=np.int64)
        out_val = np.empty((qn, k), dtype=np.float32)

        for q in prange(qn):
            top_v = np.full(k, np.float32(-1e30), dtype=np.float32)
            top_i = np.full(k, -1, dtype=np.int64)
            min_pos = 0
            min_val = np.float32(-1e30)
            qvec = queries[q]
            for i in range(n):
                s = np.float32(0.0)
                for j in range(d):
                    s += corpus[i, j] * qvec[j]
                if s > min_val:
                    top_v[min_pos] = s
                    top_i[min_pos] = i
                    mp = 0
                    mv = top_v[0]
                    for m in range(1, k):
                        if top_v[m] < mv:
                            mv = top_v[m]
                            mp = m
                    min_pos = mp
                    min_val = mv
            for m in range(k):
                out_idx[q, m] = top_i[m]
                out_val[q, m] = top_v[m]
        return out_idx, out_val


def bench_rag_numba(corpus_norm: np.ndarray, queries_norm: np.ndarray, k: int = 10) -> str:
    idx, val = _numba_cosine_topk(corpus_norm, queries_norm, k)
    return f"idx={int(idx.sum())},score={float(val.sum()):.4f}"


# ---------------------------------------------------------------------------
# 1D (R3b). Custom Delimiter Tokenizer & Vocab Frequency Counting
# Delimiters match C# SearchValues<char>("{}\":,\n\r \t.") exactly!
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r'[^{}":,\n\r \t.]+')


def bench_tokenizer_re_counter(text: str) -> str:
    counts = Counter(TOKEN_RE.findall(text))
    total_toks = sum(counts.values())
    top_tok, top_cnt = counts.most_common(1)[0]
    return f"toks={total_toks},vocab={len(counts)},top={top_cnt}"


DELIM_TABLE = str.maketrans({c: " " for c in '{}\":,\n\r\t.'})


def bench_tokenizer_split_counter(text: str) -> str:
    counts = Counter(text.translate(DELIM_TABLE).split())
    total_toks = sum(counts.values())
    _, top_cnt = counts.most_common(1)[0]
    return f"toks={total_toks},vocab={len(counts)},top={top_cnt}"


# ---------------------------------------------------------------------------
# 1E (R4). Large CSR Graph Dijkstra Shortest Paths (Pure Python heapq vs Numba @njit)
# ---------------------------------------------------------------------------
def load_csr_graph(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        n_nodes, n_edges = struct.unpack("<ii", f.read(8))
        indptr = np.frombuffer(f.read((n_nodes + 1) * 4), dtype=np.int32).copy()
        indices = np.frombuffer(f.read(n_edges * 4), dtype=np.int32).copy()
        weights = np.frombuffer(f.read(n_edges * 4), dtype=np.float32).copy()
    return indptr, indices, weights


def bench_dijkstra_python(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> str:
    n = len(indptr) - 1
    ip = indptr.tolist()
    ix = indices.tolist()
    wt = weights.tolist()
    inf = float("inf")
    dist = [inf] * n
    dist[0] = 0.0
    heap = [(0.0, 0)]
    heappop = heapq.heappop
    heappush = heapq.heappush

    while heap:
        d, u = heappop(heap)
        if d > dist[u]:
            continue
        start = ip[u]
        end = ip[u + 1]
        for e in range(start, end):
            v = ix[e]
            nd = d + wt[e]
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, (nd, v))

    reach = 0
    total = 0.0
    for d in dist:
        if d < inf:
            reach += 1
            total += d
    return f"reach={reach},sum={total:.2f}"


if njit is not None:
    @njit
    def _numba_dijkstra(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray):
        n = len(indptr) - 1
        inf = np.float64(1e300)
        dist = np.full(n, inf, dtype=np.float64)
        dist[0] = 0.0

        # Flat binary min-heap arrays (resized if needed)
        cap = n * 4 + 16
        h_dist = np.empty(cap, dtype=np.float64)
        h_node = np.empty(cap, dtype=np.int32)
        h_size = 1
        h_dist[0] = 0.0
        h_node[0] = 0

        while h_size > 0:
            d = h_dist[0]
            u = h_node[0]
            h_size -= 1
            if h_size > 0:
                ld = h_dist[h_size]
                ln = h_node[h_size]
                pos = 0
                while True:
                    left = (pos << 1) + 1
                    if left >= h_size:
                        break
                    right = left + 1
                    best = right if (right < h_size and h_dist[right] < h_dist[left]) else left
                    if ld <= h_dist[best]:
                        break
                    h_dist[pos] = h_dist[best]
                    h_node[pos] = h_node[best]
                    pos = best
                h_dist[pos] = ld
                h_node[pos] = ln

            if d > dist[u]:
                continue
            start = indptr[u]
            end = indptr[u + 1]
            for e in range(start, end):
                v = indices[e]
                nd = d + np.float64(weights[e])
                if nd < dist[v]:
                    dist[v] = nd
                    if h_size >= cap:
                        new_cap = cap * 2
                        nh_d = np.empty(new_cap, dtype=np.float64)
                        nh_n = np.empty(new_cap, dtype=np.int32)
                        for k in range(h_size):
                            nh_d[k] = h_dist[k]
                            nh_n[k] = h_node[k]
                        h_dist = nh_d
                        h_node = nh_n
                        cap = new_cap
                    pos = h_size
                    h_size += 1
                    while pos > 0:
                        parent = (pos - 1) >> 1
                        if nd >= h_dist[parent]:
                            break
                        h_dist[pos] = h_dist[parent]
                        h_node[pos] = h_node[parent]
                        pos = parent
                    h_dist[pos] = nd
                    h_node[pos] = v

        reach = 0
        total = 0.0
        for i in range(n):
            if dist[i] < inf:
                reach += 1
                total += dist[i]
        return reach, total


def bench_dijkstra_numba(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> str:
    reach, total = _numba_dijkstra(indptr, indices, weights)
    return f"reach={int(reach)},sum={float(total):.2f}"


# ---------------------------------------------------------------------------
# 1F (R5). Multi-Core & Async Producer-Consumer Pipeline
# Exact identical FNV-1a 64-bit x 4 rounds per 8KB chunk in Python & C#!
# ---------------------------------------------------------------------------
MASK64 = 0xFFFFFFFFFFFFFFFF
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def load_pipeline_chunks(path: Path) -> list[bytes]:
    with path.open("rb") as f:
        n_chunks, chunk_size = struct.unpack("<ii", f.read(8))
        raw = f.read(n_chunks * chunk_size)
    return [raw[i * chunk_size : (i + 1) * chunk_size] for i in range(n_chunks)]


def hash_chunk_python(chunk: bytes) -> int:
    # Deterministic pure-language CPU work: FNV-1a 64-bit over every 4th byte x 2 passes (fast enough for Python, heavy enough to stress cores)
    h = FNV_OFFSET
    mask = MASK64
    prime = FNV_PRIME
    for b in chunk[::4]:
        h = ((h ^ b) * prime) & mask
    for b in chunk[1::4]:
        h = ((h ^ b) * prime) & mask
    return h


def bench_pipeline_threading(chunks: list[bytes], workers: int) -> str:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(hash_chunk_python, chunks))
    xor_val = 0
    for r in res:
        xor_val ^= r
    return f"cnt={len(res)},xor={xor_val:016x}"


def bench_pipeline_multiprocessing(ex: ProcessPoolExecutor, chunks: list[bytes]) -> str:
    res = list(ex.map(hash_chunk_python, chunks, chunksize=32))
    xor_val = 0
    for r in res:
        xor_val ^= r
    return f"cnt={len(res)},xor={xor_val:016x}"


if njit is not None:
    @njit(nogil=True)
    def _numba_hash_chunk(arr: np.ndarray) -> np.uint64:
        h = np.uint64(14695981039346656037)
        prime = np.uint64(1099511628211)
        n = arr.shape[0]
        for i in range(0, n, 4):
            h = (h ^ np.uint64(arr[i])) * prime
        for i in range(1, n, 4):
            h = (h ^ np.uint64(arr[i])) * prime
        return h

    @njit(parallel=True)
    def _numba_hash_all_prange(mat: np.ndarray) -> np.uint64:
        n_chunks = mat.shape[0]
        chunk_len = mat.shape[1]
        out = np.empty(n_chunks, dtype=np.uint64)
        for c in prange(n_chunks):
            h = np.uint64(14695981039346656037)
            prime = np.uint64(1099511628211)
            for i in range(0, chunk_len, 4):
                h = (h ^ np.uint64(mat[c, i])) * prime
            for i in range(1, chunk_len, 4):
                h = (h ^ np.uint64(mat[c, i])) * prime
            out[c] = h
        xor_val = np.uint64(0)
        for c in range(n_chunks):
            xor_val ^= out[c]
        return xor_val


def bench_pipeline_numba_threads(ex: ThreadPoolExecutor, chunks_np: list[np.ndarray]) -> str:
    res = list(ex.map(_numba_hash_chunk, chunks_np))
    xor_val = 0
    for r in res:
        xor_val ^= int(r)
    return f"cnt={len(res)},xor={xor_val:016x}"


def bench_pipeline_numba_prange(chunks_2d: np.ndarray) -> str:
    xor_val = int(_numba_hash_all_prange(chunks_2d))
    return f"cnt={chunks_2d.shape[0]},xor={xor_val:016x}"


def get_effective_cpus() -> int:
    # Match .NET Environment.ProcessorCount on cgroup v2 containers
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
        if len(raw) == 2 and raw[0] != "max":
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                return max(1, (quota + period - 1) // period)
    except OSError:
        pass
    return min(os.cpu_count() or 4, 16)


def bench_pipeline_asyncio(chunks: list[bytes], workers: int) -> str:
    async def run() -> int:
        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=256)
        results: list[int] = []

        async def producer() -> None:
            for c in chunks:
                await q.put(c)
            for _ in range(workers):
                await q.put(None)

        async def consumer() -> None:
            local_xor = 0
            while True:
                item = await q.get()
                if item is None:
                    q.task_done()
                    break
                local_xor ^= hash_chunk_python(item)
                q.task_done()
            results.append(local_xor)

        await asyncio.gather(producer(), *(consumer() for _ in range(workers)))
        xor_val = 0
        for r in results:
            xor_val ^= r
        return xor_val

    xor_val = asyncio.run(run())
    return f"cnt={len(chunks)},xor={xor_val:016x}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "py_track1_cpu.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    workers = min(get_effective_cpus(), 16)
    print(f"=== [Python] Track 1: Complete 5-Round CPU Suite (workers={workers}) ===")
    records: list[BenchRecord] = []

    # 1A & 1B & 1D share events.ndjson
    ndjson_path = args.data_dir / "events.ndjson"
    raw_bytes = ndjson_path.read_bytes()
    n_lines = raw_bytes.count(b"\n")
    text = raw_bytes.decode("utf-8")

    records.append(run_bench(
        track="Track1_CPU",
        workload="1A_ndjson_parse_agg",
        implementation="Python stdlib json",
        fn=lambda: bench_ndjson_stdlib(raw_bytes),
        warmups=1, repeats=args.repeats,
        throughput_items=n_lines, throughput_unit="lines/s",
    ))

    if orjson is not None:
        records.append(run_bench(
            track="Track1_CPU",
            workload="1A_ndjson_parse_agg",
            implementation="Python orjson (Rust)",
            fn=lambda: bench_ndjson_orjson(raw_bytes),
            warmups=1, repeats=args.repeats,
            throughput_items=n_lines, throughput_unit="lines/s",
        ))

    records.append(run_bench(
        track="Track1_CPU",
        workload="1B_regex_log_extract",
        implementation="Python stdlib re",
        fn=lambda: bench_regex_scan(text),
        warmups=1, repeats=args.repeats,
        throughput_items=n_lines, throughput_unit="lines/s",
    ))

    # 1C: RAG Cosine Top-10
    corpus = load_f32_matrix(args.data_dir / "rag_corpus.bin")
    queries = load_f32_matrix(args.data_dir / "rag_queries.bin")
    corpus_norm = normalize_rows(corpus)
    queries_norm = normalize_rows(queries)
    total_dots = corpus_norm.shape[0] * queries_norm.shape[0]

    records.append(run_bench(
        track="Track1_CPU",
        workload="1C_rag_cosine_topk10",
        implementation="Python NumPy (BLAS GEMM)",
        fn=lambda: bench_rag_numpy(corpus_norm, queries_norm, 10),
        warmups=2, repeats=args.repeats,
        throughput_items=total_dots, throughput_unit="dots/s",
    ))

    if njit is not None:
        records.append(run_bench(
            track="Track1_CPU",
            workload="1C_rag_cosine_topk10",
            implementation="Python Numba (@njit parallel)",
            fn=lambda: bench_rag_numba(corpus_norm, queries_norm, 10),
            warmups=2, repeats=args.repeats,
            throughput_items=total_dots, throughput_unit="dots/s",
            notes="cold_start_ms includes LLVM JIT compilation",
        ))

    # 1D: Custom Delimiter Tokenizer & Vocab Counter (R3b)
    text_mb = len(raw_bytes) / (1024 * 1024)
    records.append(run_bench(
        track="Track1_CPU",
        workload="1D_custom_tokenizer_vocab",
        implementation="Python re.findall + Counter",
        fn=lambda: bench_tokenizer_re_counter(text),
        warmups=1, repeats=args.repeats,
        throughput_items=text_mb, throughput_unit="MB/s",
    ))
    records.append(run_bench(
        track="Track1_CPU",
        workload="1D_custom_tokenizer_vocab",
        implementation="Python translate+split+Counter",
        fn=lambda: bench_tokenizer_split_counter(text),
        warmups=1, repeats=args.repeats,
        throughput_items=text_mb, throughput_unit="MB/s",
    ))

    # 1E: Large CSR Graph Dijkstra Shortest Paths (R4)
    indptr, indices, weights = load_csr_graph(args.data_dir / "graph_csr.bin")
    n_edges = len(indices)
    records.append(run_bench(
        track="Track1_CPU",
        workload="1E_dijkstra_graph_csr",
        implementation="Python stdlib heapq",
        fn=lambda: bench_dijkstra_python(indptr, indices, weights),
        warmups=1, repeats=max(3, args.repeats - 1),
        throughput_items=n_edges, throughput_unit="edges/s",
    ))
    if njit is not None:
        records.append(run_bench(
            track="Track1_CPU",
            workload="1E_dijkstra_graph_csr",
            implementation="Python Numba (@njit heap)",
            fn=lambda: bench_dijkstra_numba(indptr, indices, weights),
            warmups=2, repeats=args.repeats,
            throughput_items=n_edges, throughput_unit="edges/s",
            notes="cold_start_ms includes LLVM JIT compilation",
        ))

    # 1F: Multi-Core & Async Producer-Consumer Pipeline (R5)
    chunks = load_pipeline_chunks(args.data_dir / "pipeline_chunks.bin")
    n_chunks = len(chunks)
    records.append(run_bench(
        track="Track1_CPU",
        workload="1F_concurrency_pipeline",
        implementation=f"Python threading ({workers}T, GIL)",
        fn=lambda: bench_pipeline_threading(chunks, workers),
        warmups=1, repeats=max(3, args.repeats - 1),
        throughput_items=n_chunks, throughput_unit="chunks/s",
    ))
    with ProcessPoolExecutor(max_workers=workers) as mp_pool:
        records.append(run_bench(
            track="Track1_CPU",
            workload="1F_concurrency_pipeline",
            implementation=f"Python multiprocessing ({workers}P)",
            fn=lambda: bench_pipeline_multiprocessing(mp_pool, chunks),
            warmups=1, repeats=max(3, args.repeats - 1),
            throughput_items=n_chunks, throughput_unit="chunks/s",
            notes="Pre-warmed reused ProcessPoolExecutor (measures steady-state IPC + multi-core)",
        ))
    records.append(run_bench(
        track="Track1_CPU",
        workload="1F_concurrency_pipeline",
        implementation=f"Python asyncio.Queue ({workers}W)",
        fn=lambda: bench_pipeline_asyncio(chunks, workers),
        warmups=1, repeats=max(3, args.repeats - 1),
        throughput_items=n_chunks, throughput_unit="chunks/s",
    ))
    if njit is not None:
        chunks_np = [np.frombuffer(c, dtype=np.uint8) for c in chunks]
        with ThreadPoolExecutor(max_workers=workers) as nb_pool:
            records.append(run_bench(
                track="Track1_CPU",
                workload="1F_concurrency_pipeline",
                implementation=f"Python Numba nogil+Pool ({workers}T)",
                fn=lambda: bench_pipeline_numba_threads(nb_pool, chunks_np),
                warmups=2, repeats=args.repeats,
                throughput_items=n_chunks, throughput_unit="chunks/s",
                notes="Reused ThreadPoolExecutor calling @njit(nogil=True) per chunk (measures Python future dispatch overhead)",
            ))
        chunks_2d = np.vstack(chunks_np)
        records.append(run_bench(
            track="Track1_CPU",
            workload="1F_concurrency_pipeline",
            implementation=f"Python Numba (@njit prange)",
            fn=lambda: bench_pipeline_numba_prange(chunks_2d),
            warmups=2, repeats=args.repeats,
            throughput_items=n_chunks, throughput_unit="chunks/s",
            notes="Full native parallel loop via Numba @njit(parallel=True) + prange",
        ))

    save_results(
        args.out,
        records,
        meta={
            "ndjson_lines": n_lines,
            "rag_shape": list(corpus.shape),
            "queries": queries.shape[0],
            "graph_nodes": len(indptr) - 1,
            "graph_edges": n_edges,
            "pipe_chunks": n_chunks,
        },
    )


if __name__ == "__main__":
    main()
