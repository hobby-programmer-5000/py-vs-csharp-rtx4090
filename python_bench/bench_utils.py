"""Shared timing (wall-clock + optional cuda.Event + L2 flush), memory (RSS & VRAM), and JSON utilities."""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import psutil
except ImportError:
    psutil = None

try:
    import resource
except ImportError:
    resource = None


@dataclass
class BenchRecord:
    track: str
    workload: str
    language: str
    implementation: str
    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float
    cold_start_ms: float
    throughput_value: float
    throughput_unit: str
    peak_ram_mb: float
    peak_vram_mb: float
    checksum: str
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def get_peak_rss_mb() -> float:
    if resource is not None:
        val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return val / (1024 * 1024)
        return val / 1024.0
    if psutil is not None:
        info = psutil.Process(os.getpid()).memory_info()
        return getattr(info, "peak_wset", info.rss) / (1024 * 1024)
    return 0.0


def get_peak_vram_mb(torch_mod: Any = None) -> float:
    if torch_mod is not None and torch_mod.cuda.is_available():
        return torch_mod.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def reset_vram_stats(torch_mod: Any = None) -> None:
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()


def make_gpu_l2_flusher(torch_mod: Any, size_mb: int = 256) -> Callable[[], None]:
    """Allocate a GPU dummy buffer larger than RTX 4090 L2 (72MB) and zero it between timed runs."""
    n_elems = (size_mb * 1024 * 1024) // 4
    buf = torch_mod.empty(n_elems, dtype=torch_mod.float32, device="cuda")

    def flush() -> None:
        buf.zero_()
        torch_mod.cuda.synchronize()

    return flush


def run_bench(
    *,
    track: str,
    workload: str,
    implementation: str,
    fn: Callable[[], Any],
    sync_fn: Optional[Callable[[], None]] = None,
    pre_iter_fn: Optional[Callable[[], None]] = None,
    use_cuda_events: bool = False,
    warmups: int = 2,
    repeats: int = 7,
    throughput_items: float = 0.0,
    throughput_unit: str = "items/s",
    torch_mod: Any = None,
    notes: str = "",
    extra: Optional[dict[str, Any]] = None,
    language: str = "Python",
) -> BenchRecord:
    """Measure cold start (first call including JIT) and steady-state median/mean/p95."""
    reset_vram_stats(torch_mod)
    if sync_fn:
        sync_fn()

    # Cold start = very first invocation
    t0 = time.perf_counter()
    res = fn()
    if sync_fn:
        sync_fn()
    cold_ms = (time.perf_counter() - t0) * 1000.0

    # Remaining warmups
    for _ in range(max(0, warmups - 1)):
        if pre_iter_fn:
            pre_iter_fn()
        res = fn()
        if sync_fn:
            sync_fn()

    times_ms: list[float] = []
    gpu_event_ms: list[float] = []
    can_use_events = use_cuda_events and torch_mod is not None and torch_mod.cuda.is_available()

    for _ in range(repeats):
        if pre_iter_fn:
            pre_iter_fn()
        if sync_fn:
            sync_fn()

        if can_use_events:
            ev_s = torch_mod.cuda.Event(enable_timing=True)
            ev_e = torch_mod.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev_s.record()
            res = fn()
            ev_e.record()
            if sync_fn:
                sync_fn()
            else:
                torch_mod.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            gpu_event_ms.append(float(ev_s.elapsed_time(ev_e)))
        else:
            t0 = time.perf_counter()
            res = fn()
            if sync_fn:
                sync_fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    # For pure GPU kernels with cuda.Event enabled, report device-side median as extra and primary if requested
    metric_series = gpu_event_ms if can_use_events else times_ms
    times_sorted = sorted(metric_series)
    med = statistics.median(times_sorted)
    mean = statistics.fmean(times_sorted)
    p95_idx = min(len(times_sorted) - 1, int(round(0.95 * (len(times_sorted) - 1))))
    p95 = times_sorted[p95_idx]
    mn = times_sorted[0]

    tput = (throughput_items / (med / 1000.0)) if (throughput_items > 0 and med > 0) else 0.0
    vram = get_peak_vram_mb(torch_mod)
    ram = get_peak_rss_mb()

    ext = dict(extra or {})
    if can_use_events:
        ext["wall_median_ms"] = round(statistics.median(times_ms), 3)
        ext["timing_source"] = "cuda.Event"

    rec = BenchRecord(
        track=track,
        workload=workload,
        language=language,
        implementation=implementation,
        median_ms=round(med, 3),
        mean_ms=round(mean, 3),
        p95_ms=round(p95, 3),
        min_ms=round(mn, 3),
        cold_start_ms=round(cold_ms, 3),
        throughput_value=round(tput, 2),
        throughput_unit=throughput_unit,
        peak_ram_mb=round(ram, 1),
        peak_vram_mb=round(vram, 1),
        checksum=str(res),
        notes=notes,
        extra=ext,
    )
    print(
        f"  [{track}] {workload:34s} | {implementation:28s} | "
        f"med={med:8.2f} ms | cold={cold_ms:8.1f} ms | "
        f"tput={tput:10.1f} {throughput_unit} | chk={rec.checksum}"
    )
    return rec


def save_results(out_path: Path, records: list[BenchRecord], meta: Optional[dict[str, Any]] = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            **(meta or {}),
        },
        "records": [asdict(r) for r in records],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} records -> {out_path}")
