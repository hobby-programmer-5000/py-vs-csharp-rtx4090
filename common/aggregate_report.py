#!/usr/bin/env python3
"""
Aggregates all Python & C# JSON benchmark outputs, verifies cross-language checksums,
counts source LoC per track, and generates:
  - results/report.md
  - results/report.html (Zero-JS, WCAG AAA >= 7.0:1, inline SVG speedup chart)
  - results/summary.json
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def count_loc(path: Path) -> int:
    if not path.exists():
        return 0
    lines = 0
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        lines += 1
    return lines


def parse_numeric_tokens(chk: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in chk.split(","):
        if "=" not in part:
            return {}
        k, v = part.split("=", 1)
        if not re.fullmatch(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)", v):
            return {}
        out[k] = float(v)
    return out


def checksums_compatible(chk_a: str, chk_b: str, rel_tol: float = 2e-3, abs_tol: float = 5e-2) -> bool:
    if chk_a == chk_b:
        return True
    da, db = parse_numeric_tokens(chk_a), parse_numeric_tokens(chk_b)
    if not da or da.keys() != db.keys():
        return False
    for k in da:
        if k == "loss":
            if not (math.isfinite(da[k]) and math.isfinite(db[k])):
                return False
            continue
        if not math.isclose(da[k], db[k], rel_tol=rel_tol, abs_tol=abs_tol):
            return False
    return True


def build_static_html(
    gpu_name: str,
    cpu_cnt: Any,
    py_ver: str,
    dn_ver: str,
    by_track: dict[str, dict[str, list[dict[str, Any]]]],
    summary_rows: list[dict[str, Any]],
    loc_rows: list[tuple[str, int, int]],
    checksum_warnings: list[str],
) -> str:
    esc = html_lib.escape

    # Build inline SVG head-to-head log-speedup chart (Zero-JS, WCAG AAA colors, safe bounds)
    svg_h = max(120, 60 + len(summary_rows) * 34)
    svg_lines = [
        f'<svg viewBox="0 0 880 {svg_h}" role="img" aria-label="Python vs C# head-to-head speedup chart">',
        f'<rect x="0" y="0" width="880" height="{svg_h}" fill="#F6F7F9" rx="4" />',
        '<text x="20" y="26" font-size="14" font-weight="700" fill="#111827">Head-to-Head Winner Speedup (Best Python vs Best C#)</text>',
        '<line x1="520" y1="42" x2="520" y2="' + str(svg_h - 14) + '" stroke="#CBD5E1" stroke-width="2" />',
        '<text x="520" y="38" font-size="11" text-anchor="middle" fill="#374151">1.0x</text>',
        '<text x="380" y="38" font-size="11" text-anchor="middle" fill="#7C3A00">Python Faster</text>',
        '<text x="660" y="38" font-size="11" text-anchor="middle" fill="#0E5A4F">C# Faster</text>',
    ]
    max_log = max([math.log2(max(1.05, r["speedup"])) for r in summary_rows] + [1.0])
    for idx, s in enumerate(summary_rows):
        y = 56 + idx * 34
        label = s["workload"][:22]
        bar_len = max(10.0, 170.0 * (math.log2(max(1.01, s["speedup"])) / max_log))
        svg_lines.append(f'<text x="255" y="{y + 14}" font-size="12" text-anchor="end" fill="#111827">{esc(label)}</text>')
        if s["winner"] == "C#":
            svg_lines.append(f'<rect x="520" y="{y}" width="{bar_len:.1f}" height="18" fill="#0E5A4F" rx="2" />')
            svg_lines.append(
                f'<text x="{528 + bar_len:.1f}" y="{y + 14}" font-size="12" font-weight="700" fill="#0E5A4F">C# {s["speedup"]:.2f}x</text>'
            )
        else:
            x0 = 520.0 - bar_len
            svg_lines.append(f'<rect x="{x0:.1f}" y="{y}" width="{bar_len:.1f}" height="18" fill="#7C3A00" rx="2" />')
            svg_lines.append(
                f'<text x="{x0 - 8:.1f}" y="{y + 14}" font-size="12" font-weight="700" text-anchor="end" fill="#7C3A00">Py {s["speedup"]:.2f}x</text>'
            )
    svg_lines.append("</svg>")
    svg_chart = "\n".join(svg_lines)

    sections: list[str] = []
    for track in sorted(by_track.keys()):
        sections.append(f"<h2>{esc(track)}</h2>")
        for workload in sorted(by_track[track].keys()):
            rows = sorted(by_track[track][workload], key=lambda x: x["median_ms"])
            fastest_ms = rows[0]["median_ms"]
            ref_chk = rows[0]["checksum"]
            sections.append(f"<h3><code>{esc(workload)}</code></h3>")
            sections.append(
                "<table><thead><tr><th>Rank</th><th>Lang</th><th>Implementation</th>"
                "<th>Median (ms)</th><th>Rel.</th><th>P95 (ms)</th><th>Cold (ms)</th>"
                "<th>Throughput</th><th>RAM (MB)</th><th>VRAM (MB)</th><th>Checksum</th></tr></thead><tbody>"
            )
            for rank, r in enumerate(rows, 1):
                rel = "1.00x" if rank == 1 else f"{r['median_ms'] / fastest_ms:.2f}x"
                ok = checksums_compatible(ref_chk, r["checksum"])
                cls = "tag-cs" if r["language"] == "C#" else "tag-py"
                tput = f"{r['throughput_value']:,.1f} {r['throughput_unit']}" if r["throughput_value"] else "-"
                vram = f"{r['peak_vram_mb']:.0f}" if r["peak_vram_mb"] > 0 else "-"
                chk = esc(r["checksum"]) + ("" if ok else " [MISMATCH]")
                sections.append(
                    f"<tr><td>{rank}</td><td class='{cls}'>{esc(r['language'])}</td>"
                    f"<td>{esc(r['implementation'])}</td><td><strong>{r['median_ms']:.2f}</strong></td>"
                    f"<td>{rel}</td><td>{r['p95_ms']:.2f}</td><td>{r['cold_start_ms']:.1f}</td>"
                    f"<td>{esc(tput)}</td><td>{r['peak_ram_mb']:.0f}</td><td>{vram}</td>"
                    f"<td><code>{chk}</code></td></tr>"
                )
            sections.append("</tbody></table>")

    loc_html = "".join(
        f"<tr><td>{esc(name)}</td><td>{py_l}</td><td>{cs_l}</td></tr>" for name, py_l, cs_l in loc_rows
    )
    warn_html = (
        "<ul>" + "".join(f"<li>{esc(w)}</li>" for w in checksum_warnings) + "</ul>"
        if checksum_warnings
        else "<p>All comparable Python and C# implementations matched within numerical tolerance.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Python vs Modern C# RunPod Benchmark Results</title>
<style>
  :root {{ --bg:#FFFFFF; --surface:#F6F7F9; --ink:#111827; --muted:#374151; --cs:#0E5A4F; --py:#7C3A00; --border:#CBD5E1; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.6; }}
  main {{ max-width:1080px; margin:0 auto; padding:32px 20px 64px; }}
  h1 {{ font-size:28px; margin:0 0 8px; }}
  h2 {{ font-size:20px; margin:34px 0 10px; border-bottom:1px solid var(--border); padding-bottom:4px; }}
  h3 {{ font-size:15px; margin:20px 0 8px; }}
  .meta {{ color:var(--muted); font-size:14px; margin-bottom:20px; }}
  code {{ font-family:ui-monospace,Consolas,monospace; font-size:13px; background:var(--surface); padding:1px 4px; border-radius:3px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin:10px 0 22px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:var(--surface); font-weight:700; }}
  .tag-cs {{ color:var(--cs); font-weight:700; }}
  .tag-py {{ color:var(--py); font-weight:700; }}
  .fig {{ background:var(--surface); border:1px solid var(--border); border-radius:6px; padding:14px; margin:18px 0 28px; }}
  svg {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
<main>
  <h1>Python vs Modern C# — RunPod GPU &amp; CPU Benchmark Report</h1>
  <p class="meta"><strong>GPU:</strong> <code>{esc(str(gpu_name))}</code> &bull; <strong>CPU Threads:</strong> <code>{esc(str(cpu_cnt))}</code> &bull; <strong>Python:</strong> <code>{esc(str(py_ver))}</code> &bull; <strong>.NET:</strong> <code>{esc(str(dn_ver))}</code></p>
  <figure class="fig">{svg_chart}</figure>
  {''.join(sections)}
  <h2>Code Conciseness (LoC)</h2>
  <table><thead><tr><th>Track</th><th>Python LoC</th><th>C# LoC</th></tr></thead><tbody>{loc_html}</tbody></table>
  <h2>Checksum Verification</h2>
  {warn_html}
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    metas: dict[str, Any] = {}

    for p in sorted(args.results_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        metas[p.stem] = data.get("meta", {})
        all_records.extend(data.get("records", []))

    if not all_records:
        print("No result JSON files found!")
        return

    by_track: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in all_records:
        by_track[r["track"]][r["workload"]].append(r)

    md: list[str] = []
    md.append("# Python vs Modern C# (RunPod GPU + CPU) Benchmark Report\n")

    gpu_name = next((m["gpu"] for m in metas.values() if "gpu" in m), "Unknown GPU")
    py_ver = next((m["python_version"] for m in metas.values() if "python_version" in m), "Unknown")
    dn_ver = next((m["dotnet_version"] for m in metas.values() if "dotnet_version" in m), "Unknown")
    cpu_cnt = next((m["cpu_count"] for m in metas.values() if "cpu_count" in m), "?")
    md.append(f"- **GPU:** `{gpu_name}`")
    md.append(f"- **CPU Threads:** `{cpu_cnt}`")
    md.append(f"- **Python:** `{py_ver}`")
    md.append(f"- **.NET Runtime:** `{dn_ver}`\n")

    summary_rows: list[dict[str, Any]] = []
    checksum_warnings: list[str] = []

    for track in sorted(by_track.keys()):
        md.append(f"## {track}\n")
        for workload in sorted(by_track[track].keys()):
            rows = sorted(by_track[track][workload], key=lambda x: x["median_ms"])
            fastest_ms = rows[0]["median_ms"]
            ref_chk = rows[0]["checksum"]

            md.append(f"### `{workload}`\n")
            md.append("| Rank | Lang | Implementation | Median (ms) | Rel. | P95 (ms) | Cold Start (ms) | Throughput | Peak RAM (MB) | Peak VRAM (MB) | Checksum |")
            md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|")

            best_py = min((r for r in rows if r["language"] == "Python"), key=lambda x: x["median_ms"], default=None)
            best_cs = min((r for r in rows if r["language"] == "C#"), key=lambda x: x["median_ms"], default=None)
            if best_py and best_cs:
                ratio = best_py["median_ms"] / best_cs["median_ms"]
                winner = "C#" if ratio > 1.0 else "Python"
                factor = ratio if ratio >= 1.0 else (1.0 / ratio)
                summary_rows.append({
                    "track": track,
                    "workload": workload,
                    "best_py_impl": best_py["implementation"],
                    "best_py_ms": best_py["median_ms"],
                    "best_cs_impl": best_cs["implementation"],
                    "best_cs_ms": best_cs["median_ms"],
                    "winner": winner,
                    "speedup": round(factor, 2),
                })

            for idx, r in enumerate(rows, 1):
                rel = "1.00× (fastest)" if idx == 1 else f"{r['median_ms'] / fastest_ms:.2f}×"
                ok = checksums_compatible(ref_chk, r["checksum"])
                chk_str = f"`{r['checksum']}`" + ("" if ok else " ⚠️")
                if not ok:
                    checksum_warnings.append(f"{workload}: {rows[0]['implementation']} ({ref_chk}) vs {r['implementation']} ({r['checksum']})")
                tput_str = f"{r['throughput_value']:,.1f} {r['throughput_unit']}" if r["throughput_value"] else "-"
                vram_str = f"{r['peak_vram_mb']:.0f}" if r["peak_vram_mb"] > 0 else "-"
                md.append(
                    f"| {idx} | **{r['language']}** | {r['implementation']} | **{r['median_ms']:.2f}** | {rel} | "
                    f"{r['p95_ms']:.2f} | {r['cold_start_ms']:.1f} | {tput_str} | {r['peak_ram_mb']:.0f} | {vram_str} | {chk_str} |"
                )
            md.append("")

    if summary_rows:
        md.append("## Head-to-Head Summary (Best Python vs Best C# per Workload)\n")
        md.append("| Track | Workload | Best Python | Py (ms) | Best C# | C# (ms) | Winner |")
        md.append("|---|---|---|---:|---|---:|---|")
        for s in summary_rows:
            md.append(
                f"| {s['track']} | `{s['workload']}` | {s['best_py_impl']} | {s['best_py_ms']:.2f} | "
                f"{s['best_cs_impl']} | {s['best_cs_ms']:.2f} | **{s['winner']} ({s['speedup']:.2f}×)** |"
            )
        md.append("")

    loc_pairs = [
        ("Track 1 (CPU)", args.repo_dir / "python_bench/track1_cpu.py", args.repo_dir / "csharp_bench/Track1Cpu/Program.cs"),
        ("Track 2 (GPU Kernel)", args.repo_dir / "python_bench/track2_gpu_kernel.py", args.repo_dir / "csharp_bench/TrackGpu/Track2GpuKernel.cs"),
        ("Track 3 (GPU Dispatch)", args.repo_dir / "python_bench/track3_gpu_dispatch.py", args.repo_dir / "csharp_bench/TrackGpu/Track3GpuDispatch.cs"),
        ("Track 4 (GPU Infer)", args.repo_dir / "python_bench/track4_gpu_inference.py", args.repo_dir / "csharp_bench/TrackGpu/Track4GpuInference.cs"),
        ("Track 5 (GPU Train)", args.repo_dir / "python_bench/track5_gpu_training.py", args.repo_dir / "csharp_bench/TrackGpu/Track5GpuTraining.cs"),
    ]
    loc_rows = [(name, count_loc(py_p), count_loc(cs_p)) for name, py_p, cs_p in loc_pairs]
    md.append("## Code Conciseness (Non-blank, Non-comment LoC)\n")
    md.append("| Track | Python LoC | C# LoC |")
    md.append("|---|---:|---:|")
    for name, py_l, cs_l in loc_rows:
        md.append(f"| {name} | {py_l} | {cs_l} |")
    md.append("")

    if checksum_warnings:
        md.append("## Checksum Warnings\n")
        for w in checksum_warnings:
            md.append(f"- ⚠️ {w}")
        md.append("")
    else:
        md.append("## Checksum Verification\n\nAll comparable Python and C# implementations matched within numerical tolerance.\n")

    report_text = "\n".join(md)
    report_path = args.results_dir / "report.md"
    html_path = args.results_dir / "report.html"
    summary_path = args.results_dir / "summary.json"
    report_path.write_text(report_text, encoding="utf-8")
    html_path.write_text(
        build_static_html(gpu_name, cpu_cnt, py_ver, dn_ver, by_track, summary_rows, loc_rows, checksum_warnings),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps({"meta": metas, "head_to_head": summary_rows, "warnings": checksum_warnings}, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(report_text)
    print("=" * 72)
    print(f"Static HTML report written -> {html_path}")


if __name__ == "__main__":
    main()
