#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export DOTNET_ROOT="${HOME}/.dotnet"
export PATH="${DOTNET_ROOT}:${DOTNET_ROOT}/tools:${PATH}"

# Wire CUDA + cuDNN 9 shared libraries (including Python's nvidia wheel libs) for ONNX Runtime GPU C# & Python
NVIDIA_PY_LIBS=$(python3 - <<'PY'
import glob, site
dirs = []
for sp in site.getsitepackages() + [site.getusersitepackages()]:
    dirs.extend(glob.glob(f"{sp}/nvidia/*/lib"))
print(":".join(dict.fromkeys(dirs)))
PY
)
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64:${NVIDIA_PY_LIBS}:${LD_LIBRARY_PATH:-}"

# Match OpenBLAS/OpenMP/Numba threads to cgroup v2 container CPU quota (same as .NET Environment.ProcessorCount)
CGROUP_CPUS=$(python3 - <<'PY'
from pathlib import Path
import os
try:
    raw = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
    if len(raw) == 2 and raw[0] != "max":
        q, p = int(raw[0]), int(raw[1])
        if q > 0 and p > 0:
            print(max(1, (q + p - 1) // p))
            raise SystemExit(0)
except OSError:
    pass
print(min(os.cpu_count() or 4, 16))
PY
)
export OPENBLAS_NUM_THREADS="${CGROUP_CPUS}"
export OMP_NUM_THREADS="${CGROUP_CPUS}"
export NUMBA_NUM_THREADS="${CGROUP_CPUS}"
echo "Configured container-fair thread limit: ${CGROUP_CPUS}"

QUICK_FLAG=""
if [[ "${1:-}" == "--quick" ]]; then
    QUICK_FLAG="--quick"
    echo "Running in --quick smoke-test mode!"
fi

mkdir -p results data

echo "============================================================"
echo "  Step 1/4: Generating shared deterministic benchmark data"
echo "============================================================"
if [[ ! -f data/manifest.json ]] || [[ -n "${QUICK_FLAG}" ]]; then
    python3 common/generate_data.py --out-dir data ${QUICK_FLAG}
else
    echo "Reusing existing data/ (delete data/manifest.json to regenerate)"
fi

DOTNET_MAJOR=$(dotnet --version | cut -d. -f1)
TFM="net${DOTNET_MAJOR}.0"

TRACK1_JIT="csharp_bench/Track1Cpu/bin/Release/${TFM}/Track1Cpu"
TRACK1_AOT="csharp_bench/Track1Cpu/publish-aot/Track1Cpu"
TRACK_GPU_DLL="csharp_bench/TrackGpu/bin/Release/${TFM}/TrackGpu.dll"

if [[ ! -f "${TRACK1_AOT}" ]]; then
    echo "Building C# binaries for ${TFM}..."
    dotnet build csharp_bench/Track1Cpu/Track1Cpu.csproj -c Release -p:BenchTfm="${TFM}"
    dotnet publish csharp_bench/Track1Cpu/Track1Cpu.csproj -c Release -r linux-x64 \
        -p:BenchTfm="${TFM}" -p:PublishAot=true -p:OptimizationPreference=Speed -p:IlcInstructionSet=native \
        -o csharp_bench/Track1Cpu/publish-aot
fi
if [[ ! -f "${TRACK_GPU_DLL}" ]]; then
    dotnet build csharp_bench/TrackGpu/TrackGpu.csproj -c Release -p:BenchTfm="${TFM}"
fi

run_step() {
    local label="$1"
    shift
    echo ""
    echo ">>> Running: ${label}"
    if "$@"; then
        echo "<<< OK: ${label}"
    else
        echo "<<< FAILED (continuing): ${label}" | tee -a results/errors.log
    fi
}

echo "============================================================"
echo "  Step 2/4: Running Python Benchmark Suite (Tracks 1-5)"
echo "============================================================"
run_step "Python Track 1 (CPU)"          python3 python_bench/track1_cpu.py --data-dir data --out results/py_track1_cpu.json
run_step "Python Track 2 (GPU Kernels)"  python3 python_bench/track2_gpu_kernel.py --data-dir data --out results/py_track2_gpu_kernel.json
run_step "Python Track 3 (GPU Dispatch)" python3 python_bench/track3_gpu_dispatch.py --out results/py_track3_gpu_dispatch.json
run_step "Python Track 4 (GPU Infer)"    python3 python_bench/track4_gpu_inference.py --data-dir data --out results/py_track4_gpu_inference.json
run_step "Python Track 5 (GPU Train)"    python3 python_bench/track5_gpu_training.py --data-dir data --out results/py_track5_gpu_training.json

echo "============================================================"
echo "  Step 3/4: Running Modern C# Benchmark Suite (Tracks 1-5)"
echo "============================================================"
run_step "C# Track 1 (CPU CoreCLR JIT)"  "${TRACK1_JIT}" --data-dir data --out results/cs_track1_cpu_jit.json --tag JIT
run_step "C# Track 1 (CPU NativeAOT)"    "${TRACK1_AOT}" --data-dir data --out results/cs_track1_cpu_aot.json --tag NativeAOT
run_step "C# Track 2 (GPU ILGPU/cuBLAS)" dotnet "${TRACK_GPU_DLL}" --track 2 --data-dir data --out results/cs_track2_gpu_kernel.json
run_step "C# Track 3 (GPU Dispatch)"     dotnet "${TRACK_GPU_DLL}" --track 3 --data-dir data --out results/cs_track3_gpu_dispatch.json
run_step "C# Track 4 (GPU ORT Infer)"    dotnet "${TRACK_GPU_DLL}" --track 4 --data-dir data --out results/cs_track4_gpu_inference.json
run_step "C# Track 5 (GPU TorchSharp)"   dotnet "${TRACK_GPU_DLL}" --track 5 --data-dir data --out results/cs_track5_gpu_training.json

echo "============================================================"
echo "  Step 4/4: Aggregating results & verifying checksums"
echo "============================================================"
python3 common/aggregate_report.py --results-dir results --repo-dir "${SCRIPT_DIR}"
echo ""
echo "Full Markdown report saved to: ${SCRIPT_DIR}/results/report.md"
