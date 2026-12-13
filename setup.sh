#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  Python vs Modern C# (RunPod GPU + CPU) Environment Setup"
echo "============================================================"

# 1. Inspect hardware & CUDA
echo "[1/5] Checking GPU & CPU..."
nvidia-smi || { echo "ERROR: nvidia-smi not found. Are you on a GPU pod?"; exit 1; }
lscpu | grep -E "Model name|CPU\(s\)|Flags" | head -n 5 || true
nvcc --version || echo "Note: nvcc not in PATH (checking /usr/local/cuda/bin)"

# 2. System dependencies for .NET NativeAOT (clang, zlib, icu) & Python
echo "[2/5] Installing system packages (clang, zlib1g-dev, libicu, curl, unzip)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq clang zlib1g-dev libicu-dev libssl-dev curl ca-certificates git pciutils >/dev/null

# 3. Install latest .NET SDK (try .NET 11 -> fallback .NET 10 LTS -> fallback .NET 9)
echo "[3/5] Installing .NET SDK..."
export DOTNET_ROOT="${HOME}/.dotnet"
export PATH="${DOTNET_ROOT}:${DOTNET_ROOT}/tools:${PATH}"

if ! command -v dotnet >/dev/null 2>&1; then
    # Private temp file instead of a fixed /tmp name; -f stops on an HTTP error instead of running the error page.
    dotnet_install="$(mktemp)"
    curl -fsSL https://dot.net/v1/dotnet-install.sh -o "${dotnet_install}"
    if bash "${dotnet_install}" --channel 11.0 --install-dir "${DOTNET_ROOT}"; then
        echo "Installed .NET 11.0 SDK"
    elif bash "${dotnet_install}" --channel 10.0 --install-dir "${DOTNET_ROOT}"; then
        echo "Installed .NET 10.0 LTS SDK"
    else
        bash "${dotnet_install}" --channel 9.0 --install-dir "${DOTNET_ROOT}"
        echo "Installed .NET 9.0 SDK"
    fi
    rm -f "${dotnet_install}"
fi
dotnet --info | head -n 20

# Persist DOTNET_ROOT in ~/.bashrc if not already present
if ! grep -q 'DOTNET_ROOT' "${HOME}/.bashrc" 2>/dev/null; then
    {
        echo 'export DOTNET_ROOT="$HOME/.dotnet"'
        echo 'export PATH="$DOTNET_ROOT:$DOTNET_ROOT/tools:$PATH"'
    } >> "${HOME}/.bashrc"
fi

# 4. Install Python benchmark packages
echo "[4/5] Installing Python packages..."
python3 -m pip install --upgrade pip -q
# Note: RunPod PyTorch image already ships with torch + triton + CUDA 12.x.
# We pin onnxruntime-gpu==1.26.0 to match CUDA 12.8 + cuDNN 9 alongside TorchSharp 0.107.0.
python3 -m pip install -q \
    numpy \
    scipy \
    numba \
    orjson \
    psutil \
    onnx \
    "onnxruntime-gpu==1.26.0" \
    cupy-cuda12x

python3 - <<'PY'
import torch, numpy, numba, orjson, onnxruntime as ort
print(f"Python torch={torch.__version__}, cuda_avail={torch.cuda.is_available()}, cuda_ver={torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"numpy={numpy.__version__}, numba={numba.__version__}, orjson={orjson.__version__}")
print(f"onnxruntime={ort.__version__}, providers={ort.get_available_providers()}")
try:
    import triton
    print(f"triton={triton.__version__}")
except Exception as e:
    print(f"triton unavailable: {e}")
try:
    import cupy
    print(f"cupy={cupy.__version__}")
except Exception as e:
    print(f"cupy unavailable: {e}")
PY

# 5. Pre-restore & build C# projects so RunPod timing runs stay clean
echo "[5/5] Restoring & building C# benchmark projects..."
DOTNET_MAJOR=$(dotnet --version | cut -d. -f1)
TFM="net${DOTNET_MAJOR}.0"
echo "Detected .NET target framework: ${TFM}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Building Track1Cpu (JIT Release)..."
dotnet build "${SCRIPT_DIR}/csharp_bench/Track1Cpu/Track1Cpu.csproj" -c Release -p:BenchTfm="${TFM}"

echo "Publishing Track1Cpu (NativeAOT Release, IlcInstructionSet=native)..."
dotnet publish "${SCRIPT_DIR}/csharp_bench/Track1Cpu/Track1Cpu.csproj" \
    -c Release -r linux-x64 \
    -p:BenchTfm="${TFM}" \
    -p:PublishAot=true \
    -p:OptimizationPreference=Speed \
    -p:IlcInstructionSet=native \
    -o "${SCRIPT_DIR}/csharp_bench/Track1Cpu/publish-aot"

echo "Building TrackGpu (Release, Linux CUDA 12.8 packages)..."
dotnet build "${SCRIPT_DIR}/csharp_bench/TrackGpu/TrackGpu.csproj" -c Release -p:BenchTfm="${TFM}"

echo ""
echo "Setup complete! Next run:"
echo "  bash run_all.sh"
