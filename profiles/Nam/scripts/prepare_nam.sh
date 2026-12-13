#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
env_dir=${M33_SEGMAN_ENV:-$HOME/.local/share/a036/nam-env}
cache=${M33_SEGMAN_CACHE:-$HOME/.cache/a036/nam-build}
stage='kiểm tra GPU'
trap 'status=$?; printf "Lỗi cài SegMAN tại bước %s (dòng %s, mã %s).\n" "$stage" "$LINENO" "$status" >&2; exit "$status"' ERR
mkdir -p "$cache"
cd "$repo"

if ! nvidia-smi --query-gpu=name --format=csv,noheader; then
    echo 'Kiểm tra NVIDIA và WSL2 trước khi cài đặt.' >&2
    exit 1
fi

stage='chuẩn bị Python 3.11'
echo "[SegMAN] $stage"
if [[ ! -x "$cache/bin/micromamba" ]]; then
    curl -fLsS --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/2.1.1 |
        tar -xj -C "$cache" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$cache/mamba"
micromamba="$cache/bin/micromamba"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$micromamba" create -y -p "$env_dir" -c conda-forge 'python=3.11' pip
fi
py="$env_dir/bin/python"
export PATH="$env_dir/bin:$PATH"
"$py" --version

if [[ ! -e "$cache/deps-torch260-cu126" ]]; then
    stage='cài PyTorch 2.6 và torchvision'
    echo "[SegMAN] $stage"
    "$py" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 torchvision==0.21.0
    stage='cài NATTEN 0.17.5'
    echo "[SegMAN] $stage"
    "$py" -m pip install 'natten==0.17.5+torch260cu126' --find-links https://whl.natten.org
    stage='cài các thư viện SegMAN'
    echo "[SegMAN] $stage"
    "$py" -m pip install 'mmcv-lite==2.2.0' 'mmengine==0.10.7' 'timm==0.9.16' 'einops==0.8.1' \
        'numpy==2.2.6' 'opencv-python==4.11.0.86' 'Pillow>=10.1' 'cvat-sdk[masks]==2.83.0' \
        'setuptools<81' wheel ninja packaging pyyaml matplotlib requests
    touch "$cache/deps-torch260-cu126"
fi

stage='chuẩn bị mã SegMAN và xác định kiến trúc GPU'
echo "[SegMAN] $stage"
arch=$("$py" -c 'import torch; a, b = torch.cuda.get_device_capability(); print(f"{a}{b}")')
echo "[SegMAN] Kiến trúc CUDA sm_$arch"
"$py" scripts/prepare_segman.py --source "$cache/upstream" --arch "$arch"
if [[ ! -e "$cache/oflex-sm$arch" ]] || ! "$py" -c 'import torch; import selective_scan_cuda_oflex'; then
    if [[ "$arch" -ge 100 ]] || ! command -v nvcc >/dev/null || ! nvcc --version | grep 'release 12\.' >/dev/null; then
        if [[ "$arch" -ge 100 ]]; then
            echo 'Use the T4 runtime for this CUDA 12.6 build.' >&2
            exit 1
        fi
        stage='cài trình biên dịch NVIDIA CUDA 12.6'
        echo "[SegMAN] $stage"
        "$micromamba" install -y -p "$env_dir" -c nvidia/label/cuda-12.6.3 -c conda-forge \
            'cuda-nvcc=12.6' 'cuda-cudart-dev=12.6' 'cuda-cccl=12.6' 'cuda-driver-dev=12.6'
        export CUDA_HOME="$env_dir"
    else
        CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
        export CUDA_HOME
    fi
    stage='biên dịch Selective Scan Oflex'
    echo "[SegMAN] $stage"
    "$CUDA_HOME/bin/nvcc" --version
    # Conda's CUDA headers use the target directory, while PyTorch's NVIDIA wheels
    # supply the cuBLAS, cuSPARSE and cuSOLVER headers used by ATen.
    nvidia_packages=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
    for component in "$nvidia_packages"/* "$CUDA_HOME/targets/x86_64-linux"; do
        if [[ -d "$component/include" ]]; then
            export CPATH="$component/include${CPATH:+:$CPATH}"
        fi
        if [[ -d "$component/lib" ]]; then
            export LIBRARY_PATH="$component/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
        fi
    done
    export MAX_JOBS=2
    "$py" -m pip install -v --no-build-isolation --no-deps --force-reinstall "$cache/segman_oflex"
    touch "$cache/oflex-sm$arch"
fi

stage='kiểm tra NATTEN và Oflex trên GPU'
echo "[SegMAN] $stage"
"$py" scripts/smoke_segman_cuda.py --kernels-only
