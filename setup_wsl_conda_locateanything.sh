#!/usr/bin/env bash
set -euo pipefail

# Robust WSL/Linux setup for LocateAnything.
# Use this when Ubuntu's system Python is 3.13, because LocateAnything pins
# numpy<2 and many ML wheels are still smoother on Python 3.10/3.11.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MINIFORGE_DIR="${HOME}/miniforge3"
ENV_NAME="locateanything-py311"

if [ ! -x "${MINIFORGE_DIR}/bin/conda" ]; then
  echo "Installing Miniforge to ${MINIFORGE_DIR}..."
  INSTALLER="/tmp/Miniforge3-Linux-x86_64.sh"
  if command -v wget >/dev/null 2>&1; then
    wget -O "$INSTALLER" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  else
    curl -L -o "$INSTALLER" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  fi
  bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
fi

source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.11 pip
fi

conda activate "$ENV_NAME"
python -m pip install --upgrade pip wheel setuptools

# CUDA-enabled PyTorch. Change cu128 if PyTorch's selector recommends another
# CUDA wheel for your machine.
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Preinstall a Python 3.11-compatible numpy wheel so pip does not try to build
# old numpy from source.
python -m pip install "numpy==1.26.4"

mkdir -p external models
if [ ! -d external/eagle/.git ]; then
  git clone https://github.com/NVlabs/Eagle.git external/eagle
fi

python -m pip install -e external/eagle/Embodied
python -m pip install --upgrade "huggingface_hub[cli]>=0.34,<1.0"
hf download nvidia/LocateAnything-3B --local-dir models/LocateAnything-3B

echo ""
echo "Done."
echo "To use this environment later:"
echo "  source ${MINIFORGE_DIR}/etc/profile.d/conda.sh"
echo "  conda activate ${ENV_NAME}"
echo "Model directory:"
echo "  ${SCRIPT_DIR}/models/LocateAnything-3B"
