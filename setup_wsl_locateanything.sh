#!/usr/bin/env bash
set -euo pipefail

# Recommended route: run this inside WSL2 or Linux with an NVIDIA GPU.
# The model card lists Linux as the supported OS for this model release.
#
# If venv creation fails with ensurepip errors, run this first:
#   sudo apt update
#   sudo apt install -y python3-full python3-venv python3-pip git build-essential

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! python3 -m venv .venv; then
  echo ""
  echo "Failed to create .venv. On Ubuntu, install the venv package and rerun:"
  echo "  sudo apt update"
  echo "  sudo apt install -y python3-full python3-venv python3-pip git build-essential"
  echo "  rm -rf .venv"
  echo "  bash setup_wsl_locateanything.sh"
  exit 1
fi

source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

# Install a CUDA-enabled PyTorch build that matches your machine.
# Check https://pytorch.org/get-started/locally/ for the current selector output.
# Example for CUDA 12.8 builds:
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

mkdir -p external models
if [ ! -d external/eagle/.git ]; then
  git clone https://github.com/NVlabs/Eagle.git external/eagle
fi

# Install LocateAnything source package.
python -m pip install -e external/eagle/Embodied

# Optional: pre-download the Hugging Face model after accepting the NVIDIA license.
python -m pip install --upgrade "huggingface_hub[cli]"
huggingface-cli download nvidia/LocateAnything-3B --local-dir models/LocateAnything-3B

echo "Done. Model directory: $SCRIPT_DIR/models/LocateAnything-3B"
