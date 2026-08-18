$ErrorActionPreference = "Stop"

# This script only prepares the local smoke-test utilities on Windows.
# Full LocateAnything deployment is recommended in WSL2/Linux because the
# model card lists Linux as the supported OS and the package includes Linux-
# oriented CUDA dependencies such as deepspeed/triton/bitsandbytes.

$Python = "C:\Users\Administrator\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $Python -m pip install --upgrade pillow
& $Python .\generate_synthetic_cases.py

Write-Host ""
Write-Host "Synthetic cases are ready."
Write-Host "For real model inference, run setup_wsl_locateanything.sh inside WSL2/Linux,"
Write-Host "then run run_locateanything_car_eval.py from this directory."
