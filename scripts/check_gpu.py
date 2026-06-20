"""Quick local CUDA/PyTorch environment check.

Run this after activating the intended Python environment:

    python scripts/check_gpu.py

It does not modify the system. It only reports whether the installed PyTorch
build can see CUDA and the NVIDIA GPU.
"""

import os
import sys

import torch


def main() -> None:
    print(f"Python executable: {sys.executable}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}")

    if not torch.cuda.is_available():
        print()
        print("Result: CUDA is not available to this PyTorch installation.")
        print("Likely causes:")
        print("- CPU-only PyTorch is installed in this environment.")
        print("- NVIDIA driver is missing or not visible.")
        print("- CUDA-enabled PyTorch wheel/conda package is incompatible with the driver.")
        return

    device_index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_index)
    total_memory_gb = props.total_memory / (1024.0**3)

    print(f"Current CUDA device index: {device_index}")
    print(f"GPU name: {torch.cuda.get_device_name(device_index)}")
    print(f"Compute capability: {props.major}.{props.minor}")
    print(f"Total VRAM: {total_memory_gb:.2f} GB")

    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"CUDA tensor test mean: {y.mean().item():.6f}")
    print()
    print("Result: CUDA check PASSED.")


if __name__ == "__main__":
    main()
