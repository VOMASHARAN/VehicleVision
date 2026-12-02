from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys


def main() -> int:
    print("=== VehicleVision environment check ===")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        print("\n--- nvidia-smi ---")
        result = subprocess.run(
            [nvidia_smi], capture_output=True, text=True, check=False
        )
        print(result.stdout.strip() or result.stderr.strip())
    else:
        print("\nWARNING: nvidia-smi was not found in PATH.")

    print("\n--- Python packages ---")
    for package in ("torch", "torchvision", "rfdetr", "cv2", "supervision", "trackers"):
        found = importlib.util.find_spec(package) is not None
        print(f"{package}: {'installed' if found else 'not installed'}")

    try:
        import torch

        print("\n--- PyTorch CUDA ---")
        print(f"PyTorch: {torch.__version__}")
        print(f"PyTorch CUDA runtime: {torch.version.cuda}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU capability: {torch.cuda.get_device_capability(0)}")
    except Exception as exc:  # diagnostic script should report, not hide, failures
        print(f"PyTorch diagnostic failed: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
