"""Pre-flight check: is PyTorch seeing your NVIDIA GPU?

Run:  python check_gpu.py

Expected with a compatible setup:
  torch 2.5.1+cu121, CUDA build: 12.1
  cuda available: True
  device: an NVIDIA CUDA-capable GPU

If cuda available is False, read the hint printed below — it tells you
whether PyTorch itself is a CPU-only build or the driver/GPU is missing.
"""
import shutil
import subprocess
import sys

import torch

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM: {total:.1f} GB")
    print("OK — GPU is visible. You can run generate.py.")
else:
    print()
    if torch.version.cuda is None or "+cu" not in torch.__version__:
        print("PROBLEM: this is a CPU-only PyTorch build (no +cu121 in the")
        print("version above). It cannot see any GPU, even a working one.")
        print("Fix: reinstall the CUDA build:")
        print("  pip uninstall -y torch torchvision xformers")
        print("  pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 "
              "--index-url https://download.pytorch.org/whl/cu121")
    else:
        print("PROBLEM: PyTorch has CUDA, but no GPU is visible.")
        print("Check the NVIDIA driver — run this in a terminal:")
        print("  nvidia-smi")
        print("If nvidia-smi is not found or shows no devices, install the")
        print("driver from nvidia.com (or GeForce Experience) and restart.")

print()
if shutil.which("nvidia-smi"):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv"], capture_output=True,
                             text=True, timeout=15)
        print("nvidia-smi says:")
        print(out.stdout.strip() or out.stderr.strip())
    except Exception as e:
        print(f"nvidia-smi failed to run: {e}")
else:
    print("nvidia-smi was NOT found on PATH — the NVIDIA driver may not be")
    print("installed, or its folder is not on PATH.")
