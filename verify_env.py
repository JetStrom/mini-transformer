"""Step 1: Environment verification script.
Run this to confirm Python, PyTorch, and CUDA are working correctly.
"""
import sys
import torch

print("=== Environment Check ===\n")

# Python version
print(f"Python:  {sys.version.split()[0]}")

# PyTorch version
print(f"PyTorch: {torch.__version__}")

# CUDA availability
print(f"CUDA:    {torch.version.cuda if torch.cuda.is_available() else 'NOT AVAILABLE'}")

if torch.cuda.is_available():
    print(f"GPU:     {torch.cuda.get_device_name(0)}")
else:
    print("\n[!] CUDA is not available. Training will be very slow on CPU.")
    sys.exit(1)

# Quick GPU smoke test: create tensors on GPU, do a matmul
print("\n=== GPU Smoke Test ===\n")
a = torch.randn(3, 3, device="cuda")  # random 3x3 matrix on GPU
b = torch.randn(3, 3, device="cuda")
c = a @ b  # matrix multiply
print(f"Created two 3x3 tensors on GPU and multiplied them.")
print(f"Result device: {c.device}")
print(f"Result:\n{c}")

print("\n[OK] Everything looks good!")
