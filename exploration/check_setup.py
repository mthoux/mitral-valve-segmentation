import time
import torch

# Is the Apple GPU backend (MPS = Metal Performance Shaders) available?
print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

# Pick the GPU if possible, otherwise fall back to the CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# Tiny speed test: multiply two big random matrices, on CPU then on the chosen device
for dev in ["cpu", device]:
    a = torch.randn(2000, 2000, device=dev)
    b = torch.randn(2000, 2000, device=dev)
    # Warm-up: the very first GPU call is slow (setup cost), so we don't time it
    c = a @ b
    if dev != "cpu":
        torch.mps.synchronize()
    start = time.time()
    for _ in range(20):
        c = a @ b  # matrix multiplication
    if dev != "cpu":
        torch.mps.synchronize()  # GPU runs asynchronously: wait until it is really done
    print(f"{str(dev):4s}: {time.time() - start:.2f} s")
