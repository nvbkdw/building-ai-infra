# lab6_granularity.py
import torch
from fp8lab import E4M3, E5M2, quantize, dequantize

torch.manual_seed(0)
M, K, N = 4096, 4096, 4096
# A gradient-like tensor: each row (token) has its own magnitude, spread
# log-uniformly over 6 orders of magnitude (1e-6 .. 1).
row_scale = 10 ** (-6 * torch.rand(M, 1))
g = torch.randn(M, K) * row_scale
w = torch.randn(N, K) * 0.02
dx_ref = g @ w                                   # dgrad: dX = dY W

recipes = {  # name: (format of g, block of g, power-of-two scales)
    "per-tensor E4M3": (E4M3, None, False),
    "per-tensor E5M2": (E5M2, None, False),
    "rowwise E4M3":    (E4M3, (1, K), False),
    "1x128 E4M3":      (E4M3, (1, 128), False),
    "MXFP8 1x32 E4M3": (E4M3, (1, 32), True),
}
print(f"{'recipe':16s} {'median row err':>15s} {'worst 10% rows':>15s} {'rows lost':>10s}")
wq = dequantize(*quantize(w))                    # weights: per-tensor E4M3
for name, (fmt, block, pow2) in recipes.items():
    dx = dequantize(*quantize(g, block, fmt=fmt, pow2=pow2)) @ wq
    row_err = (dx - dx_ref).norm(dim=1) / dx_ref.norm(dim=1)
    print(f"{name:16s} {row_err.median().item():15.2%}"
          f" {row_err.quantile(0.9).item():15.2%}"
          f" {(row_err > 0.5).float().mean().item():10.1%}")
