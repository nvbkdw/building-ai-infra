# lab3_scaling.py
import torch
from fp8lab import quantize, dequantize


def int8_roundtrip(x):
    """Per-tensor symmetric INT8, for contrast: evenly spaced levels."""
    d = x.abs().max() / 127
    return torch.round(x / d).clamp(-127, 127) * d


def report(name, x, xh):
    """Mean per-element relative error, by magnitude band."""
    rel = (xh - x).abs() / x.abs()
    bands = [(0, 0.05), (0.05, 0.5), (0.5, 1e9)]
    cells = [f"{rel[(x.abs() >= lo) & (x.abs() < hi)].mean().item():7.1%}"
             for lo, hi in bands]
    print(f"{name:22s} |x|<0.05:{cells[0]}  0.05-0.5:{cells[1]}  >0.5:{cells[2]}")


torch.manual_seed(0)
x = torch.randn(1024, 4096) * 0.5          # typical activations
report("FP8, no outlier", x, dequantize(*quantize(x)))
report("INT8, no outlier", x, int8_roundtrip(x))

x[3, 7] = 2000.0                            # one "massive activation"
report("FP8, one outlier", x, dequantize(*quantize(x)))
report("INT8, one outlier", x, int8_roundtrip(x))
q, d = quantize(x)
print(f"FP8 scale d = {d.item():.3f}: |x| < {d.item() * 2**-6:.3f} is subnormal,"
      f" |x| < {d.item() * 2**-10:.4f} rounds to 0")
