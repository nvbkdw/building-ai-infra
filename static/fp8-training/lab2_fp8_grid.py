# lab2_fp8_grid.py
import torch

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
for dt in (E4M3, E5M2):
    fi = torch.finfo(dt)
    print(f"{str(dt):22s} max={fi.max:<8g} smallest_normal={fi.smallest_normal:<11.3g} eps={fi.eps}")

# Round-trip a few values through E4M3 and look at the error.
x = torch.tensor([1.0, 1.06, 1.1, 3.3, 100.0, 0.01, 0.001, 0.0001])
x8 = x.to(E4M3).float()
for a, b in zip(x.tolist(), x8.tolist()):
    print(f"{a:>8g} -> {b:<12g} rel.err = {abs(a - b) / a:.1%}")
