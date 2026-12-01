# lab5_delayed_vs_current.py
import torch
from collections import deque

FMAX = torch.finfo(torch.float8_e4m3fn).max


def cast_stats(x, d):
    """Cast x with dequant scale d. Return (fraction clipped, relative error)."""
    y = (x / d).clamp(-FMAX, FMAX).to(torch.float8_e4m3fn).float() * d
    clipped = (x.abs() > FMAX * d).float().mean().item()
    return clipped, ((y - x).norm() / x.norm()).item()


torch.manual_seed(0)
history = deque(maxlen=16)              # TE's amax_history_len
print("step   amax   delayed: clipped rel.err   current: clipped rel.err")
for step in range(26):
    x = torch.randn(4096, 1024)
    if step == 8:
        x[:4] *= 8                      # 4 outlier tokens arrive in one batch
    amax = x.abs().max().item()
    d_delayed = (max(history) if history else amax) / FMAX  # from the past
    d_current = amax / FMAX                                  # from this tensor
    history.append(amax)
    if step in (7, 8, 9, 24, 25):
        dc, de = cast_stats(x, d_delayed)
        cc, ce = cast_stats(x, d_current)
        print(f"{step:4d} {amax:6.2f}   {dc:15.4%} {de:7.2%}   {cc:15.4%} {ce:7.2%}")
