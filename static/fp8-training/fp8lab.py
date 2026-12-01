# fp8lab.py: shared helpers for the labs
import torch

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


def quantize(x, block=None, fmt=E4M3, pow2=False):
    """Scale x onto the FP8 grid, one scale per block.

    block: (rows, cols) of each scaling group; None means one group for the
           whole tensor. (1, cols) is rowwise, (1, 128) is DeepSeek-V3's
           activation tile, (128, 128) its weight block, (1, 32) is MXFP8.
    pow2:  round each scale up to a power of two (MXFP8's E8M0 scales).
    Returns (q, d): FP8 codes and FP32 dequantization scales, x ~= q * d.
    """
    R, C = x.shape
    br, bc = block or (R, C)
    g = x.float().reshape(R // br, br, C // bc, bc)
    fmax = torch.finfo(fmt).max
    amax = g.abs().amax(dim=(1, 3), keepdim=True)
    d = (amax / fmax).clamp(min=1e-12)          # dequant scale per group
    if pow2:
        d = torch.exp2(torch.ceil(torch.log2(d)))  # round the scale UP: no overflow
    q = (g / d).clamp(-fmax, fmax).to(fmt)       # clamp: never rely on the cast to saturate
    return q.reshape(R, C), d


def dequantize(q, d):
    R, C = q.shape
    nr, _, nc, _ = d.shape
    g = q.float().reshape(nr, R // nr, nc, C // nc)
    return (g * d).reshape(R, C)


def rel_err(approx, ref):
    return ((approx - ref).norm() / ref.norm()).item()
