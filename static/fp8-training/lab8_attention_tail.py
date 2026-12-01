# lab8_attention_tail.py
import torch

FP8 = torch.float8_e4m3fn


def to_fp8(p, amax):
    """Quantize p with a scale that maps `amax` to 448 (E4M3's max)."""
    d = amax / 448
    return (p / d).to(FP8).float() * d


torch.manual_seed(0)
print(f"{'keys':>7s} {'typical P':>10s}   lost mass / output err   lost mass / output err")
print(f"{'':>7s} {'':>10s}   {'(a) P~ = exp(s - rowmax)':>24s} {'(b) P, one tensor scale':>24s}")
for n in (4096, 32768, 131072):
    s = torch.randn(64, n) * 1.5          # 64 query rows of a fairly diffuse head
    v = torch.randn(n, 64)
    p_tilde = torch.exp(s - s.amax(1, keepdim=True))   # what FlashAttention-style kernels hold
    l = p_tilde.sum(1, keepdim=True)                   # row sum, kept in FP32
    p = p_tilde / l
    o = p @ v
    # (a) quantize the unnormalized tile, whose row max is exactly 1
    pa = to_fp8(p_tilde, 1.0) / l
    # (b) quantize normalized P with one scale; amax = 1 because some other
    #     (peaked) head in the same tensor puts all its mass on one key
    pb = to_fp8(p, 1.0)
    cells = []
    for pq in (pa, pb):
        lost = 1 - pq.sum(1).mean().item()
        err = ((pq @ v - o).norm() / o.norm()).item()
        cells.append(f"{lost:10.2%} / {err:6.1%}")
    print(f"{n:7d} {p.median().item():10.1e}   {cells[0]:>24s} {cells[1]:>24s}")
