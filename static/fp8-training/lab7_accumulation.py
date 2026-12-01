# lab7_accumulation.py
import torch


def keep_bits(x, bits, rnd=torch.trunc):
    """Keep `bits` significand bits of x. rnd=torch.trunc rounds toward zero;
    rnd=torch.round rounds to nearest (ties to even)."""
    m, e = torch.frexp(x)                     # x = m * 2**e, 0.5 <= |m| < 1
    return torch.ldexp(rnd(m * 2**bits) / 2**bits, e)


def dot(a, b, acc_bits, rnd=torch.trunc, chunk=32, promote_every=None):
    """Batched dot products. Each `chunk` of products is summed exactly, then
    added to an accumulator that keeps only `acc_bits` significand bits.
    With promote_every=N, the partial sum is flushed into an FP32 accumulator
    every N elements (DeepSeek-V3's 'promotion to CUDA cores')."""
    acc = torch.zeros(a.shape[0], dtype=torch.float64)
    total = torch.zeros_like(acc)
    for k in range(0, a.shape[1], chunk):
        part = (a[:, k:k + chunk] * b[:, k:k + chunk]).sum(1)
        acc = keep_bits(acc + part, acc_bits, rnd)
        if promote_every and (k + chunk) % promote_every == 0:
            total, acc = (total + acc).float().double(), torch.zeros_like(acc)
    return total + acc


torch.manual_seed(0)
print("        max rel. error, 14-bit accumulator")
print("    K       truncate   round to nearest   truncate + promote every 128")
for K in (512, 4096, 16384):
    # FP8-valued inputs with a positive mean, as in a sum over many tokens
    a = (torch.rand(2048, K) + 0.1).to(torch.float8_e4m3fn).double()
    b = (torch.rand(2048, K) + 0.1).to(torch.float8_e4m3fn).double()
    exact = (a * b).sum(1)
    runs = [dot(a, b, 14), dot(a, b, 14, rnd=torch.round), dot(a, b, 14, promote_every=128)]
    errs = [((r - exact).abs() / exact).max().item() for r in runs]
    print(f"{K:5d} {errs[0]:14.3%} {errs[1]:18.3%} {errs[2]:30.3%}")
below = [(r < exact).double().mean().item() for r in runs[:2]]
print(f"Sums below the exact value at K={K}: {below[0]:.0%} truncated, {below[1]:.0%} rounded")
