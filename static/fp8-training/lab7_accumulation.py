# lab7_accumulation.py
import torch


def keep_bits(x, bits):
    """Truncate x to `bits` significand bits (round toward zero)."""
    m, e = torch.frexp(x)                     # x = m * 2**e, 0.5 <= |m| < 1
    return torch.ldexp(torch.trunc(m * 2**bits) / 2**bits, e)


def dot(a, b, acc_bits, chunk=32, promote_every=None):
    """Batched dot products. Each `chunk` of products is summed exactly, then
    added to an accumulator that keeps only `acc_bits` significand bits.
    With promote_every=N, the partial sum is flushed into an FP32 accumulator
    every N elements (DeepSeek-V3's 'promotion to CUDA cores')."""
    acc = torch.zeros(a.shape[0], dtype=torch.float64)
    total = torch.zeros_like(acc)
    for k in range(0, a.shape[1], chunk):
        part = (a[:, k:k + chunk] * b[:, k:k + chunk]).sum(1)
        acc = keep_bits(acc + part, acc_bits)
        if promote_every and (k + chunk) % promote_every == 0:
            total, acc = (total + acc).float().double(), torch.zeros_like(acc)
    return total + acc


torch.manual_seed(0)
print("    K   max rel. error: 14-bit accumulator   + promote every 128")
for K in (512, 4096, 16384):
    # FP8-valued inputs with a positive mean, as in a sum over many tokens
    a = (torch.rand(2048, K) + 0.1).to(torch.float8_e4m3fn).double()
    b = (torch.rand(2048, K) + 0.1).to(torch.float8_e4m3fn).double()
    exact = (a * b).sum(1)
    errs = [((dot(a, b, acc_bits=14, promote_every=p) - exact).abs() / exact).max().item()
            for p in (None, 128)]
    print(f"{K:5d} {errs[0]:37.3%} {errs[1]:22.3%}")
