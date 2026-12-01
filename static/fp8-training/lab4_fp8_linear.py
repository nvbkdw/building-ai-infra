# lab4_fp8_linear.py
import torch
from fp8lab import E4M3, E5M2, quantize, rel_err


def fp8_mm(a, b, fmt_a, fmt_b):
    """a @ b.T with both operands cast to FP8 (one current scale per tensor).
    torch._scaled_mm multiplies FP8 codes and applies the two scales to the
    higher-precision accumulator, as an FP8 tensor core does."""
    qa, da = quantize(a, fmt=fmt_a)
    qb, db = quantize(b, fmt=fmt_b)
    return torch._scaled_mm(qa, qb.t(), scale_a=da.reshape(()), scale_b=db.reshape(()),
                            out_dtype=torch.float32)


class FP8Linear(torch.autograd.Function):
    """y = x @ w.T as three FP8 GEMMs. E4M3 for activations and weights;
    gradients in GRAD_FMT (E5M2 is the classic 'HYBRID' recipe)."""
    GRAD_FMT = E5M2

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)  # a real kernel saves the FP8 copies instead
        return fp8_mm(x, w, E4M3, E4M3)                  # fprop: Y  = X W^T

    @staticmethod
    def backward(ctx, gy):
        x, w = ctx.saved_tensors
        gx = fp8_mm(gy, w.t(), FP8Linear.GRAD_FMT, E4M3)  # dgrad: dX = dY W
        gw = fp8_mm(gy.t(), x.t(), FP8Linear.GRAD_FMT, E4M3)  # wgrad: dW = dY^T X
        return gx, gw


torch.manual_seed(0)
M, K, N = 2048, 1024, 4096                  # tokens, in_features, out_features
x = torch.randn(M, K, requires_grad=True)
w = (torch.randn(N, K) * K**-0.5).requires_grad_()
gy = torch.randn(M, N) * 1e-3               # upstream gradient

def run(fn):
    x.grad = w.grad = None
    y = fn(x, w)
    y.backward(gy)
    return y.detach(), x.grad.clone(), w.grad.clone()

ref = run(lambda x, w: x @ w.t())                                     # FP32
bf16 = run(lambda x, w: (x.bfloat16() @ w.bfloat16().t()).float())
fp8_hybrid = run(FP8Linear.apply)
FP8Linear.GRAD_FMT = E4M3
fp8_e4m3 = run(FP8Linear.apply)
for name, got in (("BF16", bf16), ("FP8, E5M2 grads", fp8_hybrid),
                  ("FP8, E4M3 grads", fp8_e4m3)):
    print(f"{name:16s} rel.err  Y={rel_err(got[0], ref[0]):.2%}"
          f"  dX={rel_err(got[1], ref[1]):.2%}  dW={rel_err(got[2], ref[2]):.2%}")
