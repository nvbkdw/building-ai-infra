# lab9_smooth_swiglu.py
import torch
import torch.nn.functional as F

FMAX = torch.finfo(torch.float8_e4m3fn).max
torch.manual_seed(0)
M, d, ffn = 2048, 1024, 4096
w1 = torch.randn(ffn, d) * d**-0.5           # linear branch
w2 = torch.randn(ffn, d) * d**-0.5           # gate branch
w3 = torch.randn(d, ffn) * ffn**-0.5         # down projection
w1[0] = w2[0] = 3 * w1[0]                    # one channel where w1 = w2 (aligned)
u = w1[0] / w1[0].norm()


def swiglu(x):
    return (x @ w1.t()) * F.silu(x @ w2.t())  # the input of w3


def fp8(t, d):
    return (t / d).clamp(-FMAX, FMAX).to(torch.float8_e4m3fn).float() * d


# Delayed scaling: the scale for w3's input comes from earlier, normal batches.
d_hist = max(swiglu(torch.randn(M, d)).abs().max() for _ in range(16)) / FMAX

x = torch.randn(M, d)
x[:8] += 6 * u                               # 8 tokens that excite the aligned channel
h = swiglu(x)
y = h @ w3.t()
print(f"amax(h): history {d_hist * FMAX:.0f}, this batch {h.abs().max():.0f}")

y_delayed = fp8(h, d_hist) @ w3.t()                # w3 kept exact to isolate h
y_current = fp8(h, h.abs().max() / FMAX) @ w3.t()
# Smooth-SwiGLU: per-channel scale s from this batch, applied before the cast
# and folded back into w3. Every channel of h*s has max |.| = 1, so a scale
# that maps 1 -> 448 can never be stale.
s = 1 / h.abs().amax(dim=0).clamp(min=1e-6)
y_smooth = fp8(h * s, 1 / FMAX) @ (w3 / s).t()

for name, yq in (("SwiGLU, delayed scale", y_delayed),
                 ("SwiGLU, current scale", y_current), ("Smooth-SwiGLU", y_smooth)):
    err = (yq - y).norm(dim=1) / y.norm(dim=1)
    print(f"{name:22s} y err: outlier tokens {err[:8].mean():6.1%}, others {err[8:].mean():5.1%}")
