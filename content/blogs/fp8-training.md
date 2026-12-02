---
title: "FP8 Training for LLMs: A Step-by-Step Study Guide and Research Survey"
date: 2026-12-01
tags: ["fp8", "low-precision-training", "mixed-precision", "llm-training", "numerics", "transformer-engine"]
author: "Ryan H."
description: "How FP8 training works, one concept at a time: scaling, the three GEMMs of a linear layer, delayed versus current scaling, rowwise, blockwise and MXFP8 granularity, accumulation precision, which Transformer ops to quantize, long-run stability, memory and communication, and RL. Includes runnable PyTorch labs and a survey of FP8 training research from 2018 to 2026."
summary: "Learn FP8 training step by step with runnable CPU labs, then follow the research from per-tensor scaling to DeepSeek-V3's blockwise recipe, MXFP8 on Blackwell, FP8 attention, and FP8 reinforcement learning."
ShowToc: true
TocOpen: true
math: true
---

An H100 multiplies FP8 matrices at twice its BF16 rate, and a B200 roughly doubles both numbers again. DeepSeek-V3 used that rate to pretrain a 671B-parameter mixture-of-experts model on 14.8 trillion tokens with its linear layers in FP8. Llama 4, Nemotron-H, and Ling 2.0 report FP8 pretraining too, and in 2026 the A.X K2 and Motif 3 reports describe pretraining with MXFP8, its Blackwell successor. The format these runs depend on is tiny. E4M3, the main FP8 variant, has 3 mantissa bits, and its largest value is 448. Cast a BF16 activation straight into it and 1.06 becomes 1.0, 0.0001 becomes 0, and a single outlier token can push every small value in the tensor to zero. FP8 training is the set of techniques that makes such a coarse format accurate enough for the matrix multiplies of a trillion-token run.

FP8 training matters to anyone who trains or fine-tunes models on Hopper or Blackwell GPUs. On those GPUs it is the main way to get a further 1.1–1.5× of end-to-end throughput, and the recipes keep changing: from per-tensor delayed scaling in 2022, to 128-element blocks in DeepSeek-V3, to hardware-native MXFP8 in 2025. Its failures are mostly silent. The loss drifts after 200 billion tokens, or an RL run collapses because the sampler and the learner round differently. To use FP8 well, you need a mental model of where the rounding error enters and which design choice controls each source of error.

This guide builds that mental model. Each section starts with why the concept matters, explains it, and then gives a small PyTorch lab you can run on a laptop CPU, with the output it printed. Sections 2–8 cover the numerics of a single FP8 matrix multiply. Sections 9–13 widen the view to a whole Transformer, a long training run, a cluster, and reinforcement learning. Section 14 surveys the research from 2018 to 2026, organized by the problem each wave of work solved. Section 15 gives a reading plan, and Section 16 collects the rules from the whole guide with questions to check your understanding.

**Research snapshot: November 30, 2026.** "State of the art" below means the techniques and evidence public on that date. Speedups depend on the model, the shapes, the GPU, and the software version.

## 1. How to use this guide

**What you should already know.** You have trained with BF16 mixed precision: FP32 master weights, `torch.autocast`, and gradients computed by autograd. You know what a Transformer block contains. You do not need to know the FP8 bit layout. [Number Formats for Deep Learning](/blogs/numerics/) explains E4M3, E5M2, subnormals, and block-scaled formats such as MXFP8. Read its FP8 section first if those names are new.

**How to run the labs.** Every lab runs on a CPU with PyTorch alone (`pip install torch`). They use the `torch.float8_e4m3fn` and `torch.float8_e5m2` dtypes and `torch._scaled_mm`, which recent PyTorch versions also implement on the CPU. I ran them with Python 3.12 and PyTorch 2.15.0 on macOS. Each file is also published next to this post: [`fp8lab.py`](/fp8-training/fp8lab.py) holds the shared helpers from Section 4, and [`lab1_flop_share.py`](/fp8-training/lab1_flop_share.py) through [`lab9_smooth_swiglu.py`](/fp8-training/lab9_smooth_swiglu.py) are the labs, all under `/fp8-training/`. The labs simulate FP8 numerics: they reproduce the rounding, but not the speed. The GPU code in Section 12 needs an H100 or B200. It follows the Transformer Engine 2.21 and torchao 0.18 documentation, but I have not run it.

| Section | Concept | Lab | Afterward you can |
|---|---|---|---|
| 2 | What FP8 speeds up, and what it cannot | FLOP share by context length | Estimate the end-to-end speedup ceiling for your model |
| 3 | What E4M3 and E5M2 do to a number | Round-trip values through FP8 | Predict rounding error, underflow, and overflow |
| 4 | Scaling a tensor onto the FP8 grid | FP8 versus INT8 with an outlier | Explain why every FP8 tensor carries a scale |
| 5 | The three GEMMs of a linear layer | A working FP8 `autograd.Function` | Trace which operands are FP8 in forward, dgrad, and wgrad |
| 6 | Delayed versus current scaling | An activation spike | Choose when scales are computed |
| 7 | Scaling granularity: tensor, row, block, MXFP8 | Gradients spanning six decades | Explain why modern recipes use E4M3 everywhere |
| 8 | Accumulation precision | A narrow accumulator with and without promotion | Explain DeepSeek-V3's promotion to CUDA cores |
| 9 | Which Transformer ops run in FP8 | Attention probability tail | Write a precision policy for a model |
| 10 | Stability over long runs | Smooth-SwiGLU | Recognize late-appearing outliers |
| 11 | Memory and communication | — | Separate four independent FP8 interventions |
| 12 | Running it with TE and torchao | GPU snippets | Pick a recipe for your GPU and validate it |
| 13 | FP8 in reinforcement learning | — | Diagnose a trainer–sampler mismatch |
| 14 | Survey, 2018–2026 | — | Place a new paper in the field |

## 2. Know the budget: FP8 speeds up GEMMs and nothing else

Before touching any numerics, find out what FP8 can buy. FP8 makes tensor-core matrix multiplies (GEMMs) faster, and it shrinks the tensors that pass through them. Everything else in a training step runs at the same speed or gets slower, because the casts are extra work.

| GPU (dense peak, per GPU) | BF16 | FP8 | Ratio |
|---|---|---|---|
| NVIDIA H100 SXM | 989 TFLOPS | 1,979 TFLOPS | 2× |
| NVIDIA B200 (HGX) | 2.25 PFLOPS | 4.5 PFLOPS (FP8 and MXFP8) | 2× |
| AMD MI300X | 1,307 TFLOPS | 2,615 TFLOPS | 2× |
| AMD MI355X | 2.5 PFLOPS | 5.0 PFLOPS (FP8 and MXFP8) | 2× |

### 2.1 How much of a step is GEMM?

Lab 1 counts the FLOPs in one training step of a Llama-3-8B-shaped model at several context lengths. Training multiplies each forward FLOP by about 3, which does not change the shares.

```python
# lab1_flop_share.py: where do the FLOPs go? Llama-3-8B-like config.
L, d, n_heads, n_kv, hd, ffn, vocab = 32, 4096, 32, 8, 128, 14336, 128256

def flops_per_token(seq):
    qkv = 2 * d * (n_heads + 2 * n_kv) * hd       # Q, K, V projections
    out = 2 * n_heads * hd * d                     # attention output projection
    mlp = 2 * 3 * d * ffn                          # gate, up, down (SwiGLU)
    attn = 2 * 2 * (seq / 2) * n_heads * hd        # QK^T and PV, causal: seq/2 keys on average
    head = 2 * d * vocab                           # LM head (once, not per layer)
    return {"block linears": L * (qkv + out + mlp), "attention core": L * attn,
            "LM head": head}

print(f"{'seq len':>8s} {'block linears':>14s} {'attention core':>15s} {'LM head':>8s}")
for seq in (2048, 8192, 32768, 131072):
    f = flops_per_token(seq)
    total = sum(f.values())
    print(f"{seq:8d} " + " ".join(f"{v / total:>{w}.0%}" for v, w in zip(f.values(), (14, 15, 8))))
```

```text
 seq len  block linears  attention core  LM head
    2048            90%              3%       7%
    8192            81%             13%       6%
   32768            59%             36%       4%
  131072            28%             70%       2%
```

At 2K–8K tokens of context, the linear layers inside the blocks hold 80–90% of the FLOPs. That is why almost every FP8 recipe starts there, and why many stop there. At 128K tokens the attention core holds 70%, and FP8 linear layers alone can speed up at most the remaining 30%.

FLOPs are not time. Normalization, activation functions, and the FP8 casts themselves are memory-bound: they read and write whole tensors and do little math. A useful back-of-the-envelope estimate: if eligible GEMMs take 60% of a BF16 step and run 2× faster, and the new casts add 5% of the original step time, the new step takes $0.40 + 0.60/2 + 0.05 = 0.75$ of the original. That is 1.33× throughput, not 2×. Small GEMMs amortize the fixed cost of casting less well, so larger models gain more.

### 2.2 What measured end-to-end speedups look like

| Setup | Result | Source |
|---|---|---|
| Llama 3 8B, 8×H100, torchao | BF16 6,150 tok/s; rowwise FP8 6,768 (+10%); tensorwise FP8 with FP8 weight all-gather 7,689.5 (+25%) | [torchao docs](https://docs.pytorch.org/ao/0.18/workflows/training.html) (measured with torchao 0.10) |
| Llama 3 1.8B to 405B, H100 clusters, torchao tensorwise + FSDP2 FP8 all-gather | +18% (1.8B), +28% (8B), +50% (70B), +52% (405B) | [PyTorch blog, Nov 2024](https://pytorch.org/blog/training-using-float8-fsdp2/) |
| Llama 3 70B, 960–1,920 H200s, torchao rowwise | +34–43% | [PyTorch/Crusoe blog, 2025](https://pytorch.org/blog/accelerating-large-scale-training-and-convergence-with-pytorch-float8-rowwise-on-crusoe-2k-h200s/) |
| 1B–13B, 64×H100, µnit Scaling | +25–33% over BF16 | [Narayan et al., 2025](https://arxiv.org/abs/2502.05967) |
| Llama 3 8B, 8×B200, torchao | tensorwise +25.4%; MXFP8 +16–20%; rowwise +4.0% | [torchao docs](https://docs.pytorch.org/ao/main/workflows/training.html) |
| Llama 3 70B, 32–1,504 B200s, torchao MXFP8 | 1.285× at 32 GPUs, 1.22× at 1,504 | [PyTorch/Crusoe blog, Sep 2025](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/) |
| DeepSeek-V3 671B, 256×B200, MXFP8 routed-expert GEMMs | 651 → 859 tok/s from switching to DeepEP; 859 → 918 (+6.9%) from MXFP8 | [PyTorch/Nebius blog, May 2026](https://pytorch.org/blog/enabling-up-to-41-faster-pre-training-mxfp8-and-deepep-for-deepseek-v3-on-b200-with-torchtitan/) |
| Llama 3 8B, 8×MI300X, rowwise with BF16 weight gradient | +13.4% | [PyTorch/AMD blog, Sep 2026](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/) |
| DeepSeek-V3 671B, 8×MI325X | FP8 7,027 tok/s vs BF16 7,156: still slower | same AMD blog |

Two lessons come out of this table. First, expect 1.1–1.5× end to end, and expect it to grow with model size. Second, read the denominator. The "+41%" headline of the DeepSeek-V3 B200 post is mostly a communication change. MXFP8 itself contributed 6.9%. The +25% in the first row includes FP8 weight communication, not only FP8 compute.

**Memory savings are smaller than 2×.** The FP32 master weights and the optimizer states do not change. Frameworks also keep FP8 copies of the weights (often two, one per transpose, see Section 5) in addition to the high-precision weights. The savings come from activations saved for backward in FP8, from FP8 communication buffers, and from interventions beyond the GEMMs, covered in Section 11.

**Takeaway:** FP8 is a GEMM accelerator. Profile how much of your step is GEMM before you start, and measure the end-to-end gain, not the kernel gain.

## 3. See what FP8 does to a single number

Every later technique exists to control the errors this section shows. The two FP8 formats, as standardized by NVIDIA, Arm, and Intel in [2022](https://arxiv.org/abs/2209.05433) and adopted as the [OCP 8-bit floating-point spec](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1), are:

| | E4M3 | E5M2 | BF16, for comparison |
|---|---|---|---|
| PyTorch dtype | `torch.float8_e4m3fn` | `torch.float8_e5m2` | `torch.bfloat16` |
| Exponent / mantissa bits | 4 / 3 | 5 / 2 | 8 / 7 |
| Largest finite value | 448 | 57,344 | $\approx 3.4\times10^{38}$ |
| Smallest normal | $2^{-6}\approx 0.0156$ | $2^{-14}\approx 6.1\times10^{-5}$ | $2^{-126}$ |
| Smallest subnormal | $2^{-9}\approx 0.00195$ | $2^{-16}\approx 1.5\times10^{-5}$ | $2^{-133}$ |
| Gap just above 1.0 | 0.125 | 0.25 | 0.0078 |
| Worst-case rounding error (normals) | 6.25% | 12.5% | 0.39% |
| Normal range, in powers of 2 | ≈ 15 | ≈ 30 | ≈ 254 |
| Infinity | none (overflow saturates or becomes NaN) | yes | yes |

Lab 2 round-trips a few values through E4M3:

```python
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
```

```text
torch.float8_e4m3fn    max=448      smallest_normal=0.0156      eps=0.125
torch.float8_e5m2      max=57344    smallest_normal=6.1e-05     eps=0.25
       1 -> 1            rel.err = 0.0%
    1.06 -> 1            rel.err = 5.7%
     1.1 -> 1.125        rel.err = 2.3%
     3.3 -> 3.25         rel.err = 1.5%
     100 -> 96           rel.err = 4.0%
    0.01 -> 0.00976562   rel.err = 2.3%
   0.001 -> 0.00195312   rel.err = 95.3%
  0.0001 -> 0            rel.err = 100.0%
```

The output shows three different kinds of error:

1. **Rounding.** Between 1 and 2, E4M3 has only 8 values, 0.125 apart. So 1.06 rounds to 1.0, a 5.7% error. The relative error stays below 6.25% for any value in the normal range, whether it is 0.01 or 100. This is the "floating" in floating point: error is relative, not absolute.
2. **Underflow.** Below the smallest normal ($2^{-6}$), values become subnormals with fewer significant bits, so 0.001 becomes 0.00195. Below half the smallest subnormal ($2^{-10}$), values become exactly 0.
3. **Overflow.** Values above 448 have no representation. PyTorch 2.13 and later saturate E4M3 casts to ±448, while versions up to 2.11 produced NaN, and E5M2 casts still overflow to infinity. *Every production kernel clamps explicitly before casting*, and the labs below do the same.

**Rounding error is unbiased**: across many values it is as likely to push up as down, so it averages out over the thousands of products in a dot product and the thousands of steps in a run. **Underflow and clipping are biased**: they always shrink magnitudes. Much of FP8 training is about keeping the error in the first category, and try to avoid underflow or overflow.

## 4. Put each tensor on the grid with a scale

E4M3's normal values span about 15 powers of 2, from 0.0156 to 448. Real tensors rarely sit inside that window: weights are often around 0.02, and gradients can be $10^{-6}$ or smaller. A **scale** moves the tensor onto the grid. For a group of values $x_i$ that share one scale,

$$
a = \max_i \lvert x_i\rvert,\qquad d = \frac{a}{448},\qquad q_i = \mathrm{round}_{\text{E4M3}}\!\left(\frac{x_i}{d}\right),\qquad \hat x_i = d\,q_i .
$$

The largest value lands at 448, the top of the grid, and $d$ is stored next to the FP8 codes in FP32 (or, in some formats, as a power of two). Libraries disagree about what to call the "scale". Transformer Engine stores $1/d$ as `scale` and $d$ as `scale_inv`, while `torch._scaled_mm` and DeepGEMM take $d$, the dequantization factor. Check which convention a kernel expects before you pass it a tensor.

Save the helper below as `fp8lab.py`. The later labs import it. Its `block` argument decides which values share one scale; Section 7 uses it for rowwise, block, and MXFP8 scaling.

```python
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
```

Lab 3 scales a tensor of typical activations onto the grid, then adds one large outlier, the kind [Sun et al.](https://arxiv.org/abs/2402.17762) call a *massive activation*. It compares FP8 against INT8, whose 255 levels are evenly spaced.

```python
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
```

```text
FP8, no outlier        |x|<0.05:   2.3%  0.05-0.5:   2.3%  >0.5:   2.2%
INT8, no outlier       |x|<0.05:  36.7%  0.05-0.5:   2.8%  >0.5:   0.7%
FP8, one outlier       |x|<0.05:  19.8%  0.05-0.5:   2.3%  >0.5:   2.3%
INT8, one outlier      |x|<0.05: 100.0%  0.05-0.5: 100.0%  >0.5: 100.0%
FP8 scale d = 4.464: |x| < 0.070 is subnormal, |x| < 0.0044 rounds to 0
```

Read the four rows in order:

- **Without an outlier,** FP8's error is about 2.3% at every magnitude. INT8's error depends on the magnitude: 0.7% for large values but 36.7% for small ones, because its levels are evenly spaced.
- **With one outlier of 2000,** the INT8 step becomes $2000/127 \approx 15.7$, and every other value in the tensor rounds to zero.
- **FP8 with the outlier** still represents almost everything at full precision. Only values below 0.07 drop into subnormals, and only values below 0.0044 vanish. The exponent bits give FP8 about 15 powers of 2, a ratio of roughly 28,000, between the largest value and the first subnormal.

This is the reason FP8, and not INT8, became the training format: an outlier costs FP8 precision only on values more than about four orders of magnitude below it. Outliers that are that large do exist. Massive activations in LLaMA2-70B exceed 15,000 and are about $10^4$ times the median activation ([Sun et al.](https://arxiv.org/abs/2402.17762)). Gradients span even wider ranges (Section 7).

**Why not one loss scale, as in FP16 training?** FP16 [mixed precision](https://arxiv.org/abs/1710.03740) multiplies the loss by one constant so that small gradients avoid underflow. That works because FP16 has 30 powers of 2 of range, and one shift fits every tensor. E4M3 has 15, and the forward tensors (weights and activations) are not affected by loss scaling at all. The [Transformer Engine FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) calls a single global scale infeasible for this reason: each FP8 tensor needs its own.

## 5. Build an FP8 linear layer from three GEMMs

An "FP8 linear layer" is three GEMMs with different operands, and every recipe decision is a decision about these three. Flatten batch and sequence into $M$ tokens, and let a linear layer map $K$ input features to $N$ outputs with weight $W \in \mathbb{R}^{N\times K}$.

| GEMM | Computes | FP8 operands | Contracted dimension |
|---|---|---|---|
| Forward (fprop) | $Y = XW^\top$ | activations $X$, weights $W$ | $K$, input features |
| Input gradient (dgrad) | $dX = dY\,W$ | output gradient $dY$, weights $W$ | $N$, output features |
| Weight gradient (wgrad) | $dW = dY^\top X$ | output gradient $dY$, activations $X$ | $M$, tokens |

All three GEMMs run the same pipeline. Both operands are stored in BF16 or FP32, and each is cast to FP8 with its own scale. The GEMM kernel then works in two steps. The tensor core multiplies the FP8 codes and sums the products in FP32, and the kernel's epilogue multiplies each sum by both scales and writes the result in BF16 or FP32:

```mermaid
flowchart TB
  subgraph HP["Stored in high precision"]
    direction LR
    A["A · M×K<br/>BF16 or FP32"]
    B["B · N×K<br/>BF16 or FP32"]
  end
  QA["Quantize A<br/>d<sub>A</sub> = max |A| / 448<br/>q<sub>A</sub> = round<sub>E4M3</sub>(A / d<sub>A</sub>)"]
  QB["Quantize B<br/>d<sub>B</sub> = max |B| / 448<br/>q<sub>B</sub> = round<sub>E4M3</sub>(B / d<sub>B</sub>)"]
  MMA["FP8 GEMM: tensor core<br/>q<sub>A</sub> q<sub>B</sub><sup>T</sup>, summed over K"]
  EP["FP8 GEMM: epilogue<br/>multiply by d<sub>A</sub> d<sub>B</sub>, cast"]
  C["C = A B<sup>T</sup> · M×N<br/>BF16 or FP32"]
  A --> QA
  B --> QB
  %% Edge order sets the layout: the scale edges come first and last so they route outside the tensor core.
  QA -.->|"d<sub>A</sub> · FP32 scalar"| EP
  QA -->|"q<sub>A</sub> · FP8"| MMA
  QB -->|"q<sub>B</sub> · FP8"| MMA
  QB -.->|"d<sub>B</sub> · FP32 scalar"| EP
  MMA -->|"FP32 sums"| EP
  EP --> C
```

The scales can wait until after the sum because each one is constant over its whole tensor: $C = (d_A q_A)(d_B q_B)^\top = d_A d_B\,(q_A q_B^\top)$. Section 7.1 shows which finer-grained scales still factor out this way, and Section 8 shows that Hopper's tensor cores keep fewer bits than FP32 while they sum. Lab 4 builds this as a PyTorch `autograd.Function` with real FP8 operands and `torch._scaled_mm`, the same op that torchao's FP8 training calls on GPUs. It uses one current scale per tensor, as the original Hopper recipe does, and compares the three outputs against FP32:

```python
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
```

```text
BF16             rel.err  Y=0.29%  dX=0.29%  dW=0.29%
FP8, E5M2 grads  rel.err  Y=3.74%  dX=5.90%  dW=5.89%
FP8, E4M3 grads  rel.err  Y=3.74%  dX=3.75%  dW=3.74%
```

Three observations:

- **Each FP8 GEMM is about 13× noisier than a BF16 GEMM** (3.7% versus 0.29%). Training tolerates this because the error is unbiased rounding noise. It is smaller than the noise that minibatch sampling already adds to the gradient. The rest of this guide is about the cases where FP8 error stops being unbiased.
- **E5M2 gradients cost precision.** With E5M2, both backward GEMMs are 5.9% off instead of 3.7%. The classic `HYBRID` recipe pays this cost because one scale per tensor needs E5M2's 30 powers of 2 of range to cover a gradient tensor. Section 7 shows that finer-grained scales remove the need for it.
- **The accumulation and output are not FP8.** `_scaled_mm` returns FP32 here. In real training, the GEMM output is usually BF16, and gradients are accumulated across micro-batches in FP32.

**Why the master weights stay in FP32.** Near 1.0, neighboring E4M3 values are 0.125 apart. An update of 0.001 written directly into an E4M3 weight rounds back to the old value, every step. [Micikevicius et al.](https://arxiv.org/abs/1710.03740) found the same problem one level up: in FP16, an update vanishes whenever the weight is more than 2,048 times larger than it. So the optimizer updates an FP32 (or carefully scaled FP16) master copy, and the FP8 weight is re-cast from it every step. Wang et al. ([2018](https://arxiv.org/abs/1812.08011)) used stochastic rounding for the same reason: it preserves small updates in expectation, at the cost of extra variance.

**Transposes cost an extra cast.** Look at the contracted dimension column. The forward GEMM contracts $X$ over $K$, but the weight-gradient GEMM contracts $X$ over $M$, the tokens. With one scale per tensor this does not matter, and transposing the FP8 bytes keeps the scale valid. When the scales vary along one axis (Section 7), the transposed operand needs scales along the other axis, so libraries quantize the high-precision tensor a second time instead of re-rounding the FP8 copy. Hopper's FP8 tensor cores also accept only one operand layout (in cuBLAS terms, "TN": both operands contiguous along the contracted dimension), so transposed copies have to be materialized in memory. Blackwell supports every layout. This is one reason FP8's memory savings fall short of 2×.

**Takeaway:** an FP8 linear layer quantizes the inputs of three GEMMs, keeps the accumulation, output, master weights, and gradient accumulation in higher precision, and needs a second quantized copy for each transposed use.

## 6. Decide when the scale is computed: delayed versus current scaling

Computing a scale requires reading the whole tensor to find its maximum before you can cast it. That extra pass over memory is the cost that the first FP8 recipe tried to avoid.

- **Delayed scaling** (Transformer Engine's original `DelayedScaling`) keeps a history of each tensor's recent `amax` values. The cast for this step uses a scale computed from the history, and records this step's `amax` for future steps. The tensor is read only once. Its parameters are `amax_history_len` (default 1024), `amax_compute_algo` (`"max"` or `"most_recent"`), and `margin`, which reserves headroom: $\text{scale} = (\text{FP8\_MAX}/\text{amax}) / 2^{\text{margin}}$.
- **Current scaling** (also called dynamic or just-in-time scaling) computes the scale from the tensor being cast. TE added it as `Float8CurrentScaling`; torchao's float8 training uses it by default. It costs an extra read unless a fused kernel computes the `amax` while producing the tensor.

Lab 5 feeds 26 batches of activations through both schemes. At step 8, four tokens arrive with 8× larger values:

```python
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
```

```text
step   amax   delayed: clipped rel.err   current: clipped rel.err
   7   5.57           0.0000%   2.65%           0.0000%   2.65%
   8  31.64           0.0462%  12.82%           0.0000%   2.65%
   9   5.13           0.0000%   2.65%           0.0000%   2.64%
  24   5.01           0.0000%   2.65%           0.0000%   2.65%
  25   5.03           0.0000%   2.65%           0.0000%   2.65%
```

On the spike step, delayed scaling clips only 0.05% of the values, but they are the largest ones, and the tensor's error jumps from 2.65% to 12.8%. Current scaling does not notice the spike. After the spike, the history keeps the delayed scale 6× coarser for 16 steps. In this lab that costs nothing visible, because E4M3 has headroom to spare. With a larger spike, the coarse scale would push small values into subnormals for the whole window.

Delayed scaling also adds state: the `amax` histories must be saved in checkpoints and reduced across data-parallel ranks (TE's `reduce_amax`), or a resumed run follows a different trajectory. [Fishman et al.](https://arxiv.org/abs/2409.12517) point out that delayed scaling "assumes consistent statistical properties across iterations, making it vulnerable to outliers". Their trillion-token failure in Section 10 is a delayed-scaling failure.

**Takeaway:** delayed scaling saves a memory pass and pays for it with clipping on spikes. The field has moved to current scaling. Every fine-grained recipe in the next section computes its scales in the same kernel that casts the tensor.

## 7. Shrink the scaling group: rowwise, 128-element blocks, and MXFP8

One scale has to cover every value in its group. Values differ by orders of magnitude across tokens (rows) and sometimes across channels. Gradients differ the most: padding tokens, masked tokens, and confidently predicted tokens all produce tiny gradients next to large ones.

### 7.1 Which scales can a GEMM absorb?

A tensor core multiplies FP8 codes and sums the products. A scale can be applied to the output cheaply only if it is constant along the summed dimension. For $Y = XW^\top$ with a scale per row of $X$ ($d^X_i$) and per row of $W$ ($d^W_j$),

$$
Y_{ij} = \sum_k (d^X_i q^X_{ik})(d^W_j q^W_{jk}) = d^X_i\, d^W_j \sum_k q^X_{ik} q^W_{jk},
$$

so one multiply per output element finishes the job. A scale that changes along $K$ cannot be factored out. The kernel must split $K$ into blocks $b$, multiply each block's partial sum by its own pair of scales, and add the results:

$$
Y_{ij} = \sum_b d^X_{ib}\, d^W_{jb} \sum_{k \in b} q^X_{ik} q^W_{jk}.
$$

That second form is what DeepSeek-V3's kernels do in software on Hopper, and what Blackwell's tensor cores do in hardware for MXFP8.

| Recipe | Scale group | Scale format | Overhead | Where it runs |
|---|---|---|---|---|
| Per-tensor | whole tensor | FP32 | ≈ 0 | TE `DelayedScaling`, `Float8CurrentScaling`; torchao `tensorwise` |
| Rowwise | one row (token) of $X$, one row (output channel) of $W$ | FP32 (torchao rounds to powers of 2) | 32 bits per row | torchao `rowwise` |
| Blockwise | $1\times128$ activation tiles, $128\times128$ weight blocks | FP32 | 0.25 bits per activation element | DeepSeek-V3; DeepGEMM; TE `Float8BlockScaling` (Hopper) |
| MXFP8 | $1\times32$ blocks | E8M0 (power of 2) | 0.25 bits per element | OCP MX spec; native on Blackwell; TE `MXFP8BlockScaling` |

Lab 6 builds a gradient-like tensor whose rows have magnitudes spread evenly over six orders of magnitude, $10^{-6}$ to 1. It multiplies the tensor by a weight, as the `dgrad` GEMM does, and compares five recipes per row:

```python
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
```

```text
recipe            median row err  worst 10% rows  rows lost
per-tensor E4M3            3.82%          96.53%      16.6%
per-tensor E5M2            5.90%           6.05%       0.0%
rowwise E4M3               3.74%           3.83%       0.0%
1x128 E4M3                 3.69%           3.78%       0.0%
MXFP8 1x32 E4M3            3.74%           3.83%       0.0%
```

This one table explains how FP8 recipes evolved:

- **Per-tensor E4M3 loses 16.6% of the tokens.** Their gradient rows underflow to zero, so those tokens stop contributing to learning. The median row looks fine, which is why this kind of failure hides in aggregate metrics.
- **Per-tensor E5M2 keeps every token** but is 5.9% off everywhere. That trade is why the 2022 recipes (TE's `HYBRID` format, and the [IBM](https://papers.nips.cc/paper/2019/hash/65fc9fb4897a89789352e211ca2d398f-Abstract.html) and [Graphcore](https://arxiv.org/abs/2206.02915) studies before it) used E5M2 for gradients.
- **Fine-grained E4M3 gets both.** Once each row or block has its own scale, the range problem disappears, and the more precise format wins. DeepSeek-V3 and NVIDIA's MXFP8 recipe use E4M3 for every tensor, gradients included. As TE's documentation puts it, a single scale per tensor is what "requires using the less precise E5M2 format".

Rowwise, $1\times128$, and $1\times32$ tie here because each row of this synthetic tensor has a single magnitude. Smaller blocks pay off when ranges vary *within* a row, as they do for activations with outlier channels: [Dettmers et al.](https://arxiv.org/abs/2208.07339) found such channels, up to 20× larger than the rest, in every layer of models above about 6.7B parameters.

### 7.2 Power-of-two scales and their rounding

MXFP8 stores each block's scale as **E8M0**: an 8-bit exponent with no mantissa, so every scale is a power of 2. Applying it is an exponent addition, which is cheap enough to do inside a tensor core. The cost is headroom. Rounding $d$ to a power of 2 can leave the block's largest value anywhere between 224 and 448, so up to one power of 2 of the grid goes unused.

The rounding direction matters. The OCP MX v1.0 conversion effectively rounds the scale *down*, so a block's largest value can land above 448 and get clamped. NVIDIA's [MXFP8 pretraining recipe](https://arxiv.org/abs/2506.08027) rounds the scale *up* instead, and its authors suspect the clamping caused the training problems they saw with the OCP rule. OCP MX v1.1 (October 2026) added an optional exponent adjustment for the same reason. The `pow2=True` path in `fp8lab.py` rounds up, torchao calls this mode `RCEIL`, and DeepSeek's UE8M0 kernels round up too. DeepSeek-V3.1 states it was "trained using the UE8M0 FP8 scale data format on both model weights and activations to ensure compatibility with microscaling data formats" ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)).

### 7.3 Transposes again

A $128\times128$ weight block covers the same values whether you read $W$ or $W^\top$, so one quantized copy serves both forward and dgrad. A $1\times128$ activation tile does not: wgrad contracts over tokens, so it needs $128\times1$ tiles. DeepSeek-V3 re-tiles some cached activations from $1\times128$ to $128\times1$ in the backward pass and restricts their scales to powers of 2 so that the conversion adds no rounding error. Why not use $128\times128$ blocks for gradients too, and skip the problem? DeepSeek tried: quantizing the dgrad-related tensors in $128\times128$ blocks made a 16B model diverge after about 300 billion tokens, which the report attributes to token-correlated outliers in activation gradients. MXFP8's $1\times32$ blocks have the same problem in both operands, so TE keeps a rowwise and a columnwise MXFP8 copy, each quantized from the BF16 source.

**Takeaway:** use the smallest scale group your kernels support. With fine-grained scales, use E4M3 everywhere. Watch the rows-lost column, not the median.

## 8. Keep the reductions wide: accumulation precision

FP8 inputs are only half of a GEMM. The products are summed over $K$, which is 4,096–16,384 in a forward GEMM and the number of tokens in a wgrad GEMM. If the accumulator keeps too few bits, small addends are lost against a large running sum. This is called *swamping*.

**How an addend gets swamped.** A floating-point accumulator holds the running sum $S$ as $p$ significant bits times one exponent, and that exponent is set by the current size of $S$. The last kept bit, one *unit in the last place* (ULP), is worth $2^{e-p+1}$ when $2^e \le \lvert S\rvert < 2^{e+1}$, so the spacing between representable sums grows as the sum grows. To add a smaller number $x$, the hardware shifts the significand of $x$ right until the two exponents match. Every bit that moves past the accumulator's last kept bit is dropped. Take $p = 14$, the width DeepSeek measured on Hopper (below). A running sum of 1024 then has an ULP of $2^{10-13} = 0.125$, and adding 0.1 changes nothing:

```text
S               = 1024 = 1.0000000000000             × 2^10   last kept bit: 2^-3 = 0.125
x               = 0.1  = 1.1001100110011…            × 2^-4
x, aligned to S        = 0.0000000000000|1100110011… × 2^10   shifted right 10 − (−4) = 14 places
S + x, 14 bits         = 1.0000000000000             × 2^10   = 1024: all of x fell past the |
```

Adding 0.2 instead gives 1024.125, so 0.075 of it is lost. An FP32 accumulator ($p = 24$) has an ULP of $2^{-13} \approx 0.00012$ at the same sum, and returns 1024.09998.

**Why it gets worse with $K$.** The addends of a GEMM are products, or the small groups of products that a tensor core sums at once, and they have similar sizes. When they also share a sign, as in Lab 7 below, the running sum after $n$ additions is about $n$ times larger than each new addend. The alignment shift is then about $\log_2 n$ places, and each addend keeps only about $p - \log_2 n$ of its significant bits. Lab 7's 16,384-element dot product is added in $n = 512$ chunks of 32. By the end, a 14-bit accumulator keeps about 5 bits of each addend, while FP32 would keep 15. Once $n$ approaches $2^p$, whole addends fall past the last kept bit, and the sum stops growing: a 14-bit accumulator that keeps adding 0.75 stalls at 8,192 after about 13,700 additions.

**Why the error is biased.** DeepSeek reports that Hopper's tensor core *truncates* the bits that shift out, and truncation always rounds toward zero. Every addition that drops bits makes the sum smaller, so the losses add up instead of cancelling, and the relative error grows in proportion to $n$. Round-to-nearest rounds up about as often as down when the dropped bits are effectively random. Its errors partly cancel and grow only like $\sqrt{n}$. It does not prevent swamping, though: an addend smaller than half an ULP is dropped every time, and the same 0.75-per-step sum stalls at 16,384. The real fix is to stop the running sum from growing large relative to its addends.

[DeepSeek-V3](https://arxiv.org/abs/2412.19437) measured exactly this on H800 GPUs. The FP8 tensor core aligns 32 products and keeps only "the highest 14 bits of each mantissa product", so accumulation is "limited to retaining around 14 bits". With $K = 4096$, the maximum relative error was "nearly 2%". Their fix is **promotion to CUDA cores**: every $N_C = 128$ elements (4 WGMMA instructions), the kernel copies the tensor core's partial sums into FP32 registers, multiplies them by that block's scales, and adds them to an FP32 accumulator. Two warpgroups take turns, so one does the promotion while the other keeps the tensor core busy. The promotion is also where the per-block scales of Section 7 get applied, so it costs almost nothing extra.

Lab 7 models this with an accumulator that keeps 14 significant bits and rounds after every chunk of 32 products, roughly one tensor-core instruction's worth. It compares truncation with round-to-nearest, and both against flushing the truncated partial sum into an FP32 accumulator every 128 elements:

```python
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
```

```text
        max rel. error, 14-bit accumulator
    K       truncate   round to nearest   truncate + promote every 128
  512         0.057%             0.027%                         0.015%
 4096         0.345%             0.055%                         0.012%
16384         1.272%             0.120%                         0.011%
Sums below the exact value at K=16384: 100% truncated, 49% rounded
```

This is a model, not Hopper's real datapath, and its absolute numbers are smaller than DeepSeek's hardware measurement. The trends are the lesson:

- **Truncation is biased.** Its error grows roughly linearly with $K$, and every one of the 2,048 sums comes out low.
- **Round-to-nearest is unbiased but still swamps.** It cuts the error by about 10× at $K = 16{,}384$ and splits the sums evenly around the exact value. Its error still grows with $K$, roughly like $\sqrt{K}$.
- **Promotion fixes it, even with truncation.** The error stays flat at any $K$, because no partial sum ever grows large enough to swamp its addends.

The same idea appears in Wang et al.'s 2018 [chunk-based accumulation](https://arxiv.org/abs/1812.08011), which cut the error bound from $O(N)$ to $O(N/CL + CL)$ with chunks of $CL = 64$.

In the libraries, `torch._scaled_mm(..., use_fast_accum=True)` selects Hopper's faster, lower-precision accumulation. torchao uses it only for the forward GEMM and keeps the two backward GEMMs on the precise path. [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), DeepSeek's open-source library, implements the promotion scheme on Hopper. On Blackwell, the block-scaled `tcgen05.mma` instructions compute $D = C + (A\cdot SF_A)(B\cdot SF_B)$ with the MX scales applied inside the tensor core, which removes the software scaling loop. The DeepSeek-V3 report also asked hardware vendors for wider FP8 accumulation, so check what your kernel's accumulation path is rather than assuming it.

**Takeaway:** an FP8 GEMM is only as accurate as its accumulator. On Hopper, use kernels that promote partial sums (DeepGEMM, TE's blockwise kernels) or avoid fast accumulation for long reductions.

## 9. Choose which ops run in FP8: a Transformer precision map

The FP8 decision is made per operation, not per model. The table is a starting policy for a decoder-only, pre-norm Transformer, distilled from DeepSeek-V3, the [Megatron-Core MoE report](https://arxiv.org/abs/2603.07685), torchao's defaults, and the papers in Section 14. Change one row at a time, and measure each change against a BF16 control.

| Operation | Starting precision | Why |
|---|---|---|
| MLP gate, up, and down projections | FP8, all three GEMMs | The largest share of FLOPs (Lab 1). Watch the down projection's input; Section 10 explains why. |
| Q, K, V, and output projections | FP8 | Large GEMMs with learned weights. With GQA, the K and V projections are small and gain less. |
| Attention core ($QK^\top$, softmax, $PV$) | BF16 to start, FP8 as a separate experiment | See Section 9.1. |
| LayerNorm / RMSNorm, residual adds | BF16, with FP32 statistics | Memory-bound, so FP8 saves nothing. Fused kernels can emit the next GEMM's FP8 input directly. |
| SwiGLU / GELU elementwise math | BF16 | Memory-bound. Its output is the input that grows outliers. |
| Token embedding | BF16 or FP32 | A lookup, not a GEMM. |
| LM head and loss | BF16, loss in FP32 | Small FLOP share and directly sets token probabilities. [Lee et al.](https://arxiv.org/abs/2405.18710) found that an FP8 LM head made training much worse, and an MXFP8 LM head produced NaN logits in an [RL study](https://arxiv.org/abs/2610.34915). |
| MoE router | FP32 | Tiny, but a small logit error changes which expert a token goes to. Megatron exposes `--moe-router-dtype fp32`. |
| MoE expert GEMMs | FP8 grouped GEMMs | Most of the FLOPs in an MoE model. A few tokens per expert means small, inefficient GEMMs. |
| Master weights, gradient accumulation | FP32 | Section 5. |
| Optimizer states, communication | Unchanged at first | Section 11: separate experiments. |

### 9.1 Why the attention core is the hard case

The attention core is also made of GEMMs: $S = QK^\top$ and $O = PV$. FP8 kernels for it exist, and every one of them keeps the softmax (the row maximum, the exponentials, and the row sum) in FP32. Most training recipes still keep the attention core in BF16, for five reasons:

1. **Both operands are activations.** A linear layer multiplies an activation by a slowly changing weight. Attention multiplies $Q$ by $K$, and $P$ by $V$, and all four change every step. $K$ and $V$ often carry the massive-activation channels and "attention sink" tokens that one shared scale handles badly.
2. **The softmax exponentiates errors.** An absolute error $\delta$ in a logit multiplies that key's weight by $e^\delta$. With E4M3's 3–6% relative error on $q$ and $k$, a logit of 10 can move by 0.3, which changes its attention weight by about 35%. Linear-layer outputs never pass through an exponential.
3. **Quantizing $P$ can flush the tail of the distribution.** $P$ lies in $[0, 1]$. If 1 maps to 448, any probability below about $2\times10^{-6}$ rounds to zero. Flushing to zero always removes probability mass and never adds it, so the error is biased and does not average out. Lab 8 measures it.
4. **The backward pass cancels.** The softmax gradient is $dS_{ij} = P_{ij}(dP_{ij} - D_i)$ with $D_i = \sum_j P_{ij}\,dP_{ij}$, a difference of nearly equal quantities. When forward and backward round differently, the $D_i$ computed from the forward pass no longer matches the backward probabilities. [Delta-Matching](https://arxiv.org/abs/2609.37852) traced FP8 attention's training gap to this "stale delta": the gap was modest at 569M parameters but large at 1.67B and 5.29B.
5. **Shared scales can leak the future.** If a scale block spans several sequence positions, a future token can change how an earlier token is rounded, even with a correct causal mask. [Patel et al.](https://arxiv.org/abs/2611.36044) found this in the V scales of TE's MXFP8 attention: on Qwen3-4B-Base at 32K context, top-1 prediction disagreement was 0.416%, against 0.015% in BF16, and their fix brought it to 0.021%. [FLAMIA](https://arxiv.org/abs/2611.03344) builds document-local scales into packed-sequence attention for the same reason.

Lab 8 checks reason 3. It builds a fairly diffuse attention row over $n$ keys and quantizes the probabilities two ways: (a) as FlashAttention-style kernels hold them, unnormalized $\tilde P = e^{s - \max s}$, whose row maximum is exactly 1, and (b) normalized $P$ with one scale for the whole tensor, set by some other, peaked head whose maximum probability is 1.

```python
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
```

```text
   keys  typical P   lost mass / output err   lost mass / output err
                     (a) P~ = exp(s - rowmax)  (b) P, one tensor scale
   4096    7.9e-05             0.04% /   2.2%           0.06% /   2.7%
  32768    9.9e-06             0.07% /   2.5%           0.28% /   2.9%
 131072    2.5e-06             0.07% /   2.5%           3.32% /   5.4%
```

When each row is scaled relative to its own maximum (a), the error stays at the ordinary FP8 level at every context length. With one scale for normalized probabilities (b), the typical probability falls toward the bottom of E4M3's range as context grows: at 131K keys, 3.3% of the probability mass disappears, and the output error doubles. Short-context benchmarks, where most FP8 papers train, do not show this. Whether your kernel resembles (a) or (b) is an implementation detail that you have to check. [cuDNN's MXFP8 attention](https://nvidia.github.io/cudnn-frontend/mxfp8-attention-scaling/), for example, uses a fixed scale of 256 for $P$.

**Where FP8 attention stands in late 2026:**

- [FlashAttention-3](https://arxiv.org/abs/2407.08608) runs the forward pass in FP8 on Hopper, using per-tile scales and a random Hadamard rotation of $Q$ and $K$ ("incoherent processing") that cut the error 2.6× in its outlier test. Its README still lists FP8 for the forward pass only.
- Transformer Engine runs FP8 attention through cuDNN with `fp8_dpa=True` (Beta) under `DelayedScaling` on Hopper and Blackwell, and under `Float8CurrentScaling` and `MXFP8BlockScaling` on Blackwell only. `Float8BlockScaling` does not support it.
- [Low-Precision FlashAttention-4](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) (Meta, September 2026) runs MXFP8 forward and backward on GB300 and is used to train Meta's GEM ads model, with neutral quality.
- [FLAMIA](https://arxiv.org/abs/2611.03344) (November 2026) speeds up the full forward-plus-backward attention call, quantization included, by 1.10–1.40× on B200.
- [SageAttention3](https://arxiv.org/abs/2505.11594)'s trainable variant, SageBwd, uses INT8, not FP8. It fine-tunes without loss, but in pretraining it converges more slowly.
- [FOG](https://arxiv.org/abs/2505.20524) runs FP8 dot-product attention throughout training, after changing the architecture to bound activations (Section 10).

**Recommendation:** start with BF16 attention. Try FP8 attention as its own experiment once long context makes attention a large share of step time (Lab 1). Then check the long-context validation loss and a causal-prefix test, not only the average training loss.

### 9.2 Mixture-of-experts layers

MoE models add three FP8 decisions. **Experts** run as grouped GEMMs, and FP8 helps only when each expert receives enough tokens to make its GEMM large: Megatron pads each expert's tokens to a multiple of 128 for FP8. The **router** stays in FP32. **Communication** can be split by direction: DeepSeek-V3 dispatches activations to experts in FP8 and combines their outputs in BF16, and [DeepEP](https://github.com/deepseek-ai/DeepEP) supports exactly that: FP8 dispatch, with combine inputs required to be BF16. [FP8-Flow-MoE](https://arxiv.org/abs/2511.02302) removes most of the casts between those steps by transposing FP8 tensors with their scales, without dequantizing, and reports up to 21% higher throughput on a 671B model.

**Takeaway:** start with FP8 projections and BF16 for everything else. Each additional op you move to FP8 is a separate experiment with its own failure mode.

## 10. Keep long runs stable: outliers that appear late

A 10-billion-token comparison against BF16 can pass, and the trillion-token run can still diverge. [Fishman et al.](https://arxiv.org/abs/2409.12517) (ICLR 2025) trained Llama2-7B with the standard recipe of the time (E4M3 forward, E5M2 backward, delayed scaling). It matched BF16 until about 200 billion tokens and then diverged. Earlier FP8 studies had stopped at 100 billion tokens or fewer.

**The mechanism.** A SwiGLU unit computes $(x^\top w_1)\cdot\mathrm{Swish}(x^\top w_2)$, which is quadratic in $x$ whenever $w_1$ and $w_2$ point the same way. The authors prove that weight decay drives $w_1 \to \pm w_2$ for channels whose gate saturates, and saturation requires $\lVert w_2\rVert$ to grow, which takes a long time. In their run, the correlation between $w_1$ and $w_2$ in the outlier channels rose sharply between 125 and 210 billion tokens. The resulting outliers land in one tensor, the input of the down projection $w_3$, and keeping only that tensor in BF16 is enough to converge.

**Smooth-SwiGLU.** The fix scales each channel $i$ of the down projection's input by $s_i$ before quantizing it, and multiplies $s_i^{-1}$ back in through $w_3$, so the function is unchanged:

$$
y = w_3\,\mathrm{diag}(s)^{-1}\, Q\!\left(\mathrm{diag}(s)\, h\right),\qquad h = (x^\top w_1)\odot \mathrm{Swish}(x^\top w_2).
$$

The scales come from per-channel maxima. At inference time they fold into $w_1$ and $w_3$, so they cost nothing. Lab 9 builds a SwiGLU layer with one aligned channel and a batch where 8 tokens excite it, and compares a delayed per-tensor scale, a current per-tensor scale, and Smooth-SwiGLU on the down projection's input:

```python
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
```

```text
amax(h): history 166, this batch 544
SwiGLU, delayed scale  y err: outlier tokens  52.9%, others  2.6%
SwiGLU, current scale  y err: outlier tokens   1.9%, others  2.6%
Smooth-SwiGLU          y err: outlier tokens   1.9%, others  2.6%
```

The outlier tokens are the ones that break. With a delayed scale, their down-projection output is 53% wrong, while every other token looks normal, so an average error metric would barely move. In this small lab, a current per-tensor scale fixes the problem as well as Smooth-SwiGLU does. Smooth-SwiGLU's advantage is that it holds regardless of the scaling scheme and of how large the outlier grows: after smoothing, every channel's maximum is exactly 1, so even a delayed scale can never be stale, and an outlier channel cannot push the other channels toward underflow. On 8 Gaudi2 accelerators, the authors measured +33.5% throughput over BF16 with Smooth-SwiGLU, against +27% when the $w_3$ input stays in BF16 and +37% for plain FP8, which diverges. They trained a 7B model on 2 trillion tokens with it and matched BF16 quality.

**Other ways to keep ranges bounded:**

| Approach | Idea | Evidence |
|---|---|---|
| [FOG](https://arxiv.org/abs/2505.20524) (2025) | Architecture: post-normalization, QK RMSNorm with a frozen gain, no pre-norm | FP8 for all GEMMs including attention; up to ~43% over BF16 at 8B; kurtosis of activations as an early warning. Token budgets are short (about 450B tokens at 1.5B, 20B at 8B). |
| [Unit Scaling](https://arxiv.org/abs/2303.11257), [u-µP](https://arxiv.org/abs/2407.17465) (Graphcore) | Parameterize the model so every tensor has unit variance; no dynamic scales at all | 7B on 300B tokens matched BF16, but the inputs of the attention output projection and the FFN down projection grew and stayed in BF16. |
| [µnit Scaling](https://arxiv.org/abs/2502.05967) (Databricks, ICML 2025) | Static $1/\sqrt{\text{fan-in}}$ scales, post-LayerNorm on residual branches, FP8 for every hidden linear layer | 1B–13B matched BF16 at about 20 tokens per parameter; 25–33% faster than BF16 on 64 H100s. |
| [TWEO](https://arxiv.org/abs/2511.23225) (2025) | A training loss that penalizes extreme outliers, which it attributes to collinear weights | Outliers drop from over 10,000 to under 20, enabling full FP8 pretraining. |
| [MOSS](https://arxiv.org/abs/2511.05811) (2025) | Two-level scales: a high-precision global scale plus power-of-two local scales; automatic weight scaling | Up to 34% higher throughput on a 7B model. |
| QK-norm | Normalize queries and keys before the dot product | Bounds attention logits; used by FOG and many recent architectures. |

**What to monitor.** [Lee et al.](https://arxiv.org/abs/2405.18710) found that removing mantissa bits narrows the range of stable learning rates, so an FP8 run can be closer to the edge than its BF16 twin even when the loss curves overlap. They propose a loss-landscape sharpness metric that rises before divergence. Cheaper signals: per-layer `amax` and kurtosis of the down projection's input and of the attention output projection's input (the tensors u-µP found growing), the fraction of values clipped or flushed per cast, and regular checkpoints so that you can replay the steps before a spike.

**Takeaway:** FP8 failures can take hundreds of billions of tokens to appear, and they concentrate in a few tensors and a few tokens. Bound those tensors by design (Smooth-SwiGLU, normalization, or fine-grained current scales), and monitor them directly.

## 11. Save memory and bandwidth beyond the GEMMs

FP8 compute alone saves little memory. TE's documentation is blunt: "Contrary to intuition, FP8 training does not always reduce memory compared to BF16/FP16," because of the extra FP8 weight copies. The memory and bandwidth savings come from four further interventions. Each one is independent of FP8 compute and of the others, and each has its own failure mode, so enable and measure them one at a time.

| Intervention | What changes | Evidence | What can go wrong |
|---|---|---|---|
| **FP8 weight all-gather** | FSDP or ZeRO gathers weights already cast to FP8, halving the bytes | torchao: about +5% on top of FP8 compute; requires tensorwise scaling. Megatron: `--fp8-param-gather`. | All ranks must agree on the scale (torchao computes all scales in one all-reduce after the optimizer step) |
| **FP8 activations saved for backward** | Save the FP8 copy of each linear layer's input instead of BF16 | DeepSeek-V3 caches activations in FP8, uses a custom E5M6 format for the inputs of the linear layer after attention, and recomputes SwiGLU outputs. [COAT](https://arxiv.org/abs/2410.19313) stores non-linear layers' activations in FP8 with $1\times16$ groups. The Megatron MoE report saves about 16 GB per GPU on DeepSeek-V3. | The saved copy must use the scale layout the backward GEMM needs (Section 5) |
| **Low-precision optimizer states** | Store Adam moments in BF16 or FP8 | DeepSeek-V3: BF16 moments. [FP8-LM](https://arxiv.org/abs/2310.18313): FP8 first moment, FP16 second moment. Fishman et al.: E4M3 first moment, E5M2 second moment, which was the only combination that converged on their 100M model. COAT: expand the dynamic range with $\mathrm{sign}(x)\lvert x\rvert^k$ before quantizing. | The second moment enters through $1/\sqrt{v}$, so its smallest values matter most and need range |
| **FP8 gradient communication** | Reduce gradients in FP8 | FP8-LM: an automatic scale $\mu$ that halves when more than 0.001% of values saturate, and one shared scale (the global minimum) so all ranks sum compatible codes. Weight-related communication dropped 63–65%. | You cannot add FP8 codes that use different scales, so a naive reduce-scatter is wrong |

FP8-LM combined all four, plus FP16 master weights with per-tensor scaling, and cut memory per parameter from 16 bytes to 6. On GPT-175B it used 39% less memory than BF16. At the same batch size it was 21% faster, and with the larger batch its memory savings allowed, 75% faster. The [MS-AMP](https://github.com/Azure/MS-AMP) library that implemented it is archived, and Hugging Face Accelerate removed its MS-AMP backend in version 1.16. Most of its ideas live on in DeepSeek-V3, COAT, and Megatron.

**Takeaway:** FP8 compute, FP8 weights in transit, FP8 saved activations, and low-precision optimizer states are four separate decisions. A paper's memory number usually reflects all of them.

## 12. Run it: Transformer Engine, torchao, and a recipe for your GPU

This section moves from simulation to the libraries that run FP8 on real hardware. I checked the code below against the libraries' documentation and source at the versions named, but I have not run it on a GPU.

### 12.1 Pick a recipe for your hardware

| GPU | First recipe to try | Library options | Notes |
|---|---|---|---|
| H100 / H200 (Hopper, SM90) | Per-tensor current scaling, or rowwise | TE `Float8CurrentScaling` or `DelayedScaling`; torchao `tensorwise` / `rowwise` | Native FP8 GEMMs, but no hardware block scaling. For DeepSeek-style blocks, use TE `Float8BlockScaling` or DeepGEMM. |
| B200 / B300 / GB200 / GB300 (SM100/103) | MXFP8 | TE `MXFP8BlockScaling` (TE's default when supported); torchao `MXFP8TrainingOpConfig`; TorchTitan 0.4 | Block scales applied in hardware; E4M3 for all tensors. |
| RTX 50xx / RTX PRO (SM120) | Per-tensor current scaling | TE `Float8CurrentScaling` (TE's default there) | TE 2.21 does not support MXFP8 on compute capability 12.x. |
| L40S, RTX 40xx (Ada, SM89) | Per-tensor | TE `DelayedScaling` / `Float8CurrentScaling`; torchao | FP8 tensor cores; [LLMQ](https://arxiv.org/abs/2512.15306) trains a 7B model on one 16 GB consumer GPU. |
| A100 (Ampere) | None | — | No FP8 tensor cores. Use the CPU labs to study numerics. |
| AMD MI300X / MI325X | Rowwise, BF16 weight gradient | torchao `rowwise_with_gw_hp` | FNUZ FP8 variants on MI300; +13.4% on Llama 3 8B, but the 671B MoE was still slower than BF16 ([AMD blog](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/)). |

### 12.2 Transformer Engine

[Transformer Engine](https://github.com/NVIDIA/TransformerEngine) (TE) 2.21 provides drop-in modules (`te.Linear`, `te.LayerNormLinear`, `te.LayerNormMLP`, `te.TransformerLayer`) and an `autocast` context that selects a recipe. TE 2.9 renamed `te.fp8_autocast(fp8_recipe=...)` to `te.autocast(recipe=...)` and `te.fp8_model_init` to `te.quantized_model_init`. The old names still work but warn. The context should wrap only the forward pass, and backward runs after it exits.

```python
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import (
    DelayedScaling, Float8CurrentScaling, Float8BlockScaling, MXFP8BlockScaling, Format)

ok, reason = te.is_fp8_available(return_reason=True)
assert ok, reason

# Hopper: per-tensor scaling, E4M3 forward and E5M2 backward ("HYBRID").
recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
# recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16, amax_compute_algo="max")
# recipe = Float8BlockScaling()   # Hopper, DeepSeek-style 1x128 / 128x128 blocks, E4M3
# recipe = MXFP8BlockScaling()    # Blackwell, 1x32 blocks with E8M0 scales, E4M3

layer = te.TransformerLayer(
    hidden_size=4096, ffn_hidden_size=16384, num_attention_heads=32,
    self_attn_mask_type="causal", hidden_dropout=0.0, attention_dropout=0.0,
).to(dtype=torch.bfloat16).cuda()
x = torch.randn(2048, 8, 4096, device="cuda", dtype=torch.bfloat16)  # [seq, batch, hidden]

with te.autocast(enabled=True, recipe=recipe):
    y = layer(x)
    loss = y.float().pow(2).mean()
loss.backward()           # outside the autocast context
```

Megatron-Core exposes the same recipes as flags: `--fp8-format hybrid` (or `e4m3`), `--fp8-recipe delayed|tensorwise|blockwise|mxfp8`, `--fp8-param-gather` for FP8 weight all-gather, and `--first-last-layers-bf16` to keep the first and last blocks in BF16. Two defaults differ between the libraries. TE's `DelayedScaling` uses `amax_history_len=1024` and `"max"`, while Megatron uses a history of 1 and `"most_recent"`.

### 12.3 torchao and TorchTitan

[torchao](https://github.com/pytorch/ao) 0.18 converts ordinary `nn.Linear` modules. Its three float8 recipes are `tensorwise` (fastest; E4M3 inputs, E5M2 gradients), `rowwise` (all E4M3 with power-of-two row scales), and `rowwise_with_gw_hp` (rowwise, with the weight-gradient GEMM kept in high precision, the most accurate):

```python
import torch
import torch.nn as nn
from torchao.float8 import Float8LinearConfig, convert_to_float8_training

model = nn.Sequential(nn.Linear(8192, 4096, bias=False),
                      nn.Linear(4096, 128, bias=False)).bfloat16().cuda()

def module_filter_fn(mod: nn.Module, fqn: str) -> bool:
    if fqn == "1":                       # keep the last (head-like) layer in BF16
        return False
    if isinstance(mod, nn.Linear):       # FP8 GEMMs need dimensions divisible by 16
        return mod.in_features % 16 == 0 and mod.out_features % 16 == 0
    return True

config = Float8LinearConfig.from_recipe_name("rowwise")
convert_to_float8_training(model, config=config, module_filter_fn=module_filter_fn)
model = torch.compile(model)             # fuses amax + cast kernels; needed for speed
```

For FSDP2 with FP8 weight all-gather, use `Float8LinearConfig(enable_fsdp_float8_all_gather=True)` (tensorwise only) and call `torchao.float8.precompute_float8_dynamic_scale_for_fsdp(model)` after each `optimizer.step()`. On Blackwell, the MXFP8 path is a prototype that recommends nightly builds:

```python
from torchao.quantization import quantize_
from torchao.prototype.moe_training.config import MXFP8TrainingOpConfig, MXFP8TrainingRecipe

config = MXFP8TrainingOpConfig.from_recipe(MXFP8TrainingRecipe.MXFP8_RCEIL)
quantize_(model, config)                 # RCEIL: power-of-two scales rounded up
model = torch.compile(model, fullgraph=True)
```

TorchTitan, PyTorch's reference pretraining stack, changes its FP8 interface often. Version 0.4.0 removed the H100 float8 path and kept only MXFP8 and NVFP4 for Blackwell. Version 0.3.0 is the last release with float8 for H100 (`Float8LinearConverter.Config(recipe_name="rowwise")`), and 0.2.2 the last with the TOML/CLI flags (`--model.converters="quantize.linear.float8" --quantize.linear.float8.recipe_name rowwise`). Pin the version, and read its `float8.md` or `mxfp8/README.md`.

### 12.4 Practical pitfalls

- **Shapes.** FP8 GEMMs need dimensions divisible by 16. TE expects you to pad, typically the sequence length, and torchao's example filters out layers that do not fit. MXFP8 also needs the contracted dimension to be at least 32. MoE stacks pad each expert's tokens to a multiple of 128.
- **Small GEMMs get slower.** torchao's roofline estimates 0.80× for an (M, K, N) = (1024, 2048, 1024) GEMM and 1.39× for (4096, 8192, 16384). An [RL study on B200](https://arxiv.org/abs/2610.34915) measured a fixed overhead of 51.5 ms per micro-batch against 11.36 µs saved per token, so FP8 broke even only above about 4,500 tokens per micro-batch.
- **Compile and fuse.** Unfused amax and cast kernels can erase the GEMM gain. Use `torch.compile` with torchao, and TE's fused `LayerNormLinear` / `LayerNormMLP` modules.
- **Weight caching with gradient accumulation.** The FP8 weight can be cast once per optimizer step and reused across micro-batches (TE's `is_first_microbatch` argument). A stale cached weight after an optimizer step is a silent bug.
- **Checkpoint the scaling state.** Delayed scaling's `amax` histories are training state. Save and restore them with the model, or the resumed run differs.
- **Keep the head and first layer in BF16** until everything else works. All three libraries make this the default or an easy flag.

### 12.5 Validate against BF16 and diagnose divergence

Treat every FP8 change as an A/B test against BF16 with the same data order, seed, and hyperparameters. Before running long, measure BF16's own run-to-run variation (two seeds) so that you know what difference counts as real. Then:

1. **Compare one batch at fixed weights.** Run the same batch through both and compare layer outputs and gradients (the relative-error metric from the labs). This catches wiring bugs in minutes.
2. **Train both for your target token budget, or as far as you can afford**, and branch from a late checkpoint too. Late checkpoints contain outliers that early ones do not (Section 10).
3. **Accept the change only if both hold:** the quality difference is within BF16's own variation, and the end-to-end throughput or memory gain is real at your production shapes.

| Symptom | Log next to the BF16 run | Experiment that separates the causes |
|---|---|---|
| Sudden NaN, Inf, or loss spike | Pre-cast `amax`, the chosen scale, clipped fraction per layer and operand | Replay the batch with current scaling; then with the suspect GEMM in BF16 |
| Slow drift with finite values | Flushed fraction, per-channel maxima at the down projection's input, gradient cosine similarity per layer | Move only the suspect tensor to a finer granularity, or its wgrad to BF16 |
| Long-context quality drops first | Attention entropy per head, logit maxima, validation loss by sequence length | Move only the attention core back to BF16 |
| MoE instability | Tokens per expert, routing overlap at fixed weights, load imbalance | Router and combine in FP32; hold communication fixed |
| Slower than BF16 | Profiler: amax, casts, transposes, padding, launch gaps | Sweep tokens per micro-batch; compare with equal compile settings |
| Resume changes the trajectory | Scaling state, RNG, data cursor | Compare an uninterrupted run with a save-and-resume run on the same batches |

## 13. FP8 in reinforcement learning: match the sampler and the learner

Online RL for LLMs (PPO, GRPO, DAPO) adds a failure mode that supervised training does not have. A **rollout engine** (vLLM or SGLang) samples responses, and a **learner** (Megatron, FSDP) recomputes their log-probabilities and updates the weights. The policy gradient weights each token by the ratio $\pi_\text{learner}(a\mid s)/\pi_\text{sampler}(a\mid s)$. Even in BF16, the two engines compute slightly different probabilities for the same token with the same weights, because their kernels and batching differ. [Yao et al.](https://fengyao.notion.site/off-policy-rl) showed that this mismatch makes "on-policy" RL silently off-policy, and introduced truncated importance sampling (TIS), which caps the ratio, as a correction. [Qi et al.](https://arxiv.org/abs/2510.26788) traced much of the BF16 mismatch to BF16's coarse rounding and removed it by switching to FP16.

FP8 rollout makes generation about 1.1–1.4× faster ([verl](https://verl.readthedocs.io/en/latest/low_precision/fp8.html): 12–18% on dense Qwen3-8B, over 35% on Qwen3-30B-A3B; [FP8-RL](https://arxiv.org/abs/2601.18150): up to 44%). It also enlarges the mismatch. The research since late 2025 converges on one rule: **put the learner and the sampler on the same FP8 grid**, or correct for the difference.

| Work | What it showed |
|---|---|
| [LMSYS "Unified FP8"](https://lmsys.org/blog/2025-11-25-fp8-rl/) (Nov 2025) | BF16 training with FP8 rollout raises the first-step KL between learner and sampler, and the mismatch grows with MoE size (Qwen3 30B to 235B). FP8 for both ("FP8-TI": per-token activation and gradient scales, per-block weight scales, FP32 scales) lowers the log-prob gap and the TIS clip fraction. Most of the error comes from quantize/dequantize, about two orders of magnitude above the FP8 GEMM error. No end-to-end speedups reported. |
| [Jet-RL](https://arxiv.org/abs/2601.14243) (Jan 2026) | Makes the rollout graph a subgraph of the training forward graph, with identical precision and scale layout on every edge (128×128 weights, 1×128 activations and gradients). BF16-train/FP8-rollout diverged on Qwen2.5-7B at 8K rollout length; Jet-RL did not, with a 1.16× end-to-end speedup on H100 for 8B at 8K. |
| [FP8-RL](https://arxiv.org/abs/2601.18150) (Jan 2026) and [NVIDIA NeMo RL](https://developer.nvidia.com/blog/run-high-throughput-reinforcement-learning-training-with-end-to-end-fp8-precision/) (Apr 2026) | Blockwise FP8 rollout plus an FP8 KV cache whose scales are recalibrated every step, with TIS/MIS correction. End-to-end FP8 on Llama 3.1 8B: validation accuracy 0.613 versus 0.616 for BF16 (generation-only FP8: 0.586), with over 15% more throughput. The two share an author, so count them as one line of evidence. |
| [Chen et al.](https://arxiv.org/abs/2609.22870) (Sep 2026, UW–Madison and ByteDance Seed) | Even with FP8 on both sides and TIS, entropy surges mid-training: FP8 noise distorts the ratio and pushes negative-advantage tokens outside the clip range, so bad outputs stop being penalized. Calibrated Clipping sets the clip bounds so clipped fractions match a BF16 shadow pass: Qwen3-8B-Base GRPO went from 54.1 (vanilla blockwise FP8) to 58.6, against 57.6 for BF16. |
| [Zhang](https://arxiv.org/abs/2610.34915) (Oct 2026), MXFP8 end to end on B200 | A matched MXFP8 sampler lowered train–rollout KL by 16% compared with a BF16 sampler. The MoE step got 10.7% faster, but a dense, short-sequence workload got 5.1% slower: below about 4,500 tokens per micro-batch, FP8's fixed overhead outweighs its savings. Seven correctness conditions for weight sync, most of whose failures were silent. Single seed, at most 60 steps. |

**A replay test to run before any FP8 RL experiment.** Freeze the weights. Sample a batch with the rollout engine and record each token's log-probability $\ell_\text{s}$. Recompute it in the learner as $\ell_\text{l}$. Report quantiles of $\lvert\ell_\text{l}-\ell_\text{s}\rvert$ and of the ratio $e^{\ell_\text{l}-\ell_\text{s}}$ for BF16/BF16, BF16/FP8, and FP8/FP8. Repeat after every weight sync, and confirm that the sampler actually loaded the newly quantized weights. During training, track the clip fraction separately for positive- and negative-advantage tokens, along with entropy and response length.

**Takeaway:** in RL, the absolute FP8 error matters less than the *difference* between the learner's and the sampler's errors. Match the grids, correct with importance sampling, and watch negative-advantage clipping.

## 14. Survey: how FP8 training research evolved, 2018–2026

The research falls into waves, and each wave solved the problem the previous one exposed. The tables cover work with a training result, a numerical mechanism, or an implementation that others build on. Inference-only quantization is left out. For integer and custom formats, see the broader survey by [Hao et al.](https://arxiv.org/abs/2505.01043). "Boundary" says what the evidence does and does not establish, because FP8 results are easy to over-read: a kernel speedup is not a training speedup, and a 100-billion-token loss curve does not show that a trillion-token run will be stable.

### 14.1 Before LLMs: hybrid formats and loss scaling (2017–2022)

| Work | Contribution | Boundary |
|---|---|---|
| [Micikevicius et al. 2017](https://arxiv.org/abs/1710.03740), Mixed Precision Training | FP32 master weights plus loss scaling made FP16 training work. | The template every FP8 recipe extends. |
| [Wang et al. 2018](https://arxiv.org/abs/1812.08011) (IBM) | All GEMMs in FP8 (1-5-2) with FP16 accumulation, chunk-based accumulation ($CL = 64$), and stochastic rounding in the weight update. ResNet-50 top-1 error 27.86% → 28.28%. | CNNs, emulated arithmetic. The accumulation idea returns in DeepSeek-V3. |
| [Mellempudi et al. 2019](https://arxiv.org/abs/1905.12334) (Intel) | E5M2 everywhere with FP32 accumulation; "enhanced" loss-scaling schedules and stochastic rounding. | CNNs, GNMT, Transformer; no per-tensor scales yet. |
| [Sun et al. 2019](https://papers.nips.cc/paper/2019/hash/65fc9fb4897a89789352e211ca2d398f-Abstract.html), HFP8 (IBM) | The hybrid idea: 1-4-3 forward for precision, 1-5-2 backward for range. Transformer-base BLEU 27.50 → 27.27. | Kept the last layer in FP16. |
| [Noune et al. 2022](https://arxiv.org/abs/2206.02915) (Graphcore) | A sweep of formats and exponent biases: 1.4.3 for activations and weights, 1.5.2 for gradients; 1.4.3 gradients diverged on a Transformer. | Small models; motivated non-IEEE encodings. |
| [Micikevicius et al. 2022](https://arxiv.org/abs/2209.05433), FP8 Formats for Deep Learning | Standardized E4M3 (no infinity, max 448) and E5M2, with a per-tensor scale. GPT models from 126M to 175B matched BF16 perplexity within about 0.04. | Simulated FP8, only GEMM inputs quantized; the 175B result is at 75% of training. |
| [Dettmers et al. 2022](https://arxiv.org/abs/2208.07339), LLM.int8() | Outlier features up to 20× larger appear in all layers above about 6.7B parameters. | An inference paper, but it defined the outlier problem every training recipe since has had to handle. |

### 14.2 Per-tensor scaling at LLM scale (2022–2024)

| Work | Contribution | Boundary |
|---|---|---|
| Transformer Engine, delayed scaling (2022–) | Per-tensor scales from an `amax` history, E4M3/E5M2 `HYBRID`, fused into Hopper kernels. See the [FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html). | Vulnerable to spikes (Section 6); later superseded by current scaling. |
| [Perez et al. 2023](https://arxiv.org/abs/2309.17224) (Graphcore) | Per-tensor just-in-time power-of-two scaling for LLM fine-tuning from 111M to 70B. | Fine-tuning on GLUE, not pretraining. |
| [FP8-LM 2023](https://arxiv.org/abs/2310.18313) (Microsoft) | Extended FP8 to gradients, all-reduce, optimizer states, and FSDP/ZeRO (MS-AMP levels O1–O3). GPT-175B: 39% less memory, 21% faster at equal batch size. | The headline +75% uses the larger batch its memory savings allow; 175B was trained on only 40B tokens. |
| [Unit Scaling 2023](https://arxiv.org/abs/2303.11257), [u-µP 2024](https://arxiv.org/abs/2407.17465), [Scalify 2024](https://arxiv.org/abs/2407.17353) (Graphcore) | Make tensors unit-scaled by construction, so FP8 needs no dynamic scales. | u-µP kept the tensors that grew (attention output and FFN down-projection inputs) in BF16. |
| [PyTorch float8 + FSDP2, 2024](https://pytorch.org/blog/training-using-float8-fsdp2/) | torchao tensorwise FP8 with FP8 weight all-gather: +18% to +52% from 1.8B to 405B; a 3B model on 1T tokens scored 0.59 versus 0.60 for BF16. | Attention stayed in BF16. |

### 14.3 Making long runs stable (2024–2026)

| Work | Contribution | Boundary |
|---|---|---|
| [Lee et al. 2024](https://arxiv.org/abs/2405.18710), To FP8 and Back Again | Fewer mantissa bits shrink the stable learning-rate range; MS-AMP O1 did not close its gap on OpenWebText; a sharpness metric that rises before divergence. | Uses simulated bit-clipping for the sweeps. |
| [Fishman et al. 2024](https://arxiv.org/abs/2409.12517) (ICLR 2025) | SwiGLU weight alignment creates outliers after about 200B tokens; Smooth-SwiGLU; FP8 Adam moments (E4M3 first, E5M2 second). 7B on 2T tokens matched BF16. | Gaudi2, delayed scaling; the mechanism is specific to SwiGLU with weight decay. |
| [COAT 2024](https://arxiv.org/abs/2410.19313) (ICLR 2025) | FP8 optimizer states with dynamic range expansion, and FP8 activations with mixed granularity: 1.54× less memory, 1.43× faster than BF16. | Memory gains come from storage policy, not GEMM compute. |
| [Kumar et al. 2024](https://arxiv.org/abs/2411.04330), Scaling Laws for Precision | Loss models that include training precision, fit on 465 runs. | Validated up to 1.7B parameters and 26B tokens. |
| [µnit Scaling 2025](https://arxiv.org/abs/2502.05967) (ICML 2025) | Static scales and post-LayerNorm put every hidden linear layer in FP8, 1B–13B, +25–33% over BF16. | About 20 tokens per parameter. |
| [FOG 2025](https://arxiv.org/abs/2505.20524) | Architecture changes (post-norm, frozen-gain QK-norm) allow FP8 for all block GEMMs including attention; Llama-style models with FP8 attention diverged within 16B tokens, FOG did not. | Short token budgets at 8B. |
| [TWEO 2025](https://arxiv.org/abs/2511.23225), [MOSS 2025](https://arxiv.org/abs/2511.05811) | A loss term against extreme outliers; two-level scaling with automatic weight scales. | Single-group results; read each for its baseline. |
| [Mixed Precision Scaling Laws 2026](https://arxiv.org/abs/2610.17637) | Separate forward and backward precision in the scaling law; optimal precision increases with compute. | Fit on smaller-scale runs. |

### 14.4 Fine-grained and block-scaled FP8 (2023–2026)

| Work | Contribution | Boundary |
|---|---|---|
| [Rouhani et al. 2023](https://arxiv.org/abs/2310.10537), Microscaling formats; [OCP MX spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Defined MXFP8/MXFP6/MXFP4: 32-element blocks with E8M0 scales. | Its training results are for MXFP6 and MXFP4 at up to 1.5B; MXFP8 appears only in inference experiments. |
| [DeepSeek-V3 2024](https://arxiv.org/abs/2412.19437) | $1\times128$ activation and $128\times128$ weight scales, E4M3 for all tensors, promotion to FP32 every 128 elements, FP8 activation caching and MoE dispatch. Under 0.25% relative loss error versus BF16. | The loss comparison used 16B and 230B models on about 1T tokens; the 671B run shows feasibility, not a controlled comparison. |
| [DeepGEMM 2025](https://github.com/deepseek-ai/DeepGEMM) | Open-source fine-grained FP8 GEMMs for Hopper (FP32 scales) and Blackwell (UE8M0 scales), including MoE grouped GEMMs. | A kernel library. |
| [Mishra et al. 2025](https://arxiv.org/abs/2506.08027) (NVIDIA), MXFP8 recipe | E4M3 for all tensors and round-up scale rounding; an 8B model on 15T tokens within 0.5% of BF16 validation perplexity. | MXFP8 was emulated on 3,072 Hopper GPUs, so it shows numerics, not Blackwell speed. |
| [torchao rowwise on 2K H200s, 2025](https://pytorch.org/blog/accelerating-large-scale-training-and-convergence-with-pytorch-float8-rowwise-on-crusoe-2k-h200s/); [MXFP8 on B200s, 2025](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/) | Rowwise FP8: 34–43% faster than BF16 at 960–1,920 GPUs. MXFP8 on Llama 3 70B: 1.22× at 1,504 GPUs to 1.285× at 32. | Thousands of iterations, not full pretraining runs. |
| [FP8-Flow-MoE 2025](https://arxiv.org/abs/2511.02302) (MLSys 2026), [Megatron-Core MoE 2026](https://arxiv.org/abs/2603.07685), [MoR 2025](https://arxiv.org/abs/2512.22804) | Cast-free FP8 dataflow for MoE (12 casts down to 2); production FP8 MoE recipes (10–25% end to end, router in FP32); per-tensor runtime choice between FP8 and BF16. | Systems papers; quality evidence is shorter than the runs they enable. |
| [LLMQ 2025](https://arxiv.org/abs/2512.15306), [AMD/PyTorch 2026](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/), [PyTorch/Nebius 2026](https://pytorch.org/blog/enabling-up-to-41-faster-pre-training-mxfp8-and-deepep-for-deepseek-v3-on-b200-with-torchtitan/) | FP8 on consumer GPUs with offloading; FP8 on MI300X/MI325X; MXFP8 MoE on 256 B200s. | Read the denominators (Section 2). |
| InfiR2 ([arXiv 2509.22536](https://arxiv.org/abs/2509.22536)) | A hybrid-granularity FP8 recipe for continual pretraining and SFT of reasoning models, with an FP32-versus-UE8M0 scale comparison. | The arXiv record carries an author withdrawal notice citing a data-processing bug, so this guide does not use its results. |

### 14.5 FP8 attention (2024–2026)

| Work | Contribution | Boundary |
|---|---|---|
| [FlashAttention-3 2024](https://arxiv.org/abs/2407.08608) | FP8 forward attention on Hopper with block quantization and Hadamard "incoherent processing" (2.6× lower error with outliers). | Forward only. |
| [SageAttention3 2025](https://arxiv.org/abs/2505.11594) | 8-bit attention training (SageBwd, INT8): lossless fine-tuning, slower pretraining convergence. | INT8, not FP8; pretraining gap not quantified. |
| [Qiu and Yao 2025](https://arxiv.org/abs/2510.04212) | Analyzes why low-precision flash attention training fails: biased rounding feeding back through similar low-rank representations. | Mechanism paper. |
| [Low-Precision FA4 2026](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) (Meta) | MXFP8 forward and backward on GB300, quantization fused into producers; used in production training of an ads model with neutral quality. | Production evidence is for a recommendation model, not an LLM. |
| [Delta-Matching 2026](https://arxiv.org/abs/2609.37852) | Traces the FP8 attention training gap to a forward/backward inconsistency in the softmax gradient and fixes it, matching BF16. | Model sizes in the ablation also differ in head dimension. |
| [Quantized Softmax 2026](https://arxiv.org/abs/2609.33591), [Rank-aware logit bounds](https://proceedings.mlr.press/v306/emadi26a.html) (ICML 2026) | Approximate softmax on a quantized grid; FP8 attention scales derived from spectral norms instead of observed maxima. | 124M-parameter experiments; theory. |
| [FLAMIA 2026](https://arxiv.org/abs/2611.03344), [Patel et al. 2026](https://arxiv.org/abs/2611.36044) | Document-local MXFP8 scales for packed sequences (1.10–1.40× attention-call speedup on B200); the shared-scale causal leak in V and its fix. | Attention-call timings, not whole steps. |

### 14.6 FP8 in reinforcement learning (2025–2026)

Section 13 covers the main results. In order: the rollout–training mismatch and truncated importance sampling ([Yao et al. 2025](https://fengyao.notion.site/off-policy-rl)); FP16 as a fix for BF16 mismatch ([Qi et al. 2025](https://arxiv.org/abs/2510.26788)); unified FP8 for learner and sampler ([LMSYS 2025](https://lmsys.org/blog/2025-11-25-fp8-rl/), [Jet-RL 2026](https://arxiv.org/abs/2601.14243)); FP8 rollout with KV-cache recalibration and correction ([FP8-RL 2026](https://arxiv.org/abs/2601.18150), [NeMo RL 2026](https://developer.nvidia.com/blog/run-high-throughput-reinforcement-learning-training-with-end-to-end-fp8-precision/), [AIS 2026](https://arxiv.org/abs/2605.13907)); objective-level fixes ([Calibrated Clipping 2026](https://arxiv.org/abs/2609.22870)); and Blackwell MXFP8 economics ([Zhang 2026](https://arxiv.org/abs/2610.34915), [verl blog](https://verl-project.github.io/posts/2026-10-23-mxfp8-end-to-end-rl/)). [QeRL](https://arxiv.org/abs/2510.11696) and [QUADS](https://arxiv.org/abs/2607.15810) push the rollout to NVFP4.

### 14.7 Production models that report FP8 pretraining

| Model | What the report says |
|---|---|
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (Dec 2024), V3.1, [V4](https://arxiv.org/abs/2606.19348) (2026) | Fine-grained FP8, 14.8T tokens on 2,048 H800s. V3.1 moved to UE8M0 scales. V4's base checkpoints are "FP8 Mixed" (32–33T tokens), with FP4 used only for quantization-aware post-training. |
| [Nemotron-H 56B](https://arxiv.org/abs/2504.03624) (2025) | Per-tensor current scaling, E4M3 forward and E5M2 gradients, first and last 4 layers in BF16; 20T tokens on 6,144 H100s, under 0.1% loss gap. |
| [Llama 4 Behemoth](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) (2025) | FP8 pretraining at 390 TFLOPS/GPU on 32K GPUs; recipe not disclosed. |
| [Ling 2.0 / Ling-1T](https://arxiv.org/abs/2510.22115) (2025) | "Trained entirely in FP8" at 1T parameters: DeepSeek-style blocks, E4M3, plus a safeguard system that tracks underflow rate and quantization cosine distortion per op; at most 0.25% loss gap over 900B tokens. |
| [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) (2026) | FP8 "similar to DeepSeek-V3", router in FP32, 27T tokens. |
| [Mellum2](https://arxiv.org/abs/2605.31268) (2026) | Tensorwise FP8 with current scaling on 256 H200s, 10.6T tokens. |
| [A.X K2](https://arxiv.org/abs/2608.30181) (2026) | MXFP8, E4M3 in both passes, FP32 master weights and gradients, BF16 optimizer moments; 688B total / 33B active. |
| [Motif 3](https://arxiv.org/abs/2608.09119) (2026) | Selective MXFP8 for MoE experts and their communication on B200; 314B / 13.2B active, 12.5T tokens. |

Two counterexamples help calibrate: [Kimi K2](https://arxiv.org/abs/2507.20534) stores some activations in FP8 but states "we do not apply FP8 in computation", and [Nemotron 3 Super](https://docs.nvidia.com/nemotron/0.1.0/nemotron/super3/pretrain.html) skipped FP8 and pretrained in NVFP4.

### 14.8 What comes next: FP4

FP8 is now the conservative choice, and FP4 is where the research moved. NVIDIA's [NVFP4 pretraining recipe](https://arxiv.org/abs/2509.25149) trained a 12B model on 10T tokens to within about 1% of its FP8 baseline (MMLU-Pro 62.58 versus 62.62). It needed 2D $16\times16$ weight blocks, random Hadamard transforms on the weight-gradient inputs, stochastic rounding on gradients, and about 16% of the linear layers kept in BF16. [Quartet](https://arxiv.org/abs/2505.14669) and [Tseng et al.](https://arxiv.org/abs/2502.20586) train with MXFP4 using Hadamard rotations, and [transposition-invariant blocks](https://arxiv.org/abs/2607.24953) fix the transpose problem from Section 7 at 4 bits. Every FP4 recipe reuses the FP8 toolkit: fine-grained scales, high-precision accumulation, a few sensitive layers in BF16, and validation against a higher-precision baseline. The [numerics post](/blogs/numerics/) covers the NVFP4 format itself.

### 14.9 Open problems

- **Long-horizon evidence.** Most controlled FP8-versus-BF16 comparisons stop at or below 1T tokens, and production reports rarely include a BF16 control. Fishman et al. showed that failures can start after 200B tokens.
- **Attention in training.** Fixes for backward inconsistency and causal leakage appeared only in late 2026, and few long runs use them yet.
- **Small-batch regimes.** Fine-tuning and RL often run micro-batches below FP8's break-even point, where launch and cast overhead dominate.
- **Communication.** FP8 weight all-gather is common, but FP8 gradient reduction (FP8-LM's approach) is rare in current stacks.
- **Portability.** OCP versus FNUZ encodings, FP32 versus UE8M0 scales, and vendor-specific block layouts mean a recipe validated on one accelerator must be revalidated on another.

## 15. A study plan: reading order and exercises

Work through the stages in order. Each one pairs reading with the labs and an exercise that tests whether you can apply it.

| Stage | Read | Run | Exercise |
|---|---|---|---|
| **1. Numbers** | [Number Formats for Deep Learning](/blogs/numerics/); [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433); NVIDIA's [FP8 introduction](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/) | Labs 1–3 | Predict the E4M3 round-trip of 0.3, 17, and 500 before running them. Then find the smallest outlier, relative to the median, that flushes 1% of a Gaussian tensor under per-tensor E4M3. |
| **2. One linear layer** | [TE FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html); DeepSeek-V3 §3.3 | Labs 4–5 | Extend Lab 4 to rowwise scales. You will need a second, column-scaled copy of $X$ and $dY$ for the wgrad GEMM; check its error against FP32. |
| **3. Scaling recipes** | NVIDIA's [per-tensor and per-block scaling](https://developer.nvidia.com/blog/per-tensor-and-per-block-scaling-strategies-for-effective-fp8-training/) blog; the [MXFP8 recipe](https://arxiv.org/abs/2506.08027) | Labs 6–7 | Add an OCP-style round-down `pow2` mode to `quantize` and measure how often block maxima clip. Change Lab 7's accumulator to 12 bits and find the promotion interval that keeps the error under 0.1%. |
| **4. Stability** | [Fishman et al.](https://arxiv.org/abs/2409.12517); [FOG](https://arxiv.org/abs/2505.20524); [u-µP](https://arxiv.org/abs/2407.17465) | Labs 8–9 | Train a two-layer SwiGLU MLP on random data with strong weight decay for a few thousand steps. Track the cosine similarity of $w_1$ and $w_2$ per channel and the `amax` of the down projection's input. |
| **5. Systems** | [FP8-LM](https://arxiv.org/abs/2310.18313); [COAT](https://arxiv.org/abs/2410.19313); the [Megatron-Core MoE report](https://arxiv.org/abs/2603.07685) | Section 12 code (GPU) | On one H100 or B200, A/B a small GPT in BF16 and FP8 with TE or torchao. Report tokens/s, peak memory, and loss after a fixed token budget, then sweep the micro-batch size to find the break-even point. |
| **6. Frontier** | [Delta-Matching](https://arxiv.org/abs/2609.37852); [FLAMIA](https://arxiv.org/abs/2611.03344); [LMSYS](https://lmsys.org/blog/2025-11-25-fp8-rl/); [Jet-RL](https://arxiv.org/abs/2601.14243); [NVFP4 pretraining](https://arxiv.org/abs/2509.25149) | — | Pick one: run the RL replay test from Section 13 on two engines, or design a causal-prefix test for an FP8 attention kernel. |

For a talk that connects the Hopper and Blackwell recipes, watch Luca Wehrstedt's [FP8 Training From Hopper to Blackwell](https://www.youtube.com/watch?v=SBO2PmUKfUA) (Meta, PyTorch Conference Europe 2026).

## 16. The rules in one place, and a self-check

The whole guide reduces to nine rules. They hold for Hopper- and Blackwell-class GPUs and the recipes public as of late 2026.

1. **FP8 accelerates GEMMs and nothing else.** Measure the GEMM share of your step first, and expect 1.1–1.5× end to end, more for larger models (Section 2).
2. **Keep the error unbiased.** Rounding noise averages out; clipping and flushing to zero do not. Clamp before casting, and look at the worst rows and tokens, not the median (Sections 3 and 7).
3. **Compute scales from the tensor being cast.** Delayed scales clip spikes (Section 6).
4. **Use the finest scale groups your kernels support, and then E4M3 for every tensor.** Per-tensor scales force E5M2 on gradients (Section 7).
5. **Accumulate wide.** On Hopper, use kernels that promote partial sums to FP32 (Section 8).
6. **Start with FP8 projections only.** Keep the attention core, norms, embeddings, LM head, and router in higher precision, and move each one as a separate experiment (Section 9).
7. **Validate over a long horizon.** Outliers can appear after hundreds of billions of tokens, in a few tensors and a few tokens. Monitor the down projection's input and the attention output projection's input (Section 10).
8. **Treat memory and communication savings as separate experiments** from FP8 compute (Section 11).
9. **In RL, match the learner's and the sampler's grids,** and run the replay test before training (Section 13).

### Self-check

| Question | Answer |
|---|---|
| Why did FP8, not INT8, become the training format? | Its exponent bits give relative precision across about 15 powers of 2, so one scale can cover values that differ by four orders of magnitude (Lab 3). INT8's evenly spaced levels lose small values as soon as one large value sets the scale. |
| Why did the 2022 recipes use E5M2 for gradients, and why do DeepSeek-V3 and MXFP8 use E4M3? | With one scale per tensor, gradients need E5M2's range. With per-row or per-block scales, the range problem goes away, and E4M3's extra mantissa bit wins (Lab 6). |
| A scale varies along the contracted dimension $K$. What must the GEMM kernel do? | Multiply each $K$-block's partial sum by its own scales before adding the blocks: promotion on Hopper, native block-scaled MMA on Blackwell. Scales along $M$ or $N$ can be applied once to the output. |
| Your FP8 run matches BF16 for 150B tokens, then diverges. Where do you look first? | At late-growing outliers: the down projection's input (SwiGLU alignment) and the attention output projection's input. Replay the steps before the spike with current or finer scaling, or with that one tensor in BF16. |
| Why does a 1×128 activation tile need re-quantizing for the weight-gradient GEMM, but a 128×128 weight block does not need it for dgrad? | Wgrad contracts over tokens, so the activation needs scales along the other axis ($128\times1$). A square block covers the same values in either orientation. |
| FP8 all-gather halves the bytes sent. How much faster is the training step? | You cannot tell from the bytes. It depends on how much all-gather time is exposed rather than overlapped with compute; torchao measured about +5% on top of FP8 compute. |
| In RL, both engines use E4M3. Why can the replayed log-probabilities still disagree? | Different scale granularities or layouts, different layers quantized, different KV-cache or attention precision, or a stale weight sync. Compare the actual quantized weights and replay the same tokens. |
| Your GPU is an A100. Can you study FP8 training? | You can study the numerics with the CPU labs and emulated recipes, as NVIDIA's MXFP8 paper did at scale. You cannot measure FP8 speed, because A100 has no FP8 tensor cores. |