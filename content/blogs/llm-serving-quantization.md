---
title: "Quantization for LLM Serving: A Practical Guide and Research Survey"
date: 2026-12-02
tags: ["quantization", "llm-serving", "llm-inference", "vllm", "kv-cache", "nvfp4", "awq", "gptq"]
author: "Ryan H."
description: "How quantization changes the bytes and FLOPs of LLM serving, one concept at a time: scales and clipping, group size, INT4 versus FP8, MXFP4 and NVFP4, decode versus prefill, AWQ and GPTQ, activation outliers and rotations, KV-cache quantization, and vision-language models. Includes runnable CPU labs, an end-to-end Qwen3-8B serving lab measured on a DGX Spark, and a survey of serving quantization research from 2022 to 2026."
summary: "Learn LLM serving quantization step by step: simulate the numerics in seven CPU labs, measure Qwen3-8B at BF16, INT4, FP8, NVFP4 and quantized KV caches with vLLM, then follow the research from LLM.int8() to NVFP4, QAD, and 4-bit KV kernels."
ShowToc: true
TocOpen: true
math: true
---

On a DGX Spark, Qwen3-8B in BF16 generates each token for a single user in 66.5 ms. With 4-bit AWQ weights, the same model takes 22.5 ms, almost 3× faster, with no measurable loss on GSM8K. Another 4-bit version, in NVIDIA's NVFP4 format, is the fastest of all with 32 concurrent users and on long prompts. Yet it recovers 20 percentage points fewer than BF16 of the codes hidden in a 12,000-token prompt. Both checkpoints are called "4-bit".

Quantization is the cheapest lever in LLM serving. Every decode step streams the model's weights and its KV cache from memory. Storing them in fewer bits buys faster tokens, longer contexts, and more concurrent users on hardware you already own. Every major serving engine supports it, many model releases ship quantized checkpoints, and each new GPU generation adds a lower-precision format. But a quantized model is faster only where its bottleneck is the bytes it saved. Its errors also surface first in what standard benchmarks sample least: long contexts, instruction following, documents, and images.

This guide builds the mental model to predict both effects, and then tests the predictions. Sections 2–4 explain the numerics of quantizing weights, activations, and the KV cache, one concept at a time, each with a CPU lab and the output it printed. Section 5 serves Qwen3-8B in 12 configurations on one GPU, and measures speed, capacity, and quality case by case. Sections 6–7 survey the research from 2022 to 2026 and the engines and toolkits that implement it.

## 1. How to use this guide

**What you should already know.**

- **Transformers and serving.** You know what a Transformer decoder layer contains, and you have served a model with an engine such as vLLM, SGLang, or TensorRT-LLM, or at least called one through an OpenAI-compatible API.
- **Number formats.** You know how a floating-point number is encoded: exponent and mantissa, and how BF16, FP8, and FP4 each give up precision, range, or both compared with FP32. Section 2.3 builds INT4, FP8, MXFP4, and NVFP4 on this. If it is new to you, read [Number Formats for Deep Learning](/blogs/numerics/), or watch the number-format part of [MIT 6.5940 Lecture 5](https://www.youtube.com/watch?v=Qg_3N8pdK9s).

You do not need to know any quantization method. [FP8 Training for LLMs](/blogs/fp8-training/) covers low precision during training. This guide covers serving only.

**Need a decision, not the theory?** Read Sections 3.1–3.3, then Section 5, Steps 1, 6, 7, and 9.

**How to run the labs.**

- **CPU labs.** These are a [Jupyter notebook](/llm-serving-quantization/cpu_labs.ipynb) that needs only Python 3.10+ and NumPy. The labs simulate the rounding, not the speed. The snippets in this post are excerpts. 
- **GPU lab.** This is five Python files under [`/llm-serving-quantization/gpu-lab/`](/llm-serving-quantization/gpu-lab/lab.py). It needs one NVIDIA GPU with at least 24 GB of memory, Linux, and vLLM 0.34.0. The NVFP4 configurations need a Blackwell GPU.


| Section | Concept | Lab | Afterward you can |
|---|---|---|---|
| 2.1 | A quantizer's scale, rounding, and clipping | CPU 1 | Explain why the best clipping range is not the maximum |
| 2.2 | Scale granularity and its storage cost | CPU 2 | Count the real bits per weight of a checkpoint |
| 2.3 | INT4, FP8, MXFP4, and NVFP4 | CPU 3 | Pick a format for your GPU and predict its error |
| 3 | Decode streams bytes; prefill spends FLOPs | CPU 4, GPU probe | Predict which precision speeds up your workload |
| 4.1 | Choosing low-bit weights: RTN, AWQ, GPTQ | CPU 5 | Explain what calibration data buys, and how it overfits |
| 4.2 | Activation outliers, SmoothQuant, rotation | CPU 6 | Explain why 4-bit activations needed rotations or FP4 block scales |
| 4.3 | KV-cache quantization | CPU 7 | Choose the axis and the format for K and V |
| 4.4 | Vision-language models | — | Decide which modules stay in high precision |
| 5 | End to end with vLLM | GPU lab | Run a matched speed, capacity, and quality comparison |
| 6–7 | Research 2022–2026, engines, toolkits | — | Place a new paper or checkpoint in the field |

**Research snapshot: December 2, 2026.** "State of the art" below means work public by that date. Every speedup depends on the model, the batch, the context length, the GPU, and the software version. The survey gives each number with its conditions.

## 2. Put a number on a grid: the quantizer

Every quantization method, from a 2022 INT8 paper to a 2026 FP4 kernel, makes the same three choices: how a scale maps real numbers onto a grid of codes (2.1), which numbers share one scale (2.2), and which values the grid contains (2.3). This section isolates each choice.

If you prefer to see the first choice worked on slides before reading the math, watch the **Linear Quantization** section (from 48:57 to the end) of MIT HAN Lab's [EfficientML.ai Lecture 5: Quantization (Part I)](https://www.youtube.com/watch?v=Qg_3N8pdK9s&t=2937s) (MIT 6.5940, Fall 2026). It explains scale, rounding, and clipping, and Lab 1 lets you measure each error yourself.

{{< youtube id="Qg_3N8pdK9s" start="2937" loading="lazy" title="EfficientML.ai Lecture 5 - Quantization (Part I), Linear Quantization section, MIT 6.5940 Fall 2026" >}}

### 2.1 Scale, round, and clip

A uniform quantizer stores an integer code $q$ for each real number $x$. With step size (scale) $s > 0$, zero point $z$, and code limits $q_{\min}, q_{\max}$:

$$
q=\operatorname{clip}\!\left(\operatorname{round}(x/s)+z,\;q_{\min},\;q_{\max}\right),
\qquad \hat{x}=s\,(q-z).
$$

The **zero point** $z$ is the code that represents real zero. A symmetric quantizer sets $z = 0$ and uses codes $-7 \ldots 7$ for INT4. An asymmetric one shifts $z$ so the 16 codes cover a range such as $[-0.2, 1.3]$. AWQ checkpoints, for example, store a zero point for every group of 128 weights (Section 2.2).

The scale trades two errors against each other. A large scale covers outliers but makes the step coarse, so nearby small values become indistinguishable. A small scale resolves small values but **clips** large ones. Lab 1 quantizes 4,096 Gaussian weights containing one outlier at 12 standard deviations, and sweeps the clipping range from the maximum down to 10% of it:

```python
def int_quant(x, scale, qmax=7):
    return np.clip(np.rint(x / scale), -qmax, qmax) * scale

x = np.array([-1.40, -0.31, 0.54, 1.08])
print("codes:", np.clip(np.rint(x / 0.2), -7, 7).astype(int), "  restored:", int_quant(x, 0.2))

rng = np.random.default_rng(0)
w = rng.normal(size=4096)
w[17] = 12.0                                    # one outlier, 12 standard deviations out

print("\nclip at    step   rounded to 0   rounding MSE   clipping MSE   total MSE   outlier restored")
for ratio in (1.0, 0.6, 0.4, 0.3, 0.2, 0.1):
    scale = ratio * np.abs(w).max() / 7
    restored = int_quant(w, scale)
    err2 = (restored - w) ** 2
    clipped = np.abs(w) > 7.5 * scale
    print(f"{ratio:4.1f}×max  {scale:6.3f}   {np.mean(np.abs(w) < scale / 2):11.1%}"
          f"   {err2[~clipped].sum() / w.size:12.5f}   {err2[clipped].sum() / w.size:12.5f}"
          f"   {err2.mean():9.5f}   {restored[17]:8.2f}")
```

```text
codes: [-7 -2  3  5]   restored: [-1.4 -0.4  0.6  1. ]

clip at    step   rounded to 0   rounding MSE   clipping MSE   total MSE   outlier restored
 1.0×max   1.714         60.8%        0.24724        0.00000     0.24724      12.00
 0.6×max   1.029         38.4%        0.08885        0.00563     0.09448       7.20
 0.4×max   0.686         25.9%        0.03965        0.01266     0.05230       4.80
 0.3×max   0.514         19.0%        0.02237        0.01725     0.03962       3.60
 0.2×max   0.343         12.7%        0.00984        0.02528     0.03512       2.40
 0.1×max   0.171          5.7%        0.00193        0.11964     0.12157       1.20
```

Read the table from top to bottom.

1. **A max-based scale wastes most of the grid.** With the scale set by the outlier, the step is 1.7, and 61% of the weights round to zero. The total error is 7× higher than the best setting.
2. **The mean-squared-error optimum clips hard.** Error is lowest at about 0.2× the maximum. There, rounding contributes 0.0098 and clipping contributes 0.0253, of which 0.0225 comes from the one outlier.
3. **Minimum MSE is not the right target when the outlier matters.** The best setting restores 12.0 as 2.4. If that weight multiplies an input feature that is always large, the 80% error on one weight can matter more than the small errors on thousands of others.

That last point is why the methods in Section 4 measure error at the layer's **output** on real inputs, not on the weights alone. Calibration methods such as AWQ, GPTQ, and AutoRound search clipping ranges and rounding decisions against that output error.

### 2.2 Granularity: who shares a scale, and what it costs

One scale per tensor is cheap, but it lets one large value coarsen the step for every other value (Lab 1). Finer **granularity** gives each region its own range. The table describes a weight `W` stored as `[out, in]`, as PyTorch stores it:

| Granularity | Who shares one scale | Typical use |
|---|---|---|
| Per tensor | Every value in the tensor | FP8 activations with a static scale; FP8 KV cache with `scale = 1.0` |
| Per output channel | One row of `W`: all the weights feeding one output | INT8 and FP8 weights |
| Per group | 32–128 consecutive input weights of one output channel | INT4 weights (AWQ and GPTQ use 128) |
| Per token | One row of activations, or one token's K or V | Dynamic INT8 and FP8 activations, per-token KV |
| Per block | A 1×16 or 1×32 vector (NVFP4, MX), or a 128×128 tile (DeepSeek-style FP8) | Hardware block-scaled formats |

When someone says "per channel", ask which axis. For an activation laid out as `[token, feature]`, per-channel means one scale per feature across tokens. Per-token means one scale per token across features. Section 4.3 shows that the choice of axis decides whether a KV cache survives 4 bits.

Scales cost bytes. Lab 2 packs real 4-bit codes, two per byte, with one FP16 scale per group, and counts the arrays. Eight of 128 input channels are 8× larger than the rest:

```python
def pack_int4(values, group_size):
    values = np.asarray(values, dtype=np.float32)
    if group_size <= 0 or values.shape[-1] % group_size:
        raise ValueError("group_size must divide the last dimension")
    groups = values.reshape(-1, group_size)
    maxima = np.max(np.abs(groups), axis=1, keepdims=True)
    scales = np.where(maxima == 0, 1, maxima / 7).astype(np.float16)     # one FP16 scale per group
    codes = np.clip(np.rint(groups / scales.astype(np.float32)), -7, 7).astype(np.int8)
    nibbles = codes.ravel().astype(np.uint8) & 15
    if nibbles.size % 2:
        nibbles = np.pad(nibbles, (0, 1))
    packed = nibbles[0::2] | (nibbles[1::2] << 4)                        # two codes per byte
    return packed, scales

def unpack_int4(packed, scales, shape, group_size):
    codes = np.empty(packed.size * 2, dtype=np.int16)
    codes[0::2] = packed & 15
    codes[1::2] = packed >> 4
    codes = codes[:math.prod(shape)]
    codes[codes >= 8] -= 16                                              # sign-extend the nibble
    return (codes.reshape(-1, group_size) * scales.astype(np.float32)).reshape(shape)

def roundtrip(x, group_size):
    packed, scales = pack_int4(x, group_size)
    return unpack_int4(packed, scales, x.shape, group_size)

rng = np.random.default_rng(10)
weights = rng.normal(size=(32, 128)).astype(np.float32)
weights[:, :8] *= 8
print("group   stored bits/weight   weight MSE")
for group in (16, 32, 64, 128):
    buf, scale = pack_int4(weights, group)
    bits = 8 * (buf.nbytes + scale.nbytes) / weights.size
    mse = np.mean((roundtrip(weights, group) - weights) ** 2)
    print(f"{group:5d}   {bits:18.3f}   {mse:10.5f}")
```

```text
group   stored bits/weight   weight MSE
   16                5.000      0.05242
   32                4.500      0.09734
   64                4.250      0.19680
  128                4.125      0.38690
```

Halving the group size halves the error on this data, and costs another $16/g$ bits per weight. Real INT4 checkpoints use groups of 32–128, so a "4-bit" checkpoint stores 4.125–4.5 bits per weight, plus zero points if it is asymmetric. It also carries whatever stays at 16 bits. Qwen3-8B-AWQ, for example, leaves its embedding table and output projection (`lm_head`) in FP16. Section 5 shows that this `lm_head` alone accounts for a quarter of the checkpoint's decode traffic.

### 2.3 Integer and floating-point formats: INT4, FP8, MXFP4, NVFP4

The grid itself is the third choice. Integer grids space their levels evenly. Floating-point grids space them geometrically: fine near zero and coarse near the maximum. That suits the bell-shaped distributions of weights and activations. [Number Formats for Deep Learning](/blogs/numerics/) shows how the exponent and mantissa bits produce that spacing, and it explains E4M3, E2M1, and the block scales of MXFP4 and NVFP4. The formats that matter for serving in 2026:

| Format | Value grid | Scale and block | Bits per value, incl. scale | Native tensor-core input on |
|---|---|---|---|---|
| INT8 | 255 even levels | FP16 or FP32 per tensor, channel, or token | ≈8 | Ampere, Ada, Hopper, B200 (cut sharply on B300 and Rubin) |
| INT4 | 15 or 16 even levels | FP16 per group of 32–128 (+ zero point) | 4.125–4.5 | Ampere and Ada have INT4 tensor cores; Hopper and Blackwell do not. W4A16 kernels such as Marlin and Machete unpack INT4 to 16 bits in registers on every GPU |
| FP8 E4M3 | 3 mantissa bits, max ±448 | FP32 per tensor, channel, token, or 128×128 block | ≈8 | Ada, Hopper, Blackwell, AMD MI300 (as the "FNUZ" variant, max 240) and MI355X |
| MXFP8 | E4M3 or E5M2 | Power-of-two (E8M0) scale per 32 values | 8.25 | Blackwell, AMD MI355X |
| MXFP4 | E2M1: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} | Power-of-two (E8M0) scale per 32 values | 4.25 | Blackwell, AMD MI355X |
| NVFP4 | E2M1 | FP8 E4M3 scale per 16 values, plus FP32 per tensor | 4.5 | Blackwell and later (B200/B300 sm_100/103, RTX 50-series and GB10 sm_120/121) |

MX formats come from the [OCP Microscaling spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (2023). [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) is NVIDIA's format, and it is not part of OCP. Three hardware facts decide what you can gain:

- **The 2× FP4 rate needs FP4 on both operands.** On Blackwell, an FP4 weight times an FP8 activation runs at the FP8 rate ([CUTLASS docs](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md)). W4A16 (4-bit weights, 16-bit activations; Section 2.4) saves bytes, not FLOPs. W4A8 gets FP8 math, not FP4 math.
- **Hopper has FP8 tensor cores but no FP4.** On an H100, a 4-bit weight or KV value must be unpacked by ordinary instructions before the tensor cores see it.
- **Ampere has no FP8.** An A100 runs an FP8 checkpoint as weight-only FP8 (W8A16) through the Marlin kernel, which saves memory but does not speed up the math.

To compare formats, Lab 3 uses the **signal-to-quantization-noise ratio (SQNR)**: the data's mean square divided by the MSE of Section 2.1, on a log scale. Dividing by the signal makes results comparable across tensors of any scale:

$$
\text{SQNR} = 10\log_{10}\frac{\sum_i x_i^2}{\sum_i (\hat{x}_i - x_i)^2}\ \text{dB}.
$$

Higher is better, and every 10 dB cuts the noise power by 10×:

| SQNR | Noise power ÷ signal power | Relative RMS error | Cosine similarity to the original |
|---|---|---|---|
| 10 dB | 10% | 32% | 0.953 |
| 20 dB | 1% | 10% | 0.995 |
| 30 dB | 0.1% | 3.2% | 0.9995 |

Each extra bit halves the rounding step, which cuts the noise power by 4×, so one bit is worth about 6 dB (slightly more at 4 bits and below). You can predict INT4's score before running the lab. With an absmax scale per group, the step is the group maximum divided by 7, and rounding error spread evenly over ±step/2 has a mean square of step²/12. Together:

$$
\text{SQNR}_{\text{INT4}} \approx 10\log_{10}12 + 20\log_{10}7 - 20\log_{10}c \approx 27.7 - 20\log_{10}c\ \text{dB},
$$

where the **crest factor** $c$ is the RMS of the group maxima divided by the RMS of all values. In groups of 32, Lab 3's Gaussian data has $c \approx 2.4$, which predicts 20.1 dB, and its heavy-tailed data has $c \approx 3.75$, which predicts 16.2 dB. Compare both with the first row of the output below. Smaller groups and lighter tails lower $c$. Floating-point grids depend on $c$ less, because their step shrinks for small values. Like the MSE in Section 2.1, SQNR weighs every element equally, so it ranks formats on one tensor but does not predict model quality.

Lab 3 simulates three 4-bit formats on the same data, with round-to-nearest. The first column is Gaussian, like weights. The second is heavy-tailed, like activations:

```python
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])

def round_e2m1(v):
    idx = np.abs(np.abs(v)[..., None] - E2M1).argmin(-1)
    return np.sign(v) * E2M1[idx]

def round_e4m3(s):                                   # positive scales only; 3 mantissa bits
    e = np.floor(np.log2(s)).clip(-6, 8)
    step = 2.0 ** (e - 3)
    return np.minimum(np.rint(s / step) * step, 448)

def int4(x, group):
    b = x.reshape(-1, group)
    s = (np.abs(b).max(1, keepdims=True) / 7).astype(np.float16).astype(np.float64)
    s[s == 0] = 1
    return (np.clip(np.rint(b / s), -7, 7) * s).reshape(x.shape)

def mxfp4(x):
    b = x.reshape(-1, 32)
    amax = np.abs(b).max(1, keepdims=True)
    s = 2.0 ** (np.floor(np.log2(np.where(amax == 0, 1, amax))) - 2)   # E8M0: power of two
    return (round_e2m1(np.clip(b / s, -6, 6)) * s).reshape(x.shape)

def nvfp4(x):
    b = x.reshape(-1, 16)
    t = np.abs(x).max() / (6 * 448)                                     # FP32 per-tensor scale
    amax = np.abs(b).max(1, keepdims=True)
    s = round_e4m3(np.where(amax == 0, 1, amax / 6 / t)) * t            # E4M3 per-block scale
    return (round_e2m1(np.clip(b / s, -6, 6)) * s).reshape(x.shape)
```

```text
format                   bits/value                  Gaussian weights   heavy-tailed (Student t, 3 dof)
INT4, FP16 scale per 32         4.5                          20.21 dB                          16.89 dB
INT4, FP16 scale per 16         5.0                          21.35 dB                          18.96 dB
MXFP4, E8M0 scale per 32        4.2                          18.70 dB                          17.07 dB
NVFP4, E4M3 scale per 16        4.5                          20.41 dB                          20.89 dB
```

1. **On Gaussian weights, INT4 with fine groups matches NVFP4.** At equal storage (4.5 bits), INT4 is 0.2 dB behind. An FP4 grid is no automatic upgrade for weights, and the [MR-GPTQ paper](https://arxiv.org/abs/2509.23202) reached the same conclusion on real models.
2. **On heavy-tailed data, NVFP4 is 4 dB (about 0.7 bits) better than INT4 and MXFP4 at the same block size or storage.** Small blocks explain only part of the gain: INT4 with 16-value blocks spends half a bit more than NVFP4 and still trails it by 1.9 dB. The rest comes from the grid. E2M1 puts most of its levels near zero, where heavy-tailed data sits. Against MXFP4, NVFP4's E4M3 scale has a mantissa, so the block maximum also lands close to 6.
3. **MXFP4's power-of-two scale costs up to a factor of 2.** The block maximum lands anywhere in [4, 8), and values above 6 clip. This is why MXFP4 recipes lean harder on rotations than NVFP4 recipes do (Section 6.3).

### 2.4 Read a checkpoint label

"4-bit" can mean any of several different things. Read a label as *weights · activations · KV cache · algorithm · format*:

| Label | What is low precision | What runs in the hot kernel |
|---|---|---|
| **W4A16** (AWQ, GPTQ, AutoRound) | Weights in INT4, groups of 32–128 | Weights unpacked to BF16 in registers, then a BF16 GEMM. Saves weight bytes, not FLOPs |
| **W8A8-FP8** (e.g. Qwen3-8B-FP8) | Weights and activations in FP8, with one activation scale per 1×128 tile computed on the fly | FP8 tensor-core GEMM. Saves bytes and doubles peak FLOPs on Hopper and Blackwell |
| **W8A8-INT8** (SmoothQuant) | Weights and activations in INT8 | INT8 GEMM. Largely superseded by FP8 on Hopper and later |
| **W4A8** | INT4 or MXFP4 weights, FP8 activations | FP8 GEMM after a cheap INT4→FP8 conversion. Bytes of W4, math of FP8 |
| **W4A4-NVFP4 / MXFP4** | Weights and activations in FP4 | FP4 tensor-core GEMM. Blackwell and later |
| **KV8 / KV4** | Keys and values written into the paged KV cache | Attention reads the low-precision cache. It either dequantizes in registers or feeds FP8 tensor cores directly |
| **PTQ / QAT / QAD** | How the low-bit weights were produced: post-training quantization with calibration data, quantization-aware training, or quantization-aware distillation | — |

Format names leave out the details that decide accuracy:

- the scale axis and block size,
- which layers stay in BF16 (usually the embeddings, `lm_head`, MoE routers, and any vision encoder),
- whether activation scales are static (calibrated offline) or dynamic (computed per token).

Open `config.json` and look for `quantization_config` before you trust a label. For example, Qwen3-8B-FP8 specifies `"fmt": "e4m3"`, `"activation_scheme": "dynamic"`, and `"weight_block_size": [128, 128]`.

## 3. Find what limits your server: bytes or FLOPs

Quantization speeds up serving only by removing whichever resource is the bottleneck at that moment. So before choosing a format, find out which resource your workload exhausts. The diagram shows the three things quantization can shrink, and the phase each one slows down.

```mermaid
flowchart TB
  subgraph PRE["Prefill · bound by tensor-core FLOPs"]
    PF["GEMMs over every prompt token<br/>faster only with FP8 / FP4 activations (W8A8, W4A4)"]
  end
  subgraph DEC["Decode · bound by memory bytes"]
    D["One new token per sequence per step"]
  end
  W[("Weights<br/>streamed once per decode step<br/>smaller with W4A16, W8A8, W4A4")]
  KV[("KV cache<br/>read every step, grows every token<br/>smaller with KV8, KV4")]
  PF -->|"writes K, V for the prompt"| KV
  PF -->|"first token"| D
  W --> D
  KV --> D
  D -->|"appends K, V"| KV
```

### 3.1 Decode streams the weights; prefill reuses them

An LLM request has two phases:

- **Prefill** processes the prompt. Every prompt token passes through each weight matrix in one large matrix multiply.
- **Decode** generates one token per sequence per step. Every step reads every weight once, however many sequences are in the batch.

For a linear layer with $m$ token rows, $k$ inputs, and $n$ outputs, the matrix multiply costs $2mkn$ FLOPs and reads $kn \cdot b$ bytes of weights, where $b$ is bytes per weight. Its **arithmetic intensity** against weight traffic is

$$
I = \frac{2mkn}{kn\,b} = \frac{2m}{b}\ \text{FLOP/byte}.
$$

A GPU becomes compute-bound when $I$ exceeds its **ridge point**: peak FLOP/s divided by memory bandwidth.

| GPU | Peak dense BF16 | Memory bandwidth | Ridge point | BF16 rows $m$ to become compute-bound |
|---|---|---|---|---|
| H100 SXM | 989 TFLOP/s | 3.35 TB/s | 295 FLOP/B | ≈ 295 |
| B200 | 2,250 TFLOP/s | 8 TB/s | 281 FLOP/B | ≈ 281 |
| DGX Spark GB10 (measured, Section 5) | 91 TFLOP/s | 244 GB/s | 374 FLOP/B | ≈ 374 |

Here $m$ is the number of tokens the engine schedules in one step. A decode batch of 32 sequences has $m = 32$, an order of magnitude below the ridge. So **at short context, decode time is weight bytes divided by bandwidth, and shrinking the weights speeds it up almost proportionally.** (At long context the KV cache adds its own bytes; Section 3.2.) A prefill of an 8,192-token prompt has $m = 8192$. **Prefill time is FLOPs divided by the tensor-core rate, so only formats with faster math help:** FP8 and FP4 activations, not W4A16. vLLM's chunked prefill mixes prompt chunks into decode steps, so in a busy server $m$ can reach `--max-num-batched-tokens` even while users are decoding.

W4A16 moves the ridge. With $b = 0.5$, the 4-bit GEMM becomes compute-bound at a quarter of the batch size: about 94 rows on the Spark and 74 on an H100. BF16 stays memory-bound up to 280–375 rows (table above), so between those points W4A16 keeps a shrinking advantage, approaching 1× near BF16's ridge. Beyond that, unpacking INT4 is pure overhead. [Marlin](https://arxiv.org/abs/2408.11743) reported near-ideal 4-bit speedups up to batch 16–32, falling to about 1.5× at batch 128.

### 3.2 The KV cache grows with every token

Attention reads each sequence's cached keys and values at every decode step. For full-attention layers, with $L$ layers, $H_{kv}$ KV heads, head dimension $D$, $b$ bytes per value, and $T_i$ resident tokens in sequence $i$:

$$
M_{KV} = 2\,L\,H_{kv}\,D\,b\sum_i T_i .
$$

The factor 2 counts K and V. Qwen3-8B has 36 layers, 8 KV heads (grouped-query attention with 32 query heads), and head dimension 128. That is **144 KiB per token in BF16**. Weight compression saves a fixed amount per replica. KV compression saves an amount that grows with every resident token. In practice, KV precision decides two things:

- **Capacity:** how many sequences fit in memory before the engine queues new requests or preempts running ones.
- **Long-context decode time:** at long context, the KV bytes read per step can exceed the weight bytes.

For real engines, add scale arrays, page rounding, and any layers or tokens kept in high precision. Count a shared prompt prefix once. Use the window size for sliding-window layers, and the per-rank heads under tensor parallelism. Models with multi-head latent attention (MLA), such as DeepSeek-V3, cache a compressed latent vector instead, so this formula does not apply to them.

### 3.3 Predict before you measure

Lab 4 turns both formulas into numbers. It uses two quantities measured on the DGX Spark by the GPU lab's `probe.py` (Section 5, Step 3): the measured read bandwidth, and the bytes each Qwen3-8B checkpoint streams per decode step.

```python
LAYERS, KV_HEADS, HEAD_DIM = 36, 8, 128
VALUES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM          # K and V, every layer

def kv_gib(tokens, bits, group=None, scale_bits=0):
    effective = bits if group is None else bits + scale_bits / group
    return tokens * VALUES_PER_TOKEN * effective / 8 / 2**30

for label, bits, group, scale_bits in [("BF16", 16, None, 0), ("FP8", 8, None, 0),
                                       ("FP8 + FP32 scale per token-head", 8, 128, 32),
                                       ("INT4 + FP32 scale per token-head", 4, 128, 32)]:
    gib = kv_gib(32768, bits, group, scale_bits)
    print(f"  {label:34s} one 32K-token sequence: {gib:6.3f} GiB"
          f"   tokens that fit in 3 GiB: {3 / kv_gib(1, bits, group, scale_bits):9,.0f}")

BANDWIDTH = 244e9                      # bytes/s, measured by probe.py on GB10
WEIGHT_BYTES = {"BF16": 15.14e9, "W8A8 FP8": 8.19e9, "W4A16 INT4": 4.85e9}   # read per step
KV_BYTES_PER_VALUE = {"BF16": 2, "FP8": 1}

def step_ms(weights, kv, batch, context):
    kv_bytes = batch * context * VALUES_PER_TOKEN * KV_BYTES_PER_VALUE[kv]
    return (WEIGHT_BYTES[weights] + kv_bytes) / BANDWIDTH * 1e3
```

```text
KV bytes per token at BF16: 144 KiB
  BF16                               one 32K-token sequence:  4.500 GiB   tokens that fit in 3 GiB:    21,845
  FP8                                one 32K-token sequence:  2.250 GiB   tokens that fit in 3 GiB:    43,691
  FP8 + FP32 scale per token-head    one 32K-token sequence:  2.320 GiB   tokens that fit in 3 GiB:    42,367
  INT4 + FP32 scale per token-head   one 32K-token sequence:  1.195 GiB   tokens that fit in 3 GiB:    82,241

predicted ms per decode step (memory-bound), GB10
 batch x context        BF16 / KV BF16         BF16 / KV FP8    W8A8 FP8 / KV BF16     W8A8 FP8 / KV FP8  W4A16 INT4 / KV BF16   W4A16 INT4 / KV FP8
     1 x 512                      62.4                  62.2                  33.9                  33.7                  20.2                  20.0
     1 x 32768                    81.9                  72.0                  53.4                  43.5                  39.7                  29.8
    32 x 512                      72.0                  67.0                  43.5                  38.5                  29.8                  24.8
    16 x 8192                    141.3                 101.7                 112.8                  73.2                  99.1                  59.5
    32 x 16384                   378.9                 220.5                 350.4                 192.0                 336.7                 178.3
```

The short-context rows predict the GPU lab's `decode-c1` and `decode-c32` benchmarks (Section 5). The long-context rows show where the balance shifts:

1. **One user with a short prompt:** W4A16 should be 3.1× faster than BF16 (62.4 → 20.2 ms), and FP8 KV should do nothing (62.4 → 62.2 ms).
2. **Sixteen users with 8K-token prompts:** KV reads (19.3 GB) exceed the BF16 weights (15.1 GB). FP8 KV now saves 28%, about as much as W4A16 weights. The two savings add up: 141 → 60 ms.
3. **Thirty-two users at 16K tokens:** KV dominates. Quantizing weights barely matters, and quantizing KV matters a lot.

Rows 2 and 3 assume every sequence is resident at once. That takes 19–77 GB of BF16 KV cache. The GPU lab gives each server only 3 GiB, which holds two of its 8.3K-token requests at BF16, five at FP8, and nine at INT4. So the lab's `long-c16` workload measures the other effect of KV precision, how many requests run while the rest queue, rather than these step times.

The model ignores compute, attention-kernel efficiency, and scheduling. Section 5 measures how close a real server gets.

## 4. Choose what to quantize, and how

Weights, activations, and the KV cache fail in different ways, so each has its own family of methods. This section gives each target one lab.

### 4.1 Weights: round-to-nearest, AWQ, and GPTQ

Weights are fixed after training, so you can spend time choosing their low-bit codes offline. A linear layer's error is $X(W - \hat W)$, which depends on the inputs $X$ as well as the weights. A small rounding error on a weight that multiplies a large input feature costs more than a large error on a weight whose input is near zero. The three standard methods use the inputs differently:

- **Round-to-nearest (RTN)** ignores the inputs.
- **[AWQ](https://arxiv.org/abs/2306.00978)** (activation-aware weight quantization) multiplies input channel $j$ of $W$ by $d_j = \text{size}_j^{\alpha}$ and divides the input by $d_j$, where $\text{size}_j$ is input channel $j$'s mean absolute value on the calibration data. The product is unchanged, but the weights that see large inputs get finer steps. It searches one scalar $\alpha$ per layer on calibration data.
- **[GPTQ](https://arxiv.org/abs/2210.17323)** rounds one input column at a time. It pushes each column's rounding error onto the columns not yet rounded, weighted by the inverse of the input covariance $H = X^\top X / n$. *Act-order* rounds the highest-energy columns first.

All three produce the same storage format. Lab 5 compares them on a layer with two high-magnitude input channels and correlated features, using 256 and then 4,096 calibration rows. The layer has 128 inputs.

```python
def gptq(w, x_cal, group=32, damp=0.01, act_order=False):
    out_dim, k = w.shape                                   # w is [out, in]
    order = np.argsort(-np.mean(x_cal ** 2, axis=0)) if act_order else np.arange(k)
    scales = np.repeat(np.abs(w.reshape(out_dim, -1, group)).max(2) / 7, group, axis=1)
    w, scales = w[:, order].astype(np.float64), scales[:, order]
    h = (x_cal.T @ x_cal / len(x_cal))[order][:, order]
    h += damp * np.mean(np.diag(h)) * np.eye(k)            # dampening keeps H invertible
    u = np.linalg.cholesky(np.linalg.inv(h)).T             # H^-1 = U^T U, U upper triangular
    q = np.zeros_like(w)
    for i in range(k):
        q[:, i] = np.clip(np.rint(w[:, i] / scales[:, i]), -7, 7) * scales[:, i]
        err = (w[:, i] - q[:, i]) / u[i, i]
        w[:, i:] -= np.outer(err, u[i, i:])                # later columns absorb the error
    restored = np.empty_like(q)
    restored[:, order] = q
    return restored

def awq(w, x_cal, group=32):
    size = np.mean(np.abs(x_cal), axis=0)
    size /= size.mean()
    def error(alpha):
        d = size ** alpha
        return relative_error((x_cal / d) @ roundtrip(w * d, group).T, x_cal @ w.T)
    d = size ** min([0, 0.25, 0.5, 0.75, 1.0], key=error)
    return roundtrip(w * d, group) / d                     # equivalent weights, for comparison

rng = np.random.default_rng(20)
gain = np.ones(128)
gain[[4, 71]] = [14, 20]                                   # two high-magnitude input channels
mix = np.eye(128) + rng.normal(size=(128, 128)) / np.sqrt(128)   # correlated features
sample = lambda n: (rng.normal(size=(n, 128)) @ mix) * gain
x_test, x_pool = sample(1024), sample(4096)                # held-out rows; calibration pool
w = rng.normal(size=(48, 128))
```

```text
calibration rows   method             calibration error   held-out error
             256   RTN                           0.1069           0.1066
             256   AWQ scale search              0.0593           0.0621
             256   GPTQ                          0.0721           0.0916
             256   GPTQ + act-order              0.0509           0.0757
            4096   RTN                           0.1068           0.1066
            4096   AWQ scale search              0.0613           0.0620
            4096   GPTQ                          0.0797           0.0805
            4096   GPTQ + act-order              0.0604           0.0627
```

1. **Both calibrated methods beat RTN.** On held-out inputs with enough calibration data, AWQ and GPTQ with act-order cut layer error by about 40%, and plain GPTQ by 25%.
2. **GPTQ overfits a small calibration set.** It fits 128×128 covariance entries. With 256 rows, its calibration error (0.072) is far below its held-out error (0.092). With 4,096 rows the gap closes. AWQ fits one scalar per layer and barely notices the difference.
3. **Act-order matters when a few channels dominate.** Rounding the two large channels first lets every other column absorb their error.

On a real model, $k$ is 4,096 or more, so calibration needs hundreds of thousands of token rows that resemble production traffic. The usual recipe of 128–512 sequences of 2,048 tokens gives about 0.25–1M rows. Rerun the lab with `mix = np.eye(128)`: with uncorrelated inputs GPTQ has nothing to exploit, and AWQ helps only because of the two large channels.

### 4.2 Activations: outliers, smoothing, and rotation

To use FP8 or FP4 *math*, the activations must be low-precision too, and activations are harder than weights. [LLM.int8()](https://arxiv.org/abs/2208.07339) found that from about 6.7B parameters onward, a few hidden **feature channels** are 20–100× larger than the rest in most tokens. Any scale that covers them rounds the other channels to a handful of levels. Lab 6 builds a layer `Y = X W` with four 60× input channels and compares the standard fixes. To match that equation, `W` here is `[in, out]`, so row $j$ of `W` holds input channel $j$'s weights.

- **Per-token scales** give each token its own range, but the outlier channels still set that range. Weights use one scale per output channel throughout (`quant_out_channels`).
- **[SmoothQuant](https://arxiv.org/abs/2211.10438)** divides input channel $j$ by $s_j = \sqrt{\max|X_j| / \max|W_j|}$ and multiplies row $j$ of $W$ by the same $s_j$. The product $(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W)$ is unchanged, and the difficulty moves from the activations into the weights.
- **Hadamard rotation** ([QuaRot](https://arxiv.org/abs/2404.00456), [SpinQuant](https://arxiv.org/abs/2405.16406)) uses $XW = (XH)(H^\top W)$ for an orthogonal $H$. Each outlier spreads across all 1,024 channels.

```python
def quant_rows(m, bits):                 # symmetric, one scale per row
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(m).max(axis=1, keepdims=True) / qmax
    s[s == 0] = 1
    return np.clip(np.rint(m / s), -qmax, qmax) * s

rng = np.random.default_rng(2)
tokens, d_in, d_out = 256, 1024, 1024
X = rng.normal(size=(tokens, d_in))
X[:, [7, 300, 555, 901]] *= 60           # systematic outlier channels
W = rng.normal(size=(d_in, d_out)) / math.sqrt(d_in)
Y = X @ W

s = np.sqrt(np.abs(X).max(0) / np.abs(W).max(1))        # SmoothQuant scale, alpha = 0.5
H = hadamard(d_in)
recipes = [
    ("W8A8, per-tensor activations",        quant_tensor(X, 8) @ quant_out_channels(W, 8)),
    ("W8A8, per-token activations",         quant_rows(X, 8) @ quant_out_channels(W, 8)),
    ("W8A8, SmoothQuant + per-token",       quant_rows(X / s, 8) @ quant_out_channels(W * s[:, None], 8)),
    ("W4A16, weights only (reference)",     X @ quant_out_channels(W, 4)),
    ("W4A4, per-token activations",         quant_rows(X, 4) @ quant_out_channels(W, 4)),
    ("W4A4, SmoothQuant + per-token",       quant_rows(X / s, 4) @ quant_out_channels(W * s[:, None], 4)),
    ("W4A4, Hadamard rotation + per-token", quant_rows(X @ H, 4) @ quant_out_channels(H.T @ W, 4)),
]
```

```text
recipe                                 relative output error
W8A8, per-tensor activations           0.1126
W8A8, per-token activations            0.0553
W8A8, SmoothQuant + per-token          0.0111
W4A16, weights only (reference)        0.1397
W4A4, per-token activations            0.2919
W4A4, SmoothQuant + per-token          0.2015
W4A4, Hadamard rotation + per-token    0.1702

peak/RMS of token 0: 23.4 before rotation, 2.3 after
```

1. **At 8 bits, smoothing is enough.** SmoothQuant cuts the error 5× compared with per-token scales.
2. **At 4 bits, smoothing alone is not enough.** The weights have only 15 levels to absorb the moved difficulty.
3. **Rotation flattens the outliers.** It drops each token's peak-to-RMS ratio from 23 to 2.3, and brings W4A4 within 0.03 of the weight-only error.

The remaining error is the 4-bit weights themselves, with one scale per output channel. Real recipes add groups or GPTQ on top. The cost of rotation is runtime. Most Hadamard matrices fold into the adjacent weights offline, but QuaRot and SpinQuant keep some *online* rotations, before the MLP down projection and on K/V, which run every step.

Blackwell's FP4 formats attack the same problem differently. A 16-value block (NVFP4) contains at most a few outliers, so each block gets its own range. Section 6.3 covers how that changes the case for rotation.

### 4.3 KV cache: quantize K and V along different axes

The KV cache is written one token at a time and read at every decode step. Its two halves play different roles in attention:

- **Keys** go into the scores $\mathrm{softmax}(qK^\top/\sqrt{d})$, so key error moves probability mass between tokens.
- **Values** are mixed by those probabilities, so value error changes what each chosen token contributes.

Real keys carry a few **persistent large channels**, much like activations. Values show no such channel pattern ([KIVI](https://arxiv.org/abs/2402.02750)). Attention mixes values token by token, so a per-token scale keeps each value's rounding error inside its own token. Lab 7 builds one head with large key channels, and gives a few value tokens a high norm to show what per-token scales isolate. It quantizes K and V to INT4 with groups of 32, either across features of one token (`token`) or across 32 tokens of one feature (`channel`). `rotated token` multiplies K by a Hadamard matrix first, then uses token scales. The query sees the same rotation, so the logits are unchanged before rounding.

```python
rng = np.random.default_rng(30)
n_tokens, head_dim = 512, 64               # one head; Qwen3 heads are 128 wide
k = rng.normal(size=(n_tokens, head_dim))
v = rng.normal(size=(n_tokens, head_dim))
q = rng.normal(size=(12, head_dim))        # 12 queries attend over all 512 tokens
k[:, [2, 11]] *= 9                         # persistent key channels
v[::13] *= 10                              # occasional high-norm value tokens
Hk = hadamard(head_dim)

def quant_axis(m, axis):
    if axis == "channel":
        return roundtrip(np.ascontiguousarray(m.T), 32).T
    if axis == "rotated token":
        return roundtrip(m @ Hk, 32) @ Hk.T
    return roundtrip(m, 32)
```

```text
K axis          V axis      logit RMSE   attention KL   output rel. error
token           token          0.3397       0.088391              0.5478
token           channel        0.3397       0.088391              0.6433
channel         token          0.1756       0.012754              0.1702
channel         channel        0.1756       0.012754              0.3378
rotated token   token          0.1569       0.015965              0.1916
rotated token   channel        0.1569       0.015965              0.3579
```

1. **Per-channel keys keep the attention distribution 7× closer.** This is the [KIVI](https://arxiv.org/abs/2402.02750) recipe: keys per channel, values per token.
2. **Value error does not change the scores.** The V axis leaves the logits and KL untouched but changes the output, and per-token V wins.
3. **Per-channel keys clash with a paged cache.** A scale that spans 32 tokens needs all 32 before it can be computed. That is why KIVI keeps the most recent tokens in full precision, and why a cache that appends one token per step prefers per-token scales.
4. **Rotation gives both.** The `rotated token` row keeps the per-token layout and nearly matches per-channel accuracy (KL 0.0160 vs 0.0128). This is the idea behind [TurboQuant](https://arxiv.org/abs/2504.19874), [SAW-INT4](https://arxiv.org/abs/2604.19157), and vLLM's `int4_per_token_head`, which rotates before rounding.

Two more facts shape KV quantization in practice.

- **FP8 KV is the safe default, up to the context length you have tested.** E4M3 has enough range for keys and values with one scale per tensor, or per token and head, and Hopper's FP8 attention kernels can consume it directly. At about 120K tokens, though, even FP8 KV lost 13 points of retrieval accuracy in vLLM (Section 6.5).
- **4-bit KV needs a kernel that hides the unpacking.** On Hopper, 4-bit KV can be *slower* than FP8 KV. Section 6.5 explains why.

### 4.4 Vision-language models: quantize the decoder, keep the encoder

A vision-language model (VLM) such as Qwen2.5-VL runs three stages. It preprocesses the image, runs a vision encoder (a ViT) and a projector that map image patches to "visual tokens", and then runs the language decoder over visual and text tokens together. Production recipes quantize the decoder and leave the vision tower in BF16:

- [Qwen2.5-VL-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/blob/main/config.json) excludes `visual` from quantization. Its embeddings and `lm_head` also stay at 16 bits, so the checkpoint is 6.9 GB against 16.6 GB for BF16: 2.4× smaller, not 4×.
- Qwen's official Qwen3-VL FP8 checkpoints exclude the whole vision tower (`visual.blocks`, `merger`, `patch_embed`) and `lm_head`.
- LLM Compressor's [Qwen2.5-VL example](https://github.com/vllm-project/llm-compressor/blob/main/examples/multimodal_vision/qwen_2_5_vl_example.py) ignores `re:visual.*` and calibrates with 512 real images.

The encoder stays in high precision for four reasons:

1. **It is small.** The encoder is about 8% of Qwen2.5-VL-7B's parameters, so quantizing it saves little memory.
2. **It does not benefit from weight-only kernels.** It runs once per image over hundreds of patches, which makes it compute-bound. Only FP8 or FP4 activations would speed it up, and its activations are the hardest to quantize (point 4).
3. **Its errors reach everything downstream.** Every visual token inherits them. In LLaVA, the ViT holds about 4% of the parameters but 20–30% of the quantization sensitivity ([Das et al., 2026](https://arxiv.org/abs/2601.15287)).
4. **Its activations are hard to quantize.** Visual activations span about −20 to 10 while text activations stay near ±0.5 ([MQuant](https://arxiv.org/abs/2502.00425)), so one shared activation scale fits neither.

A common misreading is that visual tokens are *more* sensitive than text tokens. Per token, they are less sensitive. Images are redundant, and [MBQ](https://arxiv.org/abs/2412.19509) measured language-token gradients more than 10× larger. The problem is volume. Hundreds of insensitive visual tokens dominate the calibration loss if every token is weighted equally, while OCR and chart answers hinge on the few visual tokens that carry fine detail. Evaluate a quantized VLM on OCR, chart, and document tasks first, because they degrade earliest. In the [VEQ](https://proceedings.mlr.press/v306/qin26d.html) study, InfoVQA dropped about 19 points with 4-bit weights, under every method tested, while MMBench barely moved.

## 5. Quantize and serve Qwen3-8B, step by step

This section takes one open model from BF16 to a quantized deployment decision. It tests four weight precisions and five KV-cache precisions under four load shapes, with two quality checks, on one GPU. The output and measurement below are from test run on the DGX Spark GB10 chip. The GB10 is a Blackwell GPU (sm_121) that shares 128 GB of LPDDR5x memory with the CPU, with a specified bandwidth of 273 GB/s. That bandwidth is about one twelfth of an H100's. So the Spark shows the memory-bound effects very clearly, but its absolute numbers do not transfer to datacenter GPUs. Section 5 shows how to rerun everything on your own hardware.

The rule for the whole section: **change one thing at a time.** Each configuration gets a fresh server with the same tokenizer, context limit, KV-cache memory budget, sampling settings, and benchmark seeds. Within a series, only the precision changes. Series 3 also changes the attention kernel, by design, because those KV formats ship with their own kernels.

### Step 1 — Pick candidates from your bottleneck and your GPU

Start from what you observe in production, not from a format. The first table maps a symptom to the comparison that tests it:

| What you observe | First comparison to run | Metric that tells the causes apart |
|---|---|---|
| Few concurrent users, short prompts, slow token streaming | BF16 vs W4A16 weights, same KV | Time per output token (TPOT) at concurrency 1 |
| Long prompts, slow first token | BF16 vs FP8 W8A8; on Blackwell, then FP8 vs NVFP4 W4A4 | Time to first token (TTFT) at concurrency 1 for a long prompt; prefill tokens/s |
| Requests queue or get preempted under load (vLLM's `/metrics`: `vllm:num_requests_waiting`, `vllm:num_preemptions`, `vllm:kv_cache_usage_perc`); long sessions | Same weights, BF16 KV vs FP8 KV, then 4-bit KV | KV-cache tokens available, output tokens/s at high concurrency, long-context accuracy |
| Image requests slow before any token appears | Time preprocessing, vision encoder, and prefill separately before changing precision | Per-stage milliseconds, visual-token count, TTFT |

The second table maps your GPU to the formats it runs natively (Section 2.3):

| GPU | Weights and activations to try | KV cache to try |
|---|---|---|
| Ampere (A100, RTX 30-series) | W4A16 (AWQ, GPTQ) through Marlin. FP8 checkpoints run as W8A16 | FP8 as storage only |
| Ada (L40S, RTX 40-series) | FP8 W8A8, W4A16 | FP8 |
| Hopper (H100, H200) | Block FP8 W8A8 for prefill-heavy or high-concurrency traffic; W4A16 for low-concurrency decode; W4A8 for both | FP8; 4-bit only with a kernel built for Hopper (Section 6.5) |
| Blackwell (B200, B300, RTX 50-series, GB10) | NVFP4 W4A4, FP8 W8A8, W4A16 | FP8; NVFP4 (native on sm_100 in vLLM) |
| AMD MI300X / MI325X; MI355X | FP8 (FNUZ variant); MI355X adds MXFP4 and MXFP8 | FP8 |
| Apple Silicon, CPU | MLX 4-bit, GGUF `Q4_K_M` | 8-bit or 4-bit as the engine supports |

The lab below covers rows 1–3 of the first table on a Blackwell GPU, so it can include NVFP4. On Hopper, Ada, or Ampere, drop the `w4a4` and `kv-nvfp4` configurations.

### Step 2 — Install vLLM and pin the checkpoints

1. On a Linux machine with an NVIDIA driver for CUDA 13, create a project directory and copy the five lab files into it: [`fetch_models.py`](/llm-serving-quantization/gpu-lab/fetch_models.py), [`probe.py`](/llm-serving-quantization/gpu-lab/probe.py), [`lab.py`](/llm-serving-quantization/gpu-lab/lab.py), [`quality.py`](/llm-serving-quantization/gpu-lab/quality.py), and [`calibrate.py`](/llm-serving-quantization/gpu-lab/calibrate.py).

2. In that directory, create an environment and install vLLM. `--torch-backend=auto` picks the PyTorch build that matches your driver. On the Spark it installed PyTorch 2.14.0 for CUDA 13.0, which runs on ARM64.

   ```bash
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   uv pip install "vllm==0.34.0" --torch-backend=auto
   ```

3. Download the four checkpoints. `fetch_models.py` records each repository's current commit in `revisions/` on first use. Later runs, and other machines you copy `revisions/` to, then fetch exactly the same weights.

   ```bash
   python fetch_models.py bf16 w4a16 w8a8 w4a4
   ```

   ```text
   bf16   Qwen/Qwen3-8B                b968826d9c46dd6066d109eabc6255188de91218
   w4a16  Qwen/Qwen3-8B-AWQ            4da05a8edb55c6046cce958586c33b61da07bb79
   w8a8   Qwen/Qwen3-8B-FP8            220b46e3b2180893580a4454f21f22d3ebb187d3
   w4a4   RedHatAI/Qwen3-8B-NVFP4      312e3de703471d60194c6a5cd513e06f4316ee28
   ```

The four checkpoints share the base model and tokenizer. They differ in format, and in how each publisher quantized them:

| Name | Repository | `quantization_config` |
|---|---|---|
| `bf16` | Qwen/Qwen3-8B | none |
| `w4a16` | Qwen/Qwen3-8B-AWQ | AWQ, 4 bits, group 128, zero point |
| `w8a8` | Qwen/Qwen3-8B-FP8 | FP8 E4M3, 128×128 weight blocks, dynamic activation scales |
| `w4a4` | RedHatAI/Qwen3-8B-NVFP4 | NVFP4 weights and activations, group 16, `lm_head` ignored, no KV scheme |

I chose Red Hat's NVFP4 checkpoint over NVIDIA's because NVIDIA's also sets an FP8 KV cache. That would change two variables at once.

### Step 3 — Predict the ceilings on your GPU

Before you start a server, measure the two numbers that bound serving speed, and count the bytes each checkpoint streams per decode step. [`probe.py`](/llm-serving-quantization/gpu-lab/probe.py) measures read bandwidth with a 4 GiB reduction and GEMM throughput with an 8192³ matrix multiply. It reads tensor sizes from the safetensors headers without loading any weights.

```bash
python probe.py
```

```text
GPU: NVIDIA GB10  (sm_121)
Measured read bandwidth:    244 GB/s
Measured dense GEMM:       91.3 TFLOP/s BF16,  188.2 TFLOP/s FP8

checkpoint stored GB read/token GB  decode ceiling
bf16           16.38         15.14     16.1 tok/s  ( 62.1 ms/token)
w4a16           6.10          4.85     50.2 tok/s  ( 19.9 ms/token)
w4a4            6.40          5.15     47.3 tok/s  ( 21.1 ms/token)
w8a8            9.44          8.19     29.7 tok/s  ( 33.6 ms/token)

Prefill ceiling (decoder GEMMs only, 6.95B params): 6,569 tok/s at BF16, 13,546 tok/s at FP8
```

Four observations come before any serving:

1. **The Spark reaches 89% of its 273 GB/s specification on a plain reduction.** That figure, not the datasheet's, is the right denominator.
2. **FP8 math is 2.06× faster than BF16 here.** Prefill should benefit from `w8a8`. It should not benefit from `w4a16`, which still multiplies in BF16.
3. **The 4-bit checkpoints are 2.6–2.7× smaller than BF16 on disk, not 4×.** Per decode step they read 2.9–3.1× fewer bytes, because the embedding table is read one row per token, not in full. But each step must still read the whole 16-bit `lm_head`, 1.24 GB (151,936 × 4,096 × 2 bytes). That is **26% of the W4A16 checkpoint's traffic per token**. Quantizing `lm_head` is the next lever, at a quality cost to test.
4. **NVFP4 reads 6% more bytes than AWQ.** It stores an FP8 scale per 16 weights, against AWQ's FP16 scale and zero point per 128.

### Step 4 — Serve one configuration and benchmark it by hand

Run one configuration manually first. This shows what the engine selects and what the benchmark reports.

1. In terminal 1, start the BF16 server:

   ```bash
   vllm serve ./models/bf16 --served-model-name study --host 127.0.0.1 --port 8000 \
     --max-model-len 32768 --gpu-memory-utilization 0.5 --no-enable-prefix-caching
   ```

   `--gpu-memory-utilization 0.5` gives vLLM half of the Spark's 128 GB of unified memory. On a 24 GB GPU, half would not even hold the 15.3 GiB of weights. There, use `lab.py`'s settings instead: `--max-model-len 16384 --kv-cache-memory-bytes 3221225472`.

   The startup log tells you which kernels and how much memory the engine chose. These are the lines to look for (abridged):

   ```text
   Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
   Model loading took 15.27 GiB memory and 4.486216 seconds
   [backbone] torch.compile took 11.94 s in total
   Graph capturing finished in 40 secs, took 1.03 GiB
   GPU KV cache size: 339,456 tokens, Maximum concurrency for 32,768 tokens per request: 10.36x
   init engine (profile, create kv cache, warmup model) took 134.17 s (compilation: 11.94 s)
   WARNING ... Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'temperature': 0.6, 'top_k': 20, 'top_p': 0.95}`.
   ```

   The last line matters for evaluation. Without `--generation-config vllm`, every request that omits sampling parameters samples at temperature 0.6, so two runs of the same configuration can disagree. The lab passes that flag, and also sets `temperature: 0` in every quality request.

2. In terminal 2, confirm the server is up: `curl -fsS http://127.0.0.1:8000/v1/models` should list a model with `"id":"study"`.

3. In terminal 2, measure single-user decode. `--ignore-eos` forces exactly 128 output tokens per request, and `--random-range-ratio 0` makes every prompt exactly 256 tokens:

   ```bash
   vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
     --model ./models/bf16 --served-model-name study \
     --dataset-name random --random-input-len 256 --random-output-len 128 \
     --random-range-ratio 0 --ignore-eos --max-concurrency 1 \
     --num-prompts 4 --num-warmups 1 --seed 0 \
     --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90
   ```

   The result block, abridged to the lines discussed here:

   ```text
   ============ Serving Benchmark Result ============
   Successful requests:                     4
   Maximum request concurrency:             1
   Benchmark duration (s):                  33.92
   Output token throughput (tok/s):         15.09
   ---------------Time to First Token----------------
   Median TTFT (ms):                        116.31
   -----Time per Output Token (excl. 1st token)------
   Median TPOT (ms):                        65.85
   P90 TPOT (ms):                           65.90
   ---------------Inter-token Latency----------------
   Median ITL (ms):                         65.89
   ==================================================
   ```

The measured 65.9 ms per token is about 6% above the 62.1 ms that `probe.py` predicted from bytes alone. A single-user decode step on this machine is a weight-streaming operation. The three latency metrics answer different questions:

- **TTFT** (time to first token) includes queueing and prefill.
- **TPOT** (time per output token) averages each request's decode time over its tokens after the first.
- **ITL** (inter-token latency) is the gap between successive streamed tokens.

Stop the server with Ctrl-C before starting another one.

### Step 5 — Run the full matrix

[`lab.py`](/llm-serving-quantization/gpu-lab/lab.py) automates Step 4 for every configuration. It starts `vllm serve` in its own process group, waits for `/health`, runs four benchmarks and two quality tasks, saves everything under `results/<config>/`, and stops the server. The configurations form four series, each with its own baseline:

| Series | Baseline → candidates | Held fixed | Question |
|---|---|---|---|
| 1. Weights | `bf16` → `w4a16` (AWQ), `w8a8` (FP8), `w4a4` (NVFP4) | BF16 KV; engine picks all kernels | What does each weight format do to decode, prefill, and quality? |
| 2. KV cache | `kv-bf16` → `kv-fp8` (`fp8_per_token_head`), `kv-int4` (`int4_per_token_head`) | BF16 weights; Triton attention for all three | What does KV precision do to capacity, long-context speed, and retrieval? |
| 3. KV presets | `kv-bf16` → `kv-nvfp4` (FlashInfer), `kv-tq4` (`turboquant_4bit_nc`) | BF16 weights | How do 4-bit presets that bring their own kernels compare? |
| 4. Combined | `w4a16+kv-bf16` → `w4a16+kv-fp8` | AWQ weights; Triton attention | Do weight and KV savings compose? |

`bf16` and `kv-bf16` serve identical precision through different attention kernels (FlashAttention and Triton). Their quality difference is a free A/A test: any candidate that differs from its baseline by no more than that is within the noise of a kernel change.

Every server gets the same settings:

- `--kv-cache-memory-bytes 3221225472`, a fixed **3 GiB KV budget**. By default vLLM 0.34 gives the KV cache whatever is left of 90% of GPU memory (`--gpu-memory-utilization 0.9`) after weights and activations. On a 128 GB machine that hides every capacity effect, and it would give each weight format a different cache size. A fixed byte budget makes KV capacity depend only on the KV dtype.
- `--dtype bfloat16`, `--max-model-len 16384`, `--no-enable-prefix-caching`, `--generation-config vllm`, `--seed 0`, and the BF16 checkpoint's tokenizer.

The four load shapes:

| Workload | Input / output tokens | Concurrency | Requests | Stresses |
|---|---|---|---|---|
| `decode-c1` | 256 / 128 | 1 | 8 | Weight bandwidth |
| `decode-c32` | 256 / 128 | 32 | 96 | Batched decode: weights shared across 32 sequences |
| `prefill-8k` | 8,192 / 1 | 1 | 6 | Tensor-core FLOPs |
| `long-c16` | 8,192 / 128 | 16 | 32 | KV capacity: 16 sequences of 8.3K tokens need 133K tokens of cache, but 3 GiB holds 2 to 9 of them, depending on KV dtype. The rest queue |

The two quality tasks, from [`quality.py`](/llm-serving-quantization/gpu-lab/quality.py):

- **GSM8K**, the first 500 test problems, greedy decoding, Qwen3's non-thinking mode, up to 512 generated tokens. It exercises multi-step generation, where weight and activation error accumulate.
- **Retrieval**, 60 synthetic prompts of about 12K tokens. Each lists 480 records such as `Record 17: the access code for unit-4821 is 093114.` and asks for the codes of two units at random depths. It exercises attention over a long KV cache, where KV error shows up first.

Each case is saved with its ID, so `lab.py report` compares every candidate with its baseline case by case. It reports a paired bootstrap 95% interval and the number of cases each side won.

```bash
python lab.py run all          # about 2 h 45 min on the Spark, 12-16 min per configuration
python lab.py report
```

`run all` skips `w4a16-gptq` until you build that checkpoint in Step 8. On my first pass one configuration failed. Step 6 explains why, and `lab.py` now avoids it.

### Step 6 — Read the speed results

`lab.py report` prints markdown. For each series it prints a speed table and a quality table, plus the environment from `results/env.json` (GB10, vLLM 0.34.0, PyTorch 2.14.0+cu130, and the four checkpoint revisions from Step 2). The complete output of my run is in [`results-gb10.md`](/llm-serving-quantization/gpu-lab/results-gb10.md). It includes the profiles, the calibration time, and the snippet that computes the per-request latencies and failure counts quoted below. Here is the weight series:

| config | weights GiB | c1 TPOT ms | c32 out tok/s | 8K TTFT ms | prefill tok/s |
|---|---|---|---|---|---|
| bf16 | 15.27 | 66.5 | 377 | 2,105 | 3,891 |
| w4a16 | 5.71 | 22.5 | 710 | 2,414 | 3,393 |
| w8a8 | 8.85 | 44.9 | 613 | 1,382 | 5,929 |
| w4a4 | 5.98 | 28.3 | 862 | 967 | 8,471 |

`c1 TPOT` is the median time per output token for one user (`decode-c1`). `c32 out tok/s` is the output throughput with 32 users (`decode-c32`). `8K TTFT` is the median time to first token for one 8,192-token prompt (`prefill-8k`), and `prefill tok/s` divides the prompt by it. Hold each number against its prediction:

| Config | Predicted ms/token (Step 3) | Measured c1 TPOT | Gap | Speedup over `bf16`: 1 user / 32 users / 8K prefill |
|---|---|---|---|---|
| `bf16` | 62.1 | 66.5 | +7% | — |
| `w4a16` (AWQ) | 19.9 | 22.5 | +13% | **2.96×** / 1.88× / 0.87× |
| `w8a8` (FP8) | 33.6 | 44.9 | +34% | 1.48× / 1.63× / 1.52× |
| `w4a4` (NVFP4) | 21.1 | 28.3 | +34% | 2.35× / **2.29×** / **2.18×** |

1. **Single-user decode follows the bytes.** BF16 and W4A16 land within 7% and 13% of the bandwidth prediction. W4A16 is 2.96× faster than BF16, close to the 3.1× that Lab 4 predicted.
2. **Weight-only quantization slows prefill.** W4A16 takes 15% longer than BF16 on the 8K prompt (2,414 vs 2,105 ms). At 8,192 rows the GEMM is compute-bound, and unpacking INT4 is extra work (Section 3.1).
3. **Only low-precision activations speed up prefill.** FP8 is 1.52× faster and NVFP4 2.18× faster. BF16 and FP8 reach 59% and 44% of `probe.py`'s ceilings. Those ceilings count only the linear layers, at the probe's ideal 8192³ shape, and attention over an 8K prompt adds about 17% more FLOPs.
4. **No format wins the whole load curve.** W4A16 is fastest for one user. W4A4 is fastest for 32 users and for prefill. Section 6.7 lists this as an open problem, and here it is on a single machine.
5. **FP8 and NVFP4 miss the byte prediction by a third at concurrency 1.** Rule 2 says to find the kernel before you believe either number.

**Find the kernel behind the gap.** `lab.py profile` restarts a server with vLLM's PyTorch profiler enabled (`--profiler-config`), generates 64 tokens for one user from a short prompt, and ranks the GPU kernels by time per token. Once the earlier runs have filled vLLM's compile caches, it takes under a minute per configuration:

```bash
python lab.py profile bf16 w4a16 w8a8 w4a4
```

The `w8a8` and `w4a16` results, abridged to the top kernels, with long C++ template names cut short (`…`):

```text
w8a8: 44.2 ms per token end to end, 43.6 ms of GPU kernels (99%)
  ms/token  share  kernel
     25.80    59%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 1u, 4096u, 128u, 128u, …
      9.41    22%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 1u, 12288u, 128u, 128u, …
      6.71    15%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, …
      0.40     1%  void deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<0u, 8u, 4096u, 128u, 128u, …
      0.23     1%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, …
      0.21     0%  void per_token_group_quant_8bit_packed_register_kernel<c10::BFloat16, c10::Float8_e4m3fn, …
w4a16: 23.0 ms per token end to end, 22.4 ms of GPU kernels (98%)
  ms/token  share  kernel
     14.76    66%  void marlin::Marlin<…
      6.76    30%  std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, …
      0.23     1%  void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, …
```

GPU kernels account for 98–99% of the wall time in every configuration, so the gap is not CPU or launch overhead. Divide the bytes each kernel must stream (from Step 3) by its time:

| Config | Linear-layer kernel | ms per token | Weight bytes per token | Effective bandwidth |
|---|---|---|---|---|
| `w4a16` | Marlin, INT4 unpacked to BF16 in registers | 14.8 | 3.61 GB | 245 GB/s |
| `w8a8` | DeepGEMM `sm120_fp8_fp4_gemm` | 35.8 | 6.95 GB | 194 GB/s |
| `w4a4` | CUTLASS NVFP4 GEMM via FlashInfer | 20.2 | 3.91 GB | 194 GB/s |
| all three | cuBLAS `gemvx` for the 16-bit `lm_head` | 6.7 | 1.24 GB | 185 GB/s |

`probe.py` measured 244 GB/s, so Marlin streams INT4 weights at the full bandwidth of the machine. The FP8 and NVFP4 tensor-core GEMMs leave a fifth of it unused at one row. Activation quantization, the extra work that W8A8 and W4A4 do every step, is small: its kernels in the top twelve add up to 0.35 ms per token for FP8 and 0.55 ms for NVFP4. For `w8a8`, the 10.6 ms gap (44.2 ms profiled against 33.6 ms predicted) breaks down as 7.3 ms of slower GEMMs, 1.6 ms of `lm_head`, 0.4 ms of activation quantization, about 0.8 ms of attention, norms, and sampling, and 0.6 ms outside GPU kernels. The formats did not cost the time; their kernels at one row did. That is why W4A4 loses to W4A16 for one user and wins with 32. The profile also confirms Step 3's warning: the 16-bit `lm_head` is 30% of W4A16's decode step.

The KV series holds the BF16 weights fixed. FP8 and INT4 KV share the Triton attention kernel with the `kv-bf16` baseline, while NVFP4 KV and TurboQuant bring their own kernels:

| config | attention | KV tokens | 8.3K requests that fit | long-c16 out tok/s | long-c16 median TTFT s | 8K TTFT ms | c1 TPOT ms |
|---|---|---|---|---|---|---|---|
| kv-bf16 | TRITON_ATTN | 21,824 | 2 | 17.8 | 103.0 | 2,537 | 67.6 |
| kv-fp8 | TRITON_ATTN | 42,304 | 5 | 22.6 | 62.6 | 3,545 | 67.8 |
| kv-int4 | TRITON_ATTN | 82,240 | 9 | 26.1 | 40.3 | 3,691 | 69.7 |
| kv-nvfp4 | FLASHINFER | 77,632 | 9 | 39.6 | 26.5 | 2,152 | 68.1 |
| kv-tq4 | FLASH_ATTN+TURBOQUANT | 63,488 | 7 | 28.7 | 39.5 | 2,240 | 69.1 |

1. **Capacity matches Lab 4 to within 0.2%.** The cache holds 21,824, 42,304, and 82,240 tokens, against Lab 4's 21,845, 42,367, and 82,241. NVFP4 holds 77,632, because its FP8 scale per 16 values costs more than INT4's FP32 scale per 128.
2. **At short context, KV precision changes nothing.** Single-user TPOT stays between 67.6 and 69.7 ms for every KV dtype, as Lab 4 predicted (62.4 vs 62.2 ms).
3. **Under long-context load, capacity turns into throughput.** As the resident requests grow from 2 to 5 to 9, the median wait for a first token in `long-c16` falls from 103 s to 63 s to 40 s. Output throughput rises from 17.8 to 22.6 to 26.1 tok/s.
4. **The kernel matters as much as the bits.** INT4 and NVFP4 both fit 9 requests. NVFP4 through FlashInfer delivers 39.6 tok/s, and INT4 through Triton delivers 26.1.
5. **Quantized KV is not free.** On the Triton path, FP8 and INT4 KV slow the 8K prefill by 40% and 45% (2,537 ms becomes 3,545 and 3,691 ms). FlashInfer's NVFP4 path does not (2,152 ms). And because more requests now share each decode step, a running request's TPOT in `long-c16` rises from 92 ms to between 177 and 292 ms. Capacity buys throughput and shorter queues, and it costs per-token latency.
6. **TurboQuant failed on the first pass, for an instructive reason.** The server exited at startup with `Selected backend AttentionBackendEnum.TURBOQUANT is not valid for this configuration. Reason: ['kv_cache_dtype not supported']`. vLLM's TurboQuant keeps the KV cache of the first two and last two layers in BF16 ("boundary protection"), so forcing `--attention-backend TURBOQUANT` fails on those four layers. Without the flag, vLLM picks FlashAttention for the boundary layers and TurboQuant for the other 32, and the startup log names both. The four BF16 layers cost capacity: 63,488 tokens, against about 82,000 for a cache that is 4-bit throughout. TurboQuant does not slow prefill (2,240 ms), but it lowers short-context throughput with 32 users by 8% (367 → 337 tok/s), in line with the vLLM study in Section 6.5.

The combined series asks whether weight and KV savings add up. Both configurations use AWQ weights and Triton attention:

| config | attention | KV tokens | 8.3K requests that fit | long-c16 out tok/s | long-c16 median TTFT s | 8K TTFT ms | c1 TPOT ms |
|---|---|---|---|---|---|---|---|
| w4a16+kv-bf16 | TRITON_ATTN | 21,824 | 2 | 27.2 | 68.7 | 2,791 | 22.4 |
| w4a16+kv-fp8 | TRITON_ATTN | 42,304 | 5 | 26.8 | 55.3 | 3,763 | 22.5 |

On this workload they do not add up. FP8 KV still fits 2.5× as many requests and shortens the queue (68.7 → 55.3 s), but output throughput stays flat (27.2 → 26.8 tok/s). W4A16 made each decode step cheap, so `long-c16`'s 32 prefills of 8,192 tokens became most of the work. On the Triton path, FP8 KV makes each of those prefills 35% slower (2,791 → 3,763 ms), which cancels the capacity gain. With BF16 weights, decode was slow enough that capacity won. Savings compose only when they relieve the same bottleneck, so find the bottleneck again after every change (Rule 1).

### Step 7 — Read the quality results

The report's quality tables, for the same series:

| config | GSM8K % | GSM8K Δ pp [95% CI] (+won/-lost) | retrieval % | retrieval Δ pp [95% CI] (+won/-lost) |
|---|---|---|---|---|
| bf16 | 93.0 | baseline | 96.7 | baseline |
| w4a16 | 92.8 | -0.2 [-2.4, +2.0] (+14/-15) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| w8a8 | 92.6 | -0.4 [-2.2, +1.4] (+9/-11) | 91.7 | -5.0 [-11.7, +0.0] (+0/-3) |
| w4a4 | 92.0 | -1.0 [-3.0, +1.0] (+11/-16) | 76.7 | -20.0 [-30.0, -10.0] (+0/-12) |

| config | GSM8K % | GSM8K Δ pp [95% CI] (+won/-lost) | retrieval % | retrieval Δ pp [95% CI] (+won/-lost) |
|---|---|---|---|---|
| kv-bf16 | 94.2 | baseline | 96.7 | baseline |
| kv-fp8 | 93.0 | -1.2 [-2.8, +0.4] (+5/-11) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| kv-int4 | 92.6 | -1.6 [-3.6, +0.2] (+8/-16) | 93.3 | -3.3 [-8.3, +0.0] (+0/-2) |
| kv-nvfp4 | 93.4 | -0.8 [-2.6, +1.0] (+9/-13) | 50.0 | -46.7 [-60.0, -33.3] (+1/-29) |
| kv-tq4 | 92.8 | -1.4 [-3.2, +0.4] (+8/-15) | 91.7 | -5.0 [-13.3, +1.7] (+1/-4) |

```text
Noise floor, kv-bf16 vs bf16 (same precision, different attention kernel): GSM8K +1.2 [+0.4, +2.2] (+6/-0), retrieval +0.0 [+0.0, +0.0] (+0/-0)
```

Start with the last line. `bf16` and `kv-bf16` run identical BF16 precision through different attention kernels, yet six GSM8K problems flip, all in the same direction. The interval excludes zero although no precision changed. A paired bootstrap interval tells you *which cases differ*, not *why*. Any change in the order of floating-point operations can flip a borderline problem. On this setup, treat a GSM8K difference within about ±1.2 points (6 of 500 problems) as kernel noise.

1. **No GSM8K difference is much larger than that noise.** The largest drop is 1.6 points, for INT4 KV, and every interval includes zero.
2. **Retrieval separates the formats.** W4A16, W8A8, FP8 KV, INT4 KV, and TurboQuant miss two or three more of the 60 prompts than their baselines, almost always by answering in the right format with a wrong code. Sixty cases cannot resolve a drop that small, so those intervals reach from between −8 and −13 at the low end up to 0 or +2. NVFP4 is different. W4A4 loses 12 cases (−20 points). NVFP4 KV loses 29 and gains 1 (net −28, −47 points). Both intervals are far from zero.
3. **The NVFP4 configurations fail in two ways.** I counted the failures from the saved replies (the snippet is in `results-gb10.md`):

   | Config | Wrong of 60 | Wrong codes | Ignored "reply with only the two codes" and ran out of tokens |
   |---|---|---|---|
   | `bf16` | 2 | 2 | 0 |
   | `w4a16`, `kv-fp8`, `kv-int4` | 4 each | 4 | 0 |
   | `w8a8` | 5 | 5 | 0 |
   | `kv-tq4` | 5 | 4 | 1 |
   | `w4a4` | 14 | 9 | 5 |
   | `kv-nvfp4` | 30 | 11 | 19 |

   The second kind starts like `Looking at the provided records, the access codes for the specified units are:` and never reaches the codes within the 32-token answer budget. At 12K tokens of context, NVFP4 damaged instruction following as well as recall. BF16 never ignored the format.
4. **The short benchmark hid both NVFP4 regressions.** On GSM8K, W4A4 and NVFP4 KV are within noise. Without the retrieval task, both would have looked safe to ship. This is why Rule 9 asks for a long-context retrieval test.

Three caveats bound these results:

- **NVFP4 KV ran with vLLM's default scales.** Its startup log warns: `Using nvfp4 data type to store kv cache. ... it may cause accuracy drop without a proper scaling factor`. NVIDIA's result of under 1% loss (Section 6.5) used calibrated scales, on sm_100. This run measures uncalibrated NVFP4 KV on sm_121.
- **W4A4 is one checkpoint.** RedHatAI's NVFP4 model is a post-training quantization. A checkpoint produced with quantization-aware distillation (Section 6.4) may hold up better.
- **GSM8K answers have a 512-token budget.** Fourteen of BF16's 35 misses used the entire budget, and every configuration has 6–15 such cases. They count as wrong, so absolute accuracy is understated. The paired comparison stays fair, because every configuration gets the same budget.

**What the matrix says for this GPU.** If you serve Qwen3-8B on a GB10:

| Your traffic | Choose | Evidence from Steps 6–7 |
|---|---|---|
| One user, short prompts | `w4a16` (AWQ) | 2.96× faster decode; GSM8K within noise; retrieval −2 cases |
| Many users, or long prompts | `w8a8` (FP8) | 1.63× throughput at 32 users, 1.52× prefill; GSM8K within noise; retrieval −3 cases |
| Long sessions that queue | FP8 KV | 1.9× the KV tokens and 1.6× shorter queues; retrieval −2 cases. Prefill is 35–40% slower on the Triton path, which cancels the throughput gain once the weights are 4-bit |
| Not yet | `w4a4`, NVFP4 KV | Fastest under load, but lose 20 and 47 points on 12K-token retrieval |

Before you ship any of them, scale the retrieval task from 60 cases to several hundred. Sixty cases can detect the NVFP4 failures, but not the 2–3-case drops of the others.

### Step 8 — Make your own checkpoint with LLM Compressor

Qwen ships an AWQ checkpoint for Qwen3-8B, but many models have no vendor INT4 release, and a vendor's calibration data may not look like your traffic. [`calibrate.py`](/llm-serving-quantization/gpu-lab/calibrate.py) builds a W4A16 checkpoint with GPTQ in [LLM Compressor](https://github.com/vllm-project/llm-compressor), which writes the compressed-tensors format that vLLM loads.

1. Create a second environment next to the serving one. LLM Compressor pins its own PyTorch and Transformers versions, so keep it separate from vLLM. On the Spark this installed LLM Compressor 0.15.0, PyTorch 2.14.1+cu130, Transformers 5.21.0, and compressed-tensors 0.20.1.

   ```bash
   uv venv --python 3.12 --seed .venv-compress
   source .venv-compress/bin/activate
   uv pip install "llmcompressor==0.15.0" datasets --torch-backend=auto
   ```

2. Read the recipe. The core of `calibrate.py` formats 256 UltraChat conversations with the model's own chat template, so the calibration activations look like serving activations. It then quantizes every linear layer except `lm_head`:

   ```python
   ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
   ds = ds.shuffle(seed=42).select(range(SAMPLES))          # SAMPLES = 256
   ds = ds.map(lambda ex: tokenizer(
       tokenizer.apply_chat_template(ex["messages"], tokenize=False),
       max_length=MAX_TOKENS, truncation=True, add_special_tokens=False),   # MAX_TOKENS = 2048
       remove_columns=ds.column_names)

   recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
   oneshot(model=model, dataset=ds, recipe=recipe,
           max_seq_length=MAX_TOKENS, num_calibration_samples=SAMPLES)
   model.save_pretrained(OUTPUT, save_compressed=True)
   ```

   The 256 conversations hold 293,498 tokens, and 25 of them reach the 2,048-token cap. That is 0.29M calibration rows for layers 4,096 or 12,288 inputs wide, inside the range Section 4.1 recommends.

3. Run it. It took 1,031 seconds (17 minutes) on the Spark. The log, abridged, with timestamps removed:

   ```bash
   python calibrate.py
   ```

   ```text
   IndependentPipeline | INFO - Inferred `SequentialPipeline` for `GPTQModifier`
   compress_module_list | INFO - Quantizing 2 module(s): ['model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.o_proj']
   GPTQ | METRIC - error 12.77
   GPTQ | METRIC - error 6.03
   compress_module_list | INFO - Quantizing 2 module(s): ['model.layers.0.self_attn.k_proj', 'model.layers.0.self_attn.v_proj']
   ...
   compress_module_list | INFO - Quantizing 1 module(s): ['model.layers.35.mlp.down_proj']
   saved models/w4a16-gptq
   ```

   `SequentialPipeline` means LLM Compressor calibrates one decoder layer at a time. It runs the 256 samples through a layer, collects each linear layer's inputs, quantizes that layer with GPTQ, and then passes the *quantized* layer's outputs to the next one. Each layer therefore corrects for the error of the layers before it, and only one layer's activations sit in memory at a time. Each `error` line is GPTQ's reconstruction loss for one module. Compare a module with the same module in neighboring layers, not with modules of a different shape.

4. Check what you built. `models/w4a16-gptq/config.json` records the scheme (excerpt below). The checkpoint loads as 5.68 GiB, against 5.71 GiB for Qwen's AWQ checkpoint:

   ```json
   "weights": {
    "actorder": "static",
    "group_size": 128,
    "num_bits": 4,
    "strategy": "group",
    "symmetric": true,
    "type": "int"
   }
   ```

   It differs from Qwen's AWQ checkpoint in three ways: GPTQ instead of AWQ, symmetric codes with no zero point, and act-order (Lab 5).

5. Serve it like any other configuration, and compare it with the AWQ checkpoint directly:

   ```bash
   python lab.py run w4a16-gptq
   python -c '
   import quality
   for task in ("gsm8k", "retrieval"):
       print(task, quality.paired_delta(task, f"results/w4a16/{task}.jsonl", f"results/w4a16-gptq/{task}.jsonl"))
   '
   ```

   ```text
   gsm8k {'delta_pp': 0.8, 'ci95_pp': (-1.2, 2.8), 'gained': 15, 'lost': 11, 'n': 500}
   retrieval {'delta_pp': 0.0, 'ci95_pp': (-8.3, 8.3), 'gained': 3, 'lost': 3, 'n': 60}
   ```

   The report's speed and quality rows for the two INT4 checkpoints, merged into one table:

   | config | weights GiB | c1 TPOT ms | c32 out tok/s | 8K TTFT ms | GSM8K Δ vs bf16 | retrieval Δ vs bf16 |
   |---|---|---|---|---|---|---|
   | w4a16 | 5.71 | 22.5 | 710 | 2,414 | -0.2 [-2.4, +2.0] (+14/-15) | -3.3 [-8.3, +0.0] (+0/-2) |
   | w4a16-gptq | 5.68 | 22.5 | 701 | 2,395 | +0.6 [-1.2, +2.4] (+12/-9) | -3.3 [-10.0, +3.3] (+1/-3) |

The 17-minute GPTQ checkpoint is indistinguishable from Qwen's AWQ release on these tests. The startup log shows the same kernel (`MarlinLinearKernel for CompressedTensorsWNA16`), single-user decode is identical, and both quality differences sit inside their intervals. For a dense 8B model at 4 bits, the choice between AWQ and GPTQ matters less than the format itself (Step 7) and the calibration data (Section 8, Stage 3).

### Step 9 — Before you ship: a checklist

| Check | Evidence to keep |
|---|---|
| **Identity** | GPU, driver, CUDA, engine version, model and tokenizer revisions, every server flag, the attention backend and linear kernels from the startup log |
| **The kernel you think you are running** | The startup log lines naming the quantization method and kernels, and no "falling back" warnings. A W4A16 checkpoint served through a slow dequantize-then-GEMM path can be slower than BF16 |
| **Load** | Input/output length distributions from real traffic, concurrency or arrival rate, prefix-cache and multimodal-cache policy, warm-up and measurement window |
| **Speed** | TTFT, TPOT, and ITL percentiles at the concurrency you serve, sustained requests/s within your latency targets (`vllm bench serve --request-rate … --goodput ttft:… tpot:…`), KV tokens available, preemptions |
| **Quality** | Paired differences with intervals on each critical task, including long-context retrieval at your longest real context, tool-call or JSON validity if you serve agents, and OCR if you serve images |
| **Rollback** | The BF16 configuration stays deployable, and the quantized one ships behind a canary that compares its outputs with BF16 on live prompts |

## 6. Survey: how serving quantization evolved, 2022–2026

Each wave of research solved the bottleneck the previous wave exposed. The first made large models fit at all. The next made low-bit models fast, first for decode and then for prefill. Then hardware absorbed the formats, several model builders began shipping quantized checkpoints as the release itself, and the frontier moved to the KV cache. Read the conditions in parentheses before trusting a headline number: most speedups are measured against a specific baseline on a specific GPU.

### 6.1 2022–2023: make large models fit

| Work | Problem → idea | Headline result (conditions) | What it means for serving |
|---|---|---|---|
| [LLM.int8()](https://arxiv.org/abs/2208.07339) (Dettmers et al., NeurIPS 2022) | From about 6.7B parameters, a few activation dimensions become huge and break INT8. → Vector-wise INT8, with the outlier dimensions computed in FP16. | No degradation up to 175B at half the memory. Matrix multiplies ran at 0.14–0.86× FP16 speed for hidden sizes ≤4,096, and BLOOM-176B decoded slightly slower than FP16. | Saves memory, not time. It identified the outlier problem every later method addresses. |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) (Xiao, Lin et al., ICML 2023) | Activation outliers block fast W8A8. → Move them into the weights with a per-channel scale. | Up to 1.56× lower latency and about 2× less memory vs FasterTransformer FP16 (OPT, A100, static per-tensor scales). | The INT8 W8A8 template. FP8 has largely replaced it on Hopper and later. |
| [GPTQ](https://arxiv.org/abs/2210.17323) (Frantar et al., ICLR 2023) | One-shot 3–4-bit weights without retraining. → Round column by column and compensate with inverse-Hessian updates (Lab 5). | OPT-175B WikiText-2 perplexity: FP16 8.34, 4-bit 8.37, 3-bit 8.68 (RTN: 10.54). 4.2 GPU-hours. | Still the default W4A16 calibrator. Its batch-1 speedup partly comes from running on fewer GPUs. |
| [AWQ](https://arxiv.org/abs/2306.00978) (Lin, Tang et al., MLSys 2024 Best Paper) | 4-bit weights without backpropagation. → Scale salient channels, found from activation magnitudes, before rounding (Lab 5). | TinyChat ran more than 3× faster than **Hugging Face FP16** on desktop and mobile GPUs. | The most common INT4 checkpoint format. The kernel, not the method, sets the speed. |
| [SpQR](https://arxiv.org/abs/2306.03078), [OWQ](https://arxiv.org/abs/2306.02272) (2023) | Keep outlier weights (SpQR) or columns (OWQ) in high precision. | SpQR: under 1% relative perplexity loss. OWQ: 3.1 bits matched 4-bit GPTQ. | Irregular high-precision paths never reached mainstream kernels. |
| [AutoRound / SignRound](https://arxiv.org/abs/2309.05516) (Cheng et al., Intel, EMNLP 2024 Findings) | Tune rounding offsets and clipping with signed gradient descent, about 200 steps per block. | +6.9 to +33.2 points average zero-shot over baselines at 2 bits. Near-lossless at 4 bits in most cases. | Strongest at 2–3 bits. Available in LLM Compressor since December 2025. |

### 6.2 2024: make low-bit models fast at both ends

| Work | Problem → idea | Headline result (conditions) | What it means for serving |
|---|---|---|---|
| [Marlin](https://arxiv.org/abs/2408.11743) (Frantar, Castro et al., PPoPP 2025; code January 2024) and Machete | Keep W4A16 memory-bound beyond batch 1. → Asynchronous loads, pre-shuffled weights, and pipelined unpacking. | About 3.9× FP16 on an A10 up to batch 16–32, falling to about 1.5× at 128. Up to 2.8× end to end in vLLM at batch 16. | vLLM's W4A16 kernel on Ampere, Ada, and Blackwell. Machete is the Hopper version. |
| [QServe](https://arxiv.org/abs/2405.04532) (Lin, Tang, Yang et al., MLSys 2025) | INT4 unpacking costs 20–90% of runtime at large batch. → W4A8KV4: 4-bit weights, 8-bit activations, 4-bit KV, all with fused kernels. | Max throughput vs the best TensorRT-LLM configuration: Llama-3-8B 1.2× (A100) / 1.4× (L40S); Qwen1.5-72B 2.4× / 3.5×. | The case for W4A8 at cloud batch sizes, now in vLLM for Hopper ([Cohere, 2026](https://cohere.com/blog/vllm-integration-and-quality-recovery-techniques-explained)). |
| [QuaRot](https://arxiv.org/abs/2404.00456) (Ashkboos et al., NeurIPS 2024) | Outliers block 4-bit activations. → Randomized Hadamard rotations (Lab 6). Most fold into the weights; some run online. | LLaMA-2-70B at W4A4KV4 with GPTQ weights: within 0.47 perplexity and 99% of zero-shot accuracy. Up to 3.33× prefill (RTX 3090). | Online rotations cost runtime. W4A4 needs INT4 tensor cores, which datacenter Hopper and Blackwell lack. |
| [SpinQuant](https://arxiv.org/abs/2405.16406) (Liu et al., Meta, ICLR 2025) | Random rotations vary in quality. → Learn the rotations. | W4A4KV4 LLaMA-2-7B within 2.9 points of full precision. Up to 45% smaller gap than QuaRot on LLaMA-3-8B. | Available as a modifier in LLM Compressor. |
| [QuIP#](https://arxiv.org/abs/2402.04396) (Tseng et al., ICML 2024), [AQLM](https://arxiv.org/abs/2401.06118) (ICML 2024), [QTIP](https://arxiv.org/abs/2406.11235) (NeurIPS 2024) | Go below 3 bits. → Vector codebooks: E8 lattices (QuIP#), additive codes (AQLM), trellis codes (QTIP). | QTIP 2-bit Llama-2-7B decoded at 188 tok/s vs FP16 55.9 (RTX 6000 Ada, batch 1). | Batch-1 local inference. ExLlamaV3's EXL3 format is "a streamlined variant of QTIP". |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (December 2024) | Fine-grained FP8: 1×128 activation tiles, 128×128 weight blocks. | Trained and released in FP8. | Block FP8 became the standard W8A8 checkpoint format, including Qwen3-8B-FP8. |

### 6.3 2025–2026: hardware FP4 and format-specific recipes

Blackwell turned W4A4 into a native tensor-core datatype, and research shifted from "can 4-bit activations work?" to "which recipe works for *this* format?"

| Work | Problem → idea | Headline result (conditions) | What it means for serving |
|---|---|---|---|
| [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (NVIDIA, June 2025) and [OCP MX](https://arxiv.org/abs/2310.10537) (2023) | Block-scaled FP4 that tensor cores multiply directly (Section 2.3). | NVFP4 is about 1.8× smaller than FP8. DeepSeek-R1-0528 quantized from FP8 to NVFP4 lost at most 1 point per benchmark. | Compare against block FP8 on the same Blackwell GPU, not against BF16. |
| [MR-GPTQ / QuTLASS](https://arxiv.org/abs/2509.23202) (Egiazarian, Castro et al., ICLR 2026) | NVFP4's 16-value groups cancel classic outlier fixes, and MXFP4's power-of-two scales lose accuracy. → GPTQ with block Hadamard rotation and format-specific scale search. | Up to 3.6× layer-wise and 2.2× end-to-end speedup over FP16 on B200. MXFP4 accuracy approaches NVFP4. | FP4 is not an automatic upgrade over INT4 (compare Lab 3). |
| [Four Over Six](https://arxiv.org/abs/2512.02010) (Cook et al., December 2025, under review) | With a block's maximum mapped to 6, E2M1 has no level between 4 and 6, so values between 67% and 100% of the maximum all round to one of two levels. → Try mapping each block's maximum to 6 and to 4, and keep the result with lower error. | NVFP4 W4A4 RTN on Llama-3-70B, WikiText-2: 4.00 → 3.83 perplexity (BF16: 2.86). | Shipped in vLLM 0.34 as the `nvfp4_4over6` KV dtype. |
| [Transforms survey](https://arxiv.org/abs/2608.25188) (Jokar, August 2026) and [recipe interactions](https://arxiv.org/abs/2611.32873) (Frumkin et al., November 2026) | When do rotations help? | Rotation helps MXFP4 much more than NVFP4, whose E4M3 block scale already absorbs most outliers. MXFP6 activations with MXFP4 weights come close to BF16 (Llama-3.1-8B). | Recipes do not transfer between formats. Re-tune when you change format. |
| [MXCode](https://arxiv.org/abs/2611.00403) (Kolhe et al., October 2026) | Store weights at about 2 bits as MX-native codebooks, then rebuild MXFP4 operands for the tensor cores. | On GB300 with Qwen3-235B: about 50% less load memory than native FP4 at near-native throughput. Quality measured in emulation. | Storage precision and compute precision can differ. |

### 6.4 2025–2026: quantization becomes part of the release

The most important practical change is that several model builders now train for the precision they release. The released precision is then the precision the vendor evaluated, and post-hoc quantization becomes a fallback for those models rather than the default. Others, including Qwen for the checkpoints in Section 5, still release post-training-quantized variants alongside BF16.

| Release | Format | How it was produced |
|---|---|---|
| [Gemma 3 QAT](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/) (April 2025) | INT4 / Q4_0 | About 5,000 quantization-aware training steps. 54% smaller perplexity drop at Q4_0. 27B weights shrink from 54 to 14.1 GB. |
| [gpt-oss](https://arxiv.org/abs/2508.10925) (OpenAI, August 2025) | MXFP4 MoE weights; attention, router, and embeddings unquantized | Post-trained in MXFP4. All published evaluations ran in MXFP4. 120B fits one 80 GB GPU. |
| [Kimi K2 Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking) (Moonshot, November 2025) | INT4 weight-only routed experts, group 32 | Quantization-aware training during post-training. Speed and "lossless" claims are the vendor's own. |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (April 2026) | MXFP4 routed experts; dequantized losslessly to FP8 for compute | MXFP4 quantization-aware training. The report notes that FP4×FP8 has the same peak FLOPs as FP8×FP8 on current GPUs, so the gain is memory and bandwidth. |
| [NVFP4 QAD](https://arxiv.org/abs/2601.20088) (NVIDIA, January 2026) | NVFP4 W4A4 | Quantization-aware *distillation* from the BF16 model. In a Model Optimizer case study on Qwen3.6-35B-A3B, it closed an IFBench gap from 2.6 to 0.3 points in about 735 GB200 GPU-hours, but recovered only about 40% of the MMMU-Pro gap. On 4×GB200, the W4A4 model served 1.12–1.30× BF16 throughput at concurrency 32–128 and **0.87×** at concurrency 1. |

That last row breaks Section 3's byte model at concurrency 1, where 4-bit weights should help most. A likely cause is kernel efficiency at small batch. In Step 6's profile on the Spark, the NVFP4 GEMM streamed weights at 80% of the bandwidth Marlin reached at one row, while quantizing the activations cost about 2% of the step. It is a case for Rule 2: when a measurement misses the byte prediction, find the kernel responsible.

### 6.5 The KV cache: from algorithms to serving reality

KV-cache work went through three stages. Algorithms came first (2024–2025). In 2026, engine teams measured those algorithms inside real servers. Kernel work then followed to recover what the measurements lost.

**Algorithms (2024–2025)**

| Work | Idea | Headline result (conditions) |
|---|---|---|
| [KIVI](https://arxiv.org/abs/2402.02750) (Liu et al., ICML 2024) | 2-bit KV: per-channel keys, per-token values, recent 128 tokens kept in FP16 (Lab 7). | 2.6× less peak memory and up to 4× batch on Llama-2-7B (A100, vs FP16, Hugging Face-based code). |
| [KVQuant](https://arxiv.org/abs/2401.18079) (Hooper et al., NeurIPS 2024) | Pre-RoPE per-channel keys, non-uniform levels, sparse outliers. | Under 0.1 perplexity loss at 3 bits. LLaMA-7B with a 1M-token context on one A100-80GB. |
| [QJL](https://arxiv.org/abs/2406.03482) (AAAI 2025), [PolarQuant](https://arxiv.org/abs/2502.02617) (2025) | Random projections and rotations that remove per-block scale constants. | QJL: 3-bit KV, more than 5× smaller. |
| [TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh, Daliri, Hadian, Mirrokni; April 2025; ICLR 2026) | Random rotation, then per-coordinate Lloyd-Max quantizers. An optional 1-bit QJL residual makes inner products unbiased. | Matches the full cache on LongBench at 3.5 bits per channel (Llama-3.1-8B-Instruct: 50.06 vs 50.06). Reports no decode-speed measurement. |

Google's [March 2026 blog post](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) on TurboQuant reported at least 6× KV memory reduction on needle-in-a-haystack tests. Its "up to 8×" speedup times one operation, the attention-logit computation with 4-bit keys, against a 32-bit key baseline on H100. Neither is a serving measurement.

**Serving reality (2026)**

| Study | Setup | What it found |
|---|---|---|
| [The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm.ai/blog/2026-04-22-fp8-kvcache) (vLLM, April 2026) | Llama-3.1-8B on one H100, concurrency 8, about 20K input and 2K output tokens | FP8 KV gave **+14.9%** output throughput (450.3 → 517.5 tok/s). It loses below about 7K tokens of context. A 128K needle test had fallen from 91% to 13% because FP8 tensor cores do not accumulate at full FP32 precision; two-level accumulation, which promotes partial sums to FP32, restored 89%. All tests used uncalibrated scales (1.0). |
| [vLLM TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant) (May 2026) | vLLM 0.20.2 on H100; Llama-3.3-70B, Qwen3-30B-A3B, MiniMax-M2.7 | **Every TurboQuant preset had lower throughput than BF16** (66–75% for Llama-70B), because the implementation dequantizes to BF16 for attention. The 4-bit preset kept about 96% of reasoning accuracy and gave up to 3.4× capacity. The 3-bit presets lost about 20 points on Qwen3-30B-Thinking. The recommendation was FP8. |
| [SAW-INT4](https://arxiv.org/abs/2604.19157) (Jia et al., April 2026) | SGLang on 2×H100, Qwen3-8B, 32 concurrent 8K/1K requests | Naive token-wise INT4 scored **0** on reasoning. Fusing a 128-wide block Hadamard rotation into the cache write restored it to within 0.87 points of BF16 at +15% throughput. There was no FP8 baseline. |
| [UltraQuant](https://arxiv.org/abs/2606.20474) (AMD, EMNLP 2026 Industry Track) and AMD's [LMCache offload study](https://rocm.blogs.amd.com/software-tools-optimization/4bit-KV-LMcache/README.html) | Rotated FP4 KV on MI355X, replaying coding-agent traces | 2.7–4.4× more SLO-compliant requests than BF16 on agentic traces. The gain comes from cache residency and prefix hits, and it fades when the working set fits in HBM. |
| [NVIDIA NVFP4 KV](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) (December 2025) | Blackwell, Qwen3-Coder-480B | Under 1% accuracy loss, up to 3× better time to first token and +20% cache-hit rate vs FP8. NVFP4 is dequantized to FP8 before the attention math. |

**Why 4-bit KV can be slower than FP8 KV on Hopper.** FP8 K and V go straight from memory into FP8 tensor cores. A 4-bit value has to be unpacked, scaled, converted, and laid out by ordinary instructions first. The [Hopper 4-bit KV paper](https://arxiv.org/abs/2611.30027) estimates that an H200 can issue only about 7 instructions per byte while streaming at full bandwidth, which is about 3.5 per 4-bit value. Measured kernels exceed that budget. FlashInfer's NVFP4 path spent 14.7 instructions per byte and reached 19% of bandwidth. A Triton path spent 42.3 and reached 8%. When a kernel is instruction-bound, halving the bytes buys nothing. 4-bit KV wins when three conditions hold:

1. **The kernel hides the unpacking.** It either overlaps unpacking with loads or folds the scales into the query or the output. Native FP4 tensor cores make this easy. On Hopper it takes a purpose-built kernel, as the next table shows.
2. **KV reads dominate the step.** That means large batches and long contexts.
3. **Capacity is the binding constraint.** More resident tokens mean fewer preemptions and more prefix-cache hits.

**Kernels (late 2026)**

| Work | Result (conditions) | Caveat |
|---|---|---|
| [FOSCAR](https://arxiv.org/abs/2611.09722) (Zhuang et al., November 2026) | Moves affine scale and offset terms to the other operand or the output. INT4 KV attention **1.71×** faster than TensorRT-LLM FP8 on H100 (geometric mean). | On B200 it is **1.00×** vs TensorRT-LLM NVFP4: native FP4 cancels the INT4 advantage. |
| [Fast 4-bit KV on Hopper](https://arxiv.org/abs/2611.30027) (Zhang, November 2026) | TMA producer warp feeding register-resident operands. The accuracy recipe removes the key mean, rotates keys, keeps 4 sink tokens and layer 0 in BF16. H200, vLLM 0.33.0, Llama-3.1-8B: decode steps 1.12–1.64× faster than FlashInfer FP8 at batch 8–128 and 8K–64K context, with 1.63× more cached tokens. | Batch 1 is at parity. Prefill is about 7% slower. At 120K tokens on multi-key retrieval, BF16 scored 44%, 4-bit 29%, and vLLM's FP8 31%, so FP8 also lost 13 points. The v2 revision states that the sustained request-rate gain is not established. |
| [NVFP4-MLA](https://arxiv.org/abs/2611.18972) (Ni et al., November 2026) | FP4 latent cache for MLA models with residuals on sensitive channels. DeepSeek-R1 cache 3.20× smaller than BF16 at accuracy equal to FP8 MLA. | Kernel speedups (up to 2.82× vs FP8 MLA) and serving results are on NVIDIA Rubin in TensorRT-LLM. |

### 6.6 Multimodal models

| Work | Idea | Headline result (conditions) |
|---|---|---|
| [Q-VLM](https://arxiv.org/abs/2410.08119) (Wang et al., NeurIPS 2024) | Group dependent layers by activation entropy for joint calibration, including the vision encoder. | W4A4 on LLaVA-v1.3: 2.78× memory compression and 1.44× generation speed on the 13B model. The hardware and kernel behind the speedup are not stated. |
| [MBQ](https://arxiv.org/abs/2412.19509) (Li et al., CVPR 2025) | Weight the calibration loss by each modality's sensitivity. Text tokens' gradients are more than 10× larger than vision tokens'. | Up to +4.4 points (W3A16) and +11.6 (W4A8) over prior PTQ, at 7B–72B. A fused W3A16 kernel gave 1.4× faster decode on an RTX 4090. |
| [MQuant](https://arxiv.org/abs/2502.00425) (Yu et al., ACM MM 2025) | Separate static activation scales per modality, because visual and text ranges differ by 40×. | W4A8 within 1% on five VLMs, with the encoder, projector, and decoder all quantized. |
| [LUQ](https://arxiv.org/abs/2509.23729) (Bhatnagar et al., TMLR 2026) | Ultra-low bits only on low-entropy decoder layers. | 2.5–2.75 average bits on LLaVA-1.5-7B and Qwen2.5-VL-7B. Some benchmarks drop sharply (−25.9% MME-Cognition vs 4-bit). |
| [CalibQuant](https://arxiv.org/abs/2502.14882), [VidKV](https://arxiv.org/abs/2503.16257) (2025) | 1–2-bit KV for image and video tokens. | 2-bit video KV matches FP16 on the tested tasks. CalibQuant's "10×" throughput comes from fitting a larger batch. |
| [Das et al.](https://arxiv.org/abs/2601.15287) (January 2026) | Sweep precision separately over vision encoder, connector, and LLM. | The ViT and the LLM have comparable importance. In LLaVA the ViT holds about 4% of the parameters but 20–30% of the quantization sensitivity. Simulated quantization; no latency measured. |
| [VEQ](https://proceedings.mlr.press/v306/qin26d.html) (Qin et al., ICML 2026) | MoE VLMs: weight calibration by expert activation frequency and modality affinity. | +2–3 points over AWQ, GPTQ, and MBQ at W3A16 on Kimi-VL and Qwen3-VL-30B-A3B, though still well below BF16. Some experts received zero calibration tokens. |
| [RRQ](https://arxiv.org/abs/2611.32096) (Kang et al., November 2026) | Local Hadamard rotations plus group quantization and fused kernels. | W4A4 keeps over 96% of full-precision performance on 8B VLMs. The unfused version ran 3.2× slower than BF16. |
| [Qwen2-Audio case study](https://arxiv.org/abs/2609.26823) (Geng et al., September 2026) | Do translation scores certify an audio model? | No: BLEU was unchanged while a waveform-dependent emotion task lost 3.7 points at 6 average bits. |

### 6.7 Open problems

1. **No single precision wins across the load curve.** In NVIDIA's QAD case study, a W4A4 MoE model was slower than BF16 at concurrency 1 and faster at 32 or more (Section 6.4). Engines do not yet switch precision with load.
2. **KV accuracy inside the engine.** At 120K tokens, both FP8 and 4-bit KV lose 13–15 points in vLLM, more than offline simulations predict. The cause is still open: query quantization, accumulation, or scales.
3. **Sustained gains, not bursts.** Many KV results are 10-minute bursts from an empty cache. SLO-compliant throughput on real traces with shared prefixes is rarely reported.
4. **Composition.** Quantized KV caches are often unsupported together with disaggregated prefill/decode, hierarchical or offloaded caches, and speculative decoding.
5. **Evaluation blind spots.** Losses concentrate in instruction following, long-context retrieval, OCR, and modality-specific tasks, which standard suites under-sample.
6. **Format lock-in.** MXFP4, NVFP4, and INT4-group-32 each need different kernels and recipes. Converting between them is a new accuracy experiment.

## 7. Engines, toolkits, and checkpoints

### 7.1 Serving engines (versions as of December 2, 2026)

| Engine | Weight formats | KV-cache dtypes | Best for |
|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) 0.34.0 | AWQ, GPTQ, compressed-tensors (W4A16, W8A8 INT8/FP8, W4A8, NVFP4, MXFP4, MXFP8), block FP8, ModelOpt FP8/NVFP4, gpt-oss MXFP4 | `fp8`, `fp8_per_token_head`, `int8_per_token_head`, `int4_per_token_head`, `nvfp4`, `nvfp4_4over6`, `turboquant_*`, `ultraquant_4bit`, MLA-specific FP8/NVFP4 | The broadest open-model serving on NVIDIA, AMD, Intel, TPU, and CPU |
| [SGLang](https://github.com/sgl-project/sglang) 1.0.0 | FP8, W8A8 INT8/FP8, AWQ/GPTQ (Marlin), compressed-tensors, ModelOpt FP8/FP4, MXFP4, MXFP8, GGUF | `fp8_e4m3`, `fp8_e5m2`, `mxfp8`, `nvfp4`, `fp4_mx_block16` (per-tensor scales only) | Agentic and prefix-heavy traffic, RL rollouts, large MoE. Runs on NVIDIA, AMD, Ascend, Intel, TPU, and more |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) 1.3.0 | NVFP4, MXFP4, FP8 (per-tensor, block, rowwise), W4A16/W4A8 AWQ and GPTQ | `fp8`; `nvfp4` on sm_100/103 | Peak performance on NVIDIA-only fleets |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF K-quants and I-quants (1–8 bits), plus MXFP4, NVFP4, FP8 | `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, … | Local, CPU, and hybrid CPU–GPU inference |
| [MLX-LM](https://github.com/ml-explore/mlx-lm) 0.32.2 | Affine 1–8 bits, MXFP4, NVFP4, MXFP8 | `--kv-bits` affine quantization | Apple Silicon |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 1.6.9 | EXL3 (QTIP-based, fractional bits per weight) | 2–8 bits | Best quality per byte on consumer NVIDIA GPUs |

vLLM's KV-cache dtypes are tied to attention backends. FlashAttention takes only FP8. FlashInfer adds `nvfp4`, native on sm_100, with a slower path on other GPUs. The `*_per_token_head` dtypes need the Triton backend. The [quantized KV docs page](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) documents only FP8, so `vllm serve --help=all` and the source are the reference for the rest.

### 7.2 Quantization toolkits

- **[LLM Compressor](https://github.com/vllm-project/llm-compressor) 0.15.** The default for vLLM. Exports compressed-tensors checkpoints. Supports W4A16, W8A8 INT8 and FP8, NVFP4, MXFP4, and MXFP8. Algorithms include GPTQ, AWQ, SmoothQuant, AutoRound, and SpinQuant/QuIP rotations. Also covers FP8 and NVFP4 KV.
- **[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) 0.48.** NVFP4 and FP8 PTQ, QAT, and QAD. Exports to TensorRT-LLM, vLLM, and SGLang.
- **[AutoRound](https://github.com/intel/auto-round) 0.17.** Best for 2–4-bit weight-only. Exports to LLM Compressor, GPTQ, AWQ, and GGUF formats.
- **[GPTQModel](https://github.com/ModelCloud/GPTQModel) 7.14.** GPTQ and AWQ production, plus W4A8 and EXL3 packaging.
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) 0.50.** NF4 and LLM.int8() for QLoRA and quick experiments. It is not a serving-throughput path.
- **[torchao](https://github.com/pytorch/ao) 0.18.** PyTorch-native INT4/FP8 and QAT. Its README says new feature work is being minimized, and vLLM has deprecated its integration.

### 7.3 Start from a published checkpoint

Before you calibrate anything, check whether the model's publisher already ships the precision you want. A vendor checkpoint usually comes with the vendor's own evaluation.

| Checkpoint | Format | Produced by |
|---|---|---|
| `Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-8B-FP8` | INT4 group 128 with zero point; block FP8 | Post-training quantization |
| `Qwen/Qwen3-VL-*-FP8` | Block FP8 decoder, BF16 vision tower | Post-training quantization |
| `openai/gpt-oss-120b`, `-20b` | MXFP4 MoE weights | Post-training in MXFP4 |
| `deepseek-ai/DeepSeek-V3`, `-R1` | Block FP8 | Trained in FP8 |
| [NVIDIA model collection](https://huggingface.co/collections/nvidia/inference-optimized-checkpoints-with-model-optimizer) | NVFP4 and FP8, often with FP8 KV | Mostly PTQ, some QAD |
| [RedHatAI collection](https://huggingface.co/RedHatAI) | compressed-tensors FP8, INT4, NVFP4, MXFP4 | PTQ with LLM Compressor, with published recovery numbers |

## 8. A study plan

Work through the stages in order. Each one pairs reading with a lab and an exercise that tests whether you can apply it.

| Stage | Read | Run | Exercise |
|---|---|---|---|
| **1. Numbers** | [Number Formats for Deep Learning](/blogs/numerics/); MIT 6.5940 Lecture 5, [Linear Quantization section](https://www.youtube.com/watch?v=Qg_3N8pdK9s&t=2937s) (embedded in Section 2); [Efficient ML quantization lectures](https://ollie.academy/curated/efficient-ml-2026/quantization) ([part II](https://ollie.academy/curated/efficient-ml-2026/quantization-ptq-qat)); the [NVFP4 introduction](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | CPU labs 1–3 | Add an MXFP4 variant that rounds the scale *up* instead of down, so nothing clips. Compare its SQNR with Lab 3's. |
| **2. The serving cost model** | [Marlin](https://arxiv.org/abs/2408.11743) §2–3; this guide's Section 3 | CPU lab 4, GPU `probe.py` | Using your GPU's datasheet, predict the batch size at which W4A16 stops helping. Then find it with `vllm bench serve`. |
| **3. Weights** | [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978) | CPU lab 5, GPU Step 8 | Calibrate the same GPTQ recipe on two different datasets and compare the held-out accuracy of each checkpoint. |
| **4. Activations** | [LLM.int8()](https://arxiv.org/abs/2208.07339), [SmoothQuant](https://arxiv.org/abs/2211.10438), [QuaRot](https://arxiv.org/abs/2404.00456) | CPU lab 6 | Make the outliers vary by token instead of by channel, and explain which fix stops working. |
| **5. KV cache** | [KIVI](https://arxiv.org/abs/2402.02750), [vLLM FP8 KV blog](https://vllm.ai/blog/2026-04-22-fp8-kvcache), [vLLM TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant) | CPU lab 7, GPU KV series | Rerun the GPU lab's retrieval test at 4K and 30K tokens, and plot accuracy against context length for each KV dtype. For 30K, raise `--max-model-len` and `KV_BUDGET_BYTES` in `lab.py`, and `records` in `quality.retrieval_cases`. |
| **6. Frontier** | [MR-GPTQ](https://arxiv.org/abs/2509.23202), [FOSCAR](https://arxiv.org/abs/2611.09722), [Fast 4-bit KV on Hopper](https://arxiv.org/abs/2611.30027), [NVFP4 QAD](https://arxiv.org/abs/2601.20088) | — | Pick one paper's headline number. Identify its baseline, hardware, and workload, then reproduce one row on your hardware. |

## 9. The rules in one place, and a self-check

The guide reduces to ten rules. They hold for the GPUs and engines current in late 2026.

1. **Find the bottleneck before you pick a format.** Low-concurrency decode is bound by weight bandwidth, prefill by tensor-core FLOPs, and long or highly concurrent sessions by KV-cache bytes and capacity (Section 3).
2. **Predict, then measure.** Bytes over bandwidth predicts decode, and FLOPs over peak predicts prefill. If a measurement misses the prediction by more than about 20%, find the kernel or fallback responsible before believing either number. On the Spark, a profile traced a 34% miss to FP8 and NVFP4 GEMMs running at 80% of bandwidth (Section 5, Step 6).
3. **Weight-only quantization saves bytes, not FLOPs.** W4A16 speeds up decode and can slow down prefill. Faster prefill needs FP8 or FP4 activations, and the FP4 rate needs FP4 on both operands (Sections 2.3 and 3.1).
4. **Weight savings are fixed; KV savings grow with every token.** Reach for KV quantization when capacity, preemption, or long-context decode is the limit (Section 3.2).
5. **Calibrate on enough data that looks like production, and judge error at the output.** GPTQ overfits small calibration sets. Weight error alone misleads (Sections 2.1 and 4.1).
6. **Activations need an outlier strategy.** Use per-token scales or smoothing for 8 bits. For 4 bits, use rotations or small hardware blocks (Section 4.2).
7. **Quantize keys per channel or rotate them, and quantize values per token.** FP8 is the safe KV default up to the context length you have tested. Use 4-bit KV only when the kernel hides the unpacking and capacity matters (Sections 4.3 and 6.5).
8. **Keep the sensitive parts in high precision by default:** embeddings, `lm_head`, MoE routers, and vision encoders. Evaluate VLMs on OCR and documents first (Section 4.4).
9. **Change one thing at a time, and compare case by case.** Report paired differences with intervals and with the number of cases won and lost, next to an A/A noise floor. Always include a long-context retrieval test: on the Spark, GSM8K hid NVFP4 losses of 20 and 47 points on 12K-token retrieval (Section 5, Step 7).
10. **Prefer the vendor's quantized release,** especially one trained or distilled for its format. The vendor evaluated it in that format, which your post-hoc conversion has not been (Section 6.4).

### Self-check

| Question | Answer |
|---|---|
| Your 8B model serves one user at a time with short prompts. Which change helps most: FP8 KV or W4A16 weights? | W4A16. Weight bytes dominate each decode step and KV bytes are negligible (Lab 4: 62.4 → 20.2 ms vs 62.4 → 62.2 ms). |
| Why does a W4A16 checkpoint not make prefill faster? | Prefill is compute-bound, and W4A16 still multiplies in BF16. Unpacking the INT4 weights is extra work on top. |
| Why is a "4-bit" checkpoint 4× smaller than BF16 in theory but only 2.5–3× smaller in practice? | Group scales and zero points add 0.125–0.5 bits per weight. The embeddings and `lm_head` usually stay at 16 bits. |
| GPTQ's calibration error is much lower than its held-out error. What went wrong? | Too few calibration rows for the layer width, or data that does not resemble production. Add rows, or use a method with fewer fitted parameters (Lab 5). |
| Why do keys and values get quantized along different axes? | Keys have persistent large channels that per-channel scales isolate. Values have occasional large tokens that per-token scales isolate (Lab 7). |
| On an H100, your 4-bit KV path is slower than FP8 KV. Is that a bug? | Not necessarily. Hopper has no FP4 tensor cores, so a 4-bit kernel must unpack and scale with ordinary instructions, and many kernels run out of instruction budget before they run out of bandwidth (Section 6.5). |
| A paper reports "8× faster attention" for a 4-bit KV method. What do you check? | The baseline (32-bit? FP16? FP8?), the operation timed (one kernel, the whole attention, or the server), the batch and context, and the GPU. |
| Two "4-bit" checkpoints of the same model both match BF16 on GSM8K. Are they interchangeable? | No. Check their formats, kernels, and long-context quality. On the Spark, AWQ W4A16 was fastest for one user, NVFP4 W4A4 for 32 users, and NVFP4 W4A4 lost 20 points on 12K-token retrieval (Section 5). |
| Your quantized VLM matches BF16 on a general VQA benchmark. What do you test next? | OCR, chart, and document tasks with exact-match scoring, and a text-only control, because those degrade first (Section 4.4). |
