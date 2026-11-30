---
title: "Number Formats for Deep Learning: From FP32 to FP4"
date: 2025-11-24
tags: ["numerics", "floating-point", "deep-learning"]
author: "Ryan H."
description: "How floating-point numbers are encoded, from FP32's sign, exponent, and mantissa through subnormals and special values, to TF32, FP16, BF16, FP8, and block-scaled MXFP8/NVFP4, with a side-by-side table of range and precision."
summary: "How FP32 encodes numbers, and what TF32, FP16, BF16, FP8, MXFP8, and NVFP4 each give up to fit in fewer bits."
---

Every format below answers the same question: you have $N$ bits, so how do you spend them? Spend them on the **exponent** and you can represent very large and very small numbers (range). Spend them on the **mantissa** and the numbers you can represent sit closer together (precision). FP32 is the reference point. Every lower-precision format used in deep learning (TF32, FP16, BF16, FP8, FP4) is a different way of shrinking it, and each one exists because the previous one broke on some real workload.

This post starts with how FP32 is encoded, including the corner cases (subnormals, infinities, NaNs) that the smaller formats handle differently. Then it walks down the bit widths one format at a time and ends with a table you can use to compare them.

## How a floating-point number is encoded

### Sign, exponent, mantissa (the ExMy scheme)

An IEEE 754 floating-point number has three fields. We name a format by its field widths: **E**x**M**y means $x$ exponent bits and $y$ mantissa bits, plus one sign bit. FP32 is E8M23.

- **Sign:** 1 bit (0 is positive, 1 is negative).
- **Exponent:** $E$ bits that select a power of 2. The field is stored *biased*, as an unsigned integer. The actual exponent is the stored value minus the bias, with $\text{bias} = 2^{E-1} - 1$. Biasing lets hardware compare two floats as if they were integers.
- **Mantissa** (also called the fraction): $M$ bits that weight $2^{-1}, 2^{-2}, \dots, 2^{-M}$. For normal numbers there is an *implied* leading 1 before the binary point, so you get $M+1$ bits of precision while storing only $M$.

For a normal number, the value is:

$$
(-1)^{\text{sign}} \times (1.\text{mantissa})_2 \times 2^{\text{exponent} - \text{bias}}
$$

**Worked example (FP32, E8M23).** FP32 has an 8-bit exponent, so the bias is $2^{8-1} - 1 = 127$. Decode the bit pattern $0.10000001.10100000000000000000000_2$ (hex `0x40D00000`):

- Sign $0$ → positive.
- Exponent $10000001_2 = 129$ → actual exponent $129 - 127 = 2$.
- Mantissa $10100000000000000000000_2$ → with the implied 1, $1.101_2 = 1 + 2^{-1} + 2^{-3} = 1.625$.
- Value: $2^2 \times 1.625 = 6.5$.

You can check this in Python: `struct.pack('>f', 6.5).hex()` returns `'40d00000'`.

The exponent field has two reserved values. All 0s means zero or a subnormal, and all 1s means infinity or NaN; both get their own subsections below. Every stored value in between encodes a normal number. For FP32's 8-bit exponent, stored values 1 to 254 give actual exponents $-126$ to $127$. For a 5-bit exponent such as FP16's (bias 15), stored values 1 to 30 give $-14$ to $15$.

### Floating point samples the number line exponentially

A format with $N$ bits can only represent $2^N$ distinct values, so every format is a set of *samples* of the real line. The question is where it puts them. Integers space their samples evenly. Floating point spaces them so that the *relative* gap between neighbors stays roughly constant.

{{< figure src="/fp-sampling.png" caption="Integer sampling (top) puts samples at equal spacing. Floating-point sampling (bottom) puts the same number of samples between every pair of adjacent powers of 2, so samples crowd near zero and spread out as magnitude grows. Source: [1]." >}}

The two fields split the job:

- **The exponent bits decide which powers of 2 are covered.** This is the *dynamic range*. FP32's normal numbers cover the powers of 2 from $2^{-126}$ to $2^{127}$. Subnormals extend this down to $2^{-149}$, as the next section shows.
- **The mantissa bits decide how many samples fall between two adjacent powers of 2.** This is the *precision*. E8M23 has $2^{23} \approx 8.4$ million samples in every interval $[2^e, 2^{e+1})$.

So FP32 has exactly as many samples between 0.25 and 0.5 as between 128 and 256. In the first interval neighbors are $2^{-25}$ apart, and in the second they are $2^{-16}$ apart. In general, the gap between neighbors in $[2^e, 2^{e+1})$ is $2^{e-M}$. Rounding to the nearest sample therefore has a *relative* error of at most $2^{-(M+1)}$, no matter how large or small the number is. This is why we compare precision across formats by $\varepsilon = 2^{-M}$, the gap just above 1.0.

### Subnormals: filling the gap above zero

With only normal numbers there is a hole around zero. The smallest positive FP32 normal is $2^{-126}$, and the next value down would be 0. Subnormals (also called denormals) use the otherwise-wasted encodings where the exponent field is all 0s to fill that hole.

When the exponent field is all 0s, two rules change:

1. The exponent is frozen at the minimum normal exponent, $1 - \text{bias}$. That is $-126$ for FP32 (and $-14$ for FP16).
2. There is **no** implied leading 1; the mantissa is read as $0.\text{mantissa}$.

For example, in FP32 (hex `0x00500000`):

$$
0.00000000.10100000000000000000000_2 = 2^{-126} \times 0.101_2 = 2^{-126} \times (2^{-1} + 2^{-3}) = 2^{-126} \times 0.625 \approx 7.3 \times 10^{-39}
$$

Zero itself is the subnormal with an all-zero mantissa: $0.00000000.00000000000000000000000_2$.

Subnormals extend the dynamic range down by $M$ extra powers of 2, but each step down costs one bit of precision. Every leading 0 in the mantissa moves the value to a lower power of 2 and leaves one fewer bit after the leading 1 to sample that interval:

- $0.00000000.1xxxxxxxxxxxxxxxxxxxxxx_2$ lies in the $2^{-127}$ interval and has 22 bits of precision.
- $0.00000000.001xxxxxxxxxxxxxxxxxxxx_2$ lies in the $2^{-129}$ interval and has 20 bits of precision.
- $0.00000000.00000000000000000000001_2 = 2^{-149} \approx 1.4 \times 10^{-45}$ is the smallest positive FP32 value and has no precision left.

### Special values: zeros, infinities, and NaN

The all-1s exponent is reserved for values that are not ordinary numbers:

- **Zeros (2 encodings):** exponent and mantissa all 0s, with either sign. $+0$ and $-0$ compare equal, but they behave differently in operations such as $1/x$.
- **Infinities (2 encodings):** exponent all 1s, mantissa all 0s. These are the result of overflow, e.g. $x/0$ for $x \neq 0$, or a sum that exceeds the largest normal.
- **NaNs ($2^{M+1} - 2$ encodings):** exponent all 1s, mantissa with at least one 1 bit. These are produced by invalid operations such as $\sqrt{-1}$, $\infty - \infty$, or $0 \times \infty$. Any arithmetic involving a NaN returns NaN, which is why one bad value can spread through a training run.

Figure 2 puts all of this together for FP32.

{{< figure src="/fp32-format-summary.png" caption="The complete FP32 (E8M23) encoding. Stored exponent 0 encodes ±0 and subnormals; 1 to 254 encode normal numbers; 255 encodes ±∞ and NaN. Positive values run from the smallest subnormal $2^{-149}$, through the smallest normal $2^{-126}$, up to the largest normal $(2 - 2^{-23}) \times 2^{127} \approx 3.4 \times 10^{38}$." >}}

Note the cost: 2 of the 256 exponent values (almost 1% of all encodings) go to special cases. At 32 bits nobody notices. At 8 bits, giving up a whole exponent value is expensive, and that is exactly where the FP8 formats break from IEEE.

With the FP32 encoding in place, we can start removing bits.

## Shrinking the format: TF32, FP16, and BF16

### TF32: FP32's range with FP16's precision, inside the tensor core

TF32 (TensorFloat-32), introduced with NVIDIA's Ampere A100, is an unusual format because it is *not* a storage format. Tensors stay in FP32 in memory and registers. When a tensor core runs a TF32 matrix multiply, it reads FP32 inputs, keeps the sign, all 8 exponent bits, and only the top 10 of the 23 mantissa bits (E8M10, 19 bits in total), multiplies, and accumulates the result in full FP32.

The design choice is to keep FP32's exponent (so nothing that fits in FP32 overflows or underflows) and cut the mantissa to FP16's 10 bits (so the multiplier is far smaller and faster). Deep learning matmuls tolerate 10 bits of mantissa in the inputs, especially when accumulation stays in FP32. In exchange, NVIDIA's A100 datasheet lists 156 TFLOPS for TF32 tensor-core math versus 19.5 TFLOPS for plain FP32.

Because the switch is silent (your code still says `float32`), frameworks gate it behind a flag. In PyTorch, `torch.set_float32_matmul_precision("high")` lets FP32 matmuls use TF32.

TF32 cuts compute cost but not memory or bandwidth: every value still takes 32 bits. To halve those too, the format itself has to be 16 bits wide.

### FP16: half the bits, and a range problem

IEEE FP16 (half precision, E5M10) keeps the same 10-bit mantissa as TF32 but has only 5 exponent bits. Its precision is fine for most deep learning tensors. Its range is the problem:

- The largest normal value is $65504$. Activations or loss values beyond that overflow to $\infty$.
- The smallest normal value is $2^{-14} \approx 6.1 \times 10^{-5}$, and the smallest subnormal is $2^{-24} \approx 6.0 \times 10^{-8}$. Many gradient values in deep networks are smaller than that and flush to 0.

The second problem is the more serious one. Mixed-precision training in FP16 [3] works around it with **loss scaling**: multiply the loss by a large factor $S$ before the backward pass, so every gradient is scaled by $S$ too and shifts up into FP16's representable range, then divide by $S$ before the optimizer step. Dynamic loss scaling grows $S$ while no overflow occurs and backs it off (skipping that step) when a gradient becomes inf or NaN. It works, but it is one more hyperparameter and failure mode in every training run.

### BF16: why Google traded precision for range

BF16 (Brain Float 16) was designed at Google Brain for TPUs and solves FP16's problem by moving the 16 bits around: **8 exponent bits and 7 mantissa bits (E8M7).**

{{< figure src="/bf16-format.png" caption="FP32, FP16, and BF16 side by side. BF16 keeps FP32's 8-bit exponent and gives up mantissa bits; FP16 keeps more mantissa bits and gives up exponent bits. Exponent width sets range; fraction width sets precision. Source: [2]." >}}

The design has three consequences, and they are the reasons BF16 replaced FP16 as the default for training:

1. **Same range as FP32.** BF16 has the same 8-bit exponent and the same bias (127), so its normal range is the same: $2^{-126}$ to about $2^{128}$, or roughly $1.2 \times 10^{-38}$ to $3.4 \times 10^{38}$. Gradients that underflow FP16 are representable in BF16, so **loss scaling is unnecessary**.
2. **Trivial conversion.** BF16 is exactly the top 16 bits of an FP32 number. Converting FP32 → BF16 means rounding off the low 16 mantissa bits; converting back means appending 16 zero bits. There is no exponent re-biasing and no overflow check.
3. **Cheaper hardware.** Multiplier area grows roughly with the square of the mantissa width, so an 8-bit (7 + implied 1) multiplier is much smaller than FP16's 11-bit one.

The price is precision. With $\varepsilon = 2^{-7} \approx 0.0078$, BF16 resolves only about 2–3 decimal digits, versus about 3.3 for FP16. Neural network training turned out to tolerate that far better than it tolerates overflow and underflow. This is also why master weights and optimizer states usually stay in FP32: a weight update much smaller than the weight would be rounded away in BF16 (an effect called swamping, covered later).

The lesson of BF16 is that, for deep learning, **range matters more than precision**. FP8 takes that lesson further.

## Going below 16 bits: FP8, MXFP8, and NVFP4

### FP8: two formats for two jobs

At 8 bits there is no single split of exponent and mantissa that works for every tensor. The FP8 specification proposed by NVIDIA, Arm, and Intel [4], and implemented in tensor cores from Hopper (H100) onward, defines two:

- **E4M3** (4 exponent bits, 3 mantissa bits, bias 7) for weights and activations in the forward pass, which need more precision.
- **E5M2** (5 exponent bits, 2 mantissa bits, bias 15) for gradients in the backward pass, which need more range.

{{< figure src="/fp8-format.png" caption="FP8's two variants next to FP32 and FP16. E4M3 has no infinity and uses only S.1111.111₂ for NaN, which raises its maximum to 448. E5M2 keeps IEEE-style infinities and NaNs, with a maximum of 57344. Source: [2]." >}}

E5M2 is a straightforward shrink of FP16: same exponent, same special values, 2 mantissa bits. E4M3 breaks from IEEE to win back range. Under IEEE rules, stored exponent 15 (all 1s) would be reserved, the largest normal exponent would be $14 - 7 = 7$, and the maximum value would be $1.875 \times 2^7 = 240$. E4M3 instead drops infinity and reserves only one mantissa pattern per sign, $S.1111.111_2$, for NaN. All other encodings with exponent 15 become normal numbers. The maximum becomes $S.1111.110_2 = 1.75 \times 2^8 = 448$, nearly double. Values that would overflow saturate to $\pm 448$ instead of becoming $\infty$. In PyTorch these are `torch.float8_e4m3fn` (the `fn` means "finite, no inf") and `torch.float8_e5m2`.

Even so, E4M3's whole range is small. Its normals span $2^{-6}$ to $448$, under 15 powers of 2, compared with 30 for FP16 and 254 for BF16. A real tensor's values rarely fit inside that window on their own, so FP8 is always used with a **scale factor**: store $x / s$ in FP8 and keep $s$ in higher precision, choosing $s$ so that the tensor's largest absolute value (its *amax*) lands near the top of the FP8 range. Hopper's recipe uses one FP32 scale per tensor.

### Block-scaled formats: MXFP8 and NVFP4

A per-tensor scale has a weakness: one outlier sets $s$ for the whole tensor, and every small value in the tensor is pushed toward the bottom of the range, into subnormals or to zero. The fix is to scale smaller groups. **Block-scaled** (microscaling) formats attach a shared scale to every block of consecutive elements, so each block uses the full FP8 or FP4 grid around its own amax. Blackwell (B200, GB200) tensor cores apply these scales in hardware, inside the matrix multiply.

- **MXFP8** (from the OCP Microscaling spec [5]): E4M3 or E5M2 elements, a block size of 32, and one **E8M0** scale per block. E8M0 is just an 8-bit exponent, so the scale is a power of 2 and applying it means adding to the exponent. The storage cost is $8 + 8/32 = 8.25$ bits per element.
- **NVFP4** (NVIDIA): **E2M1** elements (4 bits), a block size of 16, and one **E4M3** scale per block, plus one FP32 scale per tensor. The storage cost is $4 + 8/16 = 4.5$ bits per element.

NVFP4 makes different choices than MX formats because its element is so coarse. E2M1 (bias 1, no infinity or NaN) can represent only $0, 0.5, 1, 1.5, 2, 3, 4, 6$ and their negatives. With only 8 magnitudes, a power-of-2 scale can waste up to half the grid, so NVFP4 uses an E4M3 scale that can match the block's amax more closely. It also uses a smaller block (16 rather than 32), so fewer values share each scale. The per-tensor FP32 scale moves the E4M3 block scales themselves into E4M3's range. There is also an MXFP4 (E2M1 elements, block of 32, E8M0 scale) that follows the OCP spec.

Figure 5 shows how differently 4 bits can be spent.

{{< figure src="/fp4-format.png" caption="Four ways to spend 4 bits. INT4 (top, for contrast) spaces its 16 values evenly; the FP4 formats trade that uniform spacing for range: E1M2 is nearly uniform, E2M1 (the element format of NVFP4 and MXFP4) covers 0 to 6, and E3M0 covers 0.25 to 16 with only powers of 2. None of the FP4 variants has inf or NaN. Source: [2]." >}}

A note on naming: there is no "NVFP8". NVIDIA's 8-bit formats are the E4M3/E5M2 formats above and their block-scaled MXFP8 form; the NVIDIA-specific block-scaled format is NVFP4.

## Rounding: why floating-point arithmetic surprises you

Each step down from FP32 gave up mantissa bits: 23 in FP32, 10 in FP16 and TF32, 7 in BF16, 3 or 2 in FP8, and 1 in FP4. Fewer mantissa bits means coarser rounding, and rounding is where floating-point arithmetic stops behaving like real arithmetic. Every effect in this section gets worse as the mantissa gets shorter. The result of each operation has to be rounded back to a representable sample. IEEE 754 rounds to the nearest sample by default, and breaks ties toward the sample with an even (0) last mantissa bit.

### Swamping and non-associativity

**Swamping** happens when you add two numbers of very different magnitudes and the sum rounds back to the larger one. To add, hardware shifts the smaller operand right until the exponents match, and the shifted-out bits fall below the last mantissa bit. With only 2 mantissa bits, FP8 E5M2 makes the effect easy to see:

$$
32 + 3.5 = 1.00_2 \times 2^5 + 1.11_2 \times 2^1 = 1.00_2 \times 2^5 + 0.000111_2 \times 2^5 = 1.000111_2 \times 2^5 \;\xrightarrow{\text{round}}\; 1.00_2 \times 2^5 = 32
$$

Because each intermediate sum is rounded, the order of additions changes the result. $(A + B) + C$ is not always equal to $A + (B + C)$. Take $32 + 3.5 + 4$ in E5M2:

**Case 1: $(32 + 3.5) + 4 = 32$**
- $32 + 3.5 = 1.000111_2 \times 2^5 \to 1.00_2 \times 2^5 = 32$ (as above)
- $32 + 4 = 1.00_2 \times 2^5 + 0.001_2 \times 2^5 = 1.001_2 \times 2^5 \to 1.00_2 \times 2^5 = 32$ (a tie, rounded to even)

**Case 2: $32 + (3.5 + 4) = 40$**
- $3.5 + 4 = 0.111_2 \times 2^2 + 1.00_2 \times 2^2 = 1.111_2 \times 2^2 \to 1.00_2 \times 2^3 = 8$ (a tie, rounded to even)
- $32 + 8 = 1.00_2 \times 2^5 + 0.01_2 \times 2^5 = 1.01_2 \times 2^5 = 40$

The exact answer is 39.5. Adding the small numbers together first lets them survive. This is why long reductions (dot products, gradient sums) in low precision are done with a wider accumulator, and why tensor cores multiply FP16/BF16/FP8 inputs but accumulate in FP32.

Many things can change the order of operations without you changing a line of code:
- **Different hardware:** dot-product instructions of different sizes group the terms differently.
- **Same hardware:** different compiler optimizations, atomics whose arrival order varies from run to run, or work-queue-based kernels that split a reduction differently depending on load.

That is the usual reason the same model gives bitwise-different results on two GPUs, or on the same GPU twice.

### Fused multiply-add (FMA)

An FMA computes $a \times b + c$ in a single instruction. It is defined by IEEE 754 and implemented by essentially all modern CPUs and GPUs. The product $a \times b$ is kept at full precision, with no rounding, before the addition, so the whole operation rounds once instead of twice. In most cases an FMA is more accurate than a separate FMUL followed by FADD.

Rounding once can still surprise you. Kahan's classic example: $x \times x - y \times y$ may be nonzero even when $x = y$, if $x \times x$ needs more bits than the format has.
- FMA implementation:
  - `temp = y * y` — rounded
  - `FMA(x, x, -temp)` — $x \times x$ is *not* rounded, so it doesn't cancel the rounded `temp`
- FMUL + FADD implementation: both $x \times x$ and $y \times y$ are rounded the same way, so they cancel to exactly 0.

How often the compiler fuses multiplies and adds into FMAs depends on its optimization settings, and compilers usually provide flags to control it (e.g. `-fmad=false` in `nvcc`).

In FP32 these effects mostly hide in the last few bits. At 8 and 4 bits, with 1 to 3 mantissa bits left, they dominate, which is why the FP8 and FP4 recipes above always pair low-precision inputs with scale factors and FP32 accumulation.

## Putting it together: range versus precision

Figure 6 plots every floating-point format at once. The x-axis is the power of 2 a value falls in, and the y-axis is how many mantissa bits of precision the format has there. The width of each curve is its dynamic range, its height is its precision, and the staircase on its left edge is the subnormal range, where each step down to a lower power of 2 costs one bit of precision (see [Subnormals](#subnormals-filling-the-gap-above-zero)).

{{< figure src="/fp-format-exp-precision.png" caption="Range versus precision for FP32 (E8M23), FP16 (E5M10), BF16 (E8M7), FP8 E5M2 and E4M3, and FP4 E2M1. BF16 spans the same exponents as FP32 at a third of the height; FP16 is taller than BF16 but much narrower. The FP8 and FP4 formats cover only a narrow window, which is why they need scale factors." >}}

The table gives the same information as numbers. "Range" is the number of powers of 2 between the smallest and largest normal value, $\log_2(\text{max} / \text{min normal})$. "$\varepsilon$" is $2^{-M}$, the gap between 1.0 and the next larger value. Relative rounding error is at most $\varepsilon/2$.

| Format | Bits (S-E-M) | Bias | Max normal | Min normal | Min subnormal | Range (powers of 2) | $\varepsilon$ | Typical use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 1-8-23 | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $1.40 \times 10^{-45}$ | 254 | $1.2 \times 10^{-7}$ | master weights, optimizer state, accumulation |
| TF32 | 1-8-10 (in 32-bit storage) | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | — | 254 | $9.8 \times 10^{-4}$ | tensor-core input for FP32 matmuls |
| FP16 | 1-5-10 | 15 | 65504 | $6.10 \times 10^{-5}$ | $5.96 \times 10^{-8}$ | 30 | $9.8 \times 10^{-4}$ | inference; training with loss scaling |
| BF16 | 1-8-7 | 127 | $3.39 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $9.18 \times 10^{-41}$ | 254 | $7.8 \times 10^{-3}$ | default training compute format |
| FP8 E4M3 | 1-4-3 | 7 | 448 | $1.56 \times 10^{-2}$ | $1.95 \times 10^{-3}$ | 14.8 | 0.125 | forward weights and activations |
| FP8 E5M2 | 1-5-2 | 15 | 57344 | $6.10 \times 10^{-5}$ | $1.53 \times 10^{-5}$ | 29.8 | 0.25 | backward gradients |
| FP4 E2M1 | 1-2-1 | 1 | 6 | 1 | 0.5 | 2.6 | 0.5 | NVFP4 / MXFP4 elements |

The block-scaled formats reuse the element formats above and add a shared scale per block:

| Format | Element | Block size | Block scale | Extra scale | Bits per element |
| --- | --- | --- | --- | --- | --- |
| MXFP8 | E4M3 or E5M2 | 32 | E8M0 (power of 2) | — | 8.25 |
| MXFP4 | E2M1 | 32 | E8M0 (power of 2) | — | 4.25 |
| NVFP4 | E2M1 | 16 | E4M3 | FP32 per tensor | 4.5 |

A few rules of thumb follow from the table:

- **Exponent bits buy range, and range is what training needs first.** That is why BF16 displaced FP16 and why gradients use E5M2.
- **Below 16 bits, no format's range covers a real tensor on its own.** FP8 and FP4 need scale factors, and the finer the scaling granularity (tensor → block of 32 → block of 16), the less one outlier hurts everything else.
- **Keep accumulation wide.** Low-precision inputs are fine; low-precision sums are where swamping destroys accuracy, so matmuls accumulate in FP32.

### Open questions for a follow-up

- Why is IEEE floating point laid out this way, and how does the layout map to floating-point arithmetic circuit design?
- How are newer formats (FP8, MXFP8, NVFP4) implemented in tensor cores?
- How do you write a kernel that uses FP8 or FP4 inputs?

## Reference

[1] Paulius Micikevicius, Numerics and AI: https://www.youtube.com/watch?v=ua2NhlenIKo

[2] Song Han, EfficientML.ai, Lecture 5: Quantization: https://www.dropbox.com/scl/fi/qc2s9opsa2mnqfithvwz1/Lec05-Quantization-I.pdf

[3] Micikevicius et al., Mixed Precision Training, ICLR 2018: https://arxiv.org/abs/1710.03740

[4] Micikevicius et al., FP8 Formats for Deep Learning, 2022: https://arxiv.org/abs/2209.05433

[5] Open Compute Project, OCP Microscaling Formats (MX) v1.0 Specification, 2023: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
