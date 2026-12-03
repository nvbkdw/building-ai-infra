Quantization reduces the numerical precision of model weights, activations, and Key-Value (KV) caches—typically from 16-bit floating point (`BF16`/`FP16`) down to 8-bit, 4-bit, or even ~3-bit representations—to cut GPU memory footprints and accelerate token generation. For example, quantizing a 70B-parameter model from 16-bit to 4-bit shrinks its weight footprint from ~140 GB to ~35 GB, moving it from multi-GPU setups onto a single accelerator.

---

## Part 1: Core Concepts & Mental Models

### Why Quantization Accelerates Serving

LLM inference splits into two distinct phases with opposite hardware bottlenecks:

* **Prefill (Compute-Bound):** Processing the input prompt in parallel saturates GPU Tensor Cores. Speeding up prefill requires low-bit compute formats (like `FP8` or `FP4`) where both weights and activations are quantized (`W8A8` or `W4A4`) so hardware matrix multiplication runs faster.
* **Decode (Memory-Bandwidth-Bound):** Generating tokens one by one requires reading the entire model's weights and the growing KV cache from High Bandwidth Memory (HBM) for every single token. Shrinking weights (`W4A16`) and compressing the KV cache directly reduce HBM bytes transferred per token, increasing throughput and batch size capacity.

### The Three Quantization Targets

1. **Weights (Static):** Fixed after training. Easiest to quantize offline via Post-Training Quantization (PTQ). Primary benefit: fits larger models on fewer GPUs and speeds up small-batch decode.
2. **Activations (Dynamic):** Vary per input token and contain extreme magnitude **outliers** in specific channels, making naive low-bit quantization destructive. Quantizing both weights and activations unlocks low-bit Tensor Core throughput for large batches and long prefills.
3. **KV Cache (Dynamic & Growing):** Grows linearly with sequence length and batch size. In long-context, reasoning, and agentic workloads, the KV cache—not the weights—becomes the primary memory bottleneck.

### Precision Formats at a Glance

The basic affine (uniform) quantization formula maps a floating-point tensor $x$ to an integer $q$ using a scale factor $s$ and zero-point $z$:

$$q = \text{clamp}\left(\text{round}\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right)$$

Modern serving relies on four main format families:

* **Integer (`INT8`, `INT4`):** Uniform spacing. `W4A16` (4-bit weights dequantized on-the-fly into 16-bit registers using fused kernels like Marlin) is the standard for memory-bound serving on Ampere/Ada/Hopper GPUs.
* **Floating Point (`FP8` E4M3 / E5M2):** Native hardware support on NVIDIA Ada, Hopper, Blackwell, and Rubin GPUs, offering wider dynamic range than `INT8` with minimal accuracy drop.
* **Microscaling & Native 4-Bit Float (`NVFP4`, `MXFP4`):** Block-wise floating-point formats with shared fine-grained exponents, natively accelerated on NVIDIA Blackwell architectures for high-throughput `W4A4` serving.
* **Vector / Non-Uniform Compression:** Methods like random rotation plus polar or lattice quantization (e.g., TurboQuant, QTIP/EXL3) pack values below 4 bits per element by shaping the data distribution before quantizing.

---

## Part 2: Step-by-Step Practical Serving Workflow

Use this five-stage workflow to take an open-weights LLM or Vision-Language Model (VLM) from `BF16` to a quantized production deployment.

1. **Profile the Serving Bottleneck:** Measure before picking a bit-width.
Determine whether your workload is limited by **weight capacity**, **prefill compute**, or **KV-cache memory**:

* **Short prompts, low concurrency:** Weight-bandwidth bound — target `W4A16` (AWQ or AutoRound).
* **High concurrency or long prefills on Hopper/Blackwell:** Compute bound — target `FP8` (`W8A8`) on Hopper or `NVFP4`/`MXFP4` on Blackwell.
* **Long context (32k+ tokens), reasoning chains, or multi-image VLMs:** KV-cache bound — enable `FP8` or 4-bit/3-bit KV-cache quantization alongside weight quantization.


2. **Match Precision to Target Hardware:** Avoid software-emulated paths.
Verify native kernel support on your GPU before quantizing:

* **NVIDIA Blackwell:** `NVFP4`, `MXFP4`, and `FP8`.
* **NVIDIA Hopper / Ada:** Native `FP8` Tensor Cores; `W4A16` via Marlin kernels; custom fused 4-bit KV-cache decode kernels if pushing past `FP8` KV.
* **NVIDIA Ampere / Consumer GPUs:** `W4A16` (AWQ, GPTQ, EXL3) or `GGUF`.
* **Apple Silicon / CPU / Edge:** `MLX` 4-bit or `llama.cpp` `GGUF` (`Q4_K_M`, `IQ4_XS`).


3. **Calibrate and Quantize Offline:** Use representative domain data.
Run Post-Training Quantization using a calibration set (typically 128–512 samples matching your production prompt distribution—especially critical for coding, reasoning, or multimodal data):

* Use **LLM Compressor** (vLLM ecosystem) for `FP8`, `AWQ`, and **AutoRound** recipes.
* Use **NVIDIA ModelOpt** for TensorRT-LLM `FP8`/`NVFP4` checkpoints.
* For **VLMs**, keep the vision encoder and cross-modal projector at higher precision (e.g., `BF16` or `FP8`) or use modality-balanced calibration (MBQ) so visual tokens do not degrade.


4. **Deploy with Fused Attention and Dequantization Kernels:** Kernel overhead can erase memory savings.
Serve the quantized checkpoint through an engine with fused kernels (vLLM, SGLang, or TensorRT-LLM) backed by FlashInfer or FlashAttention. Never rely on naive dequantize-then-GEMM paths—if dequantization overhead exceeds memory bandwidth savings, a 4-bit path will run slower than `FP8`.


5. **Benchmark Quality and System Metrics Together:**
Evaluate both **serving efficiency** (Time to First Token, Time Per Output Token, max concurrent requests) and **task accuracy**. Pay special attention to long-context retrieval (needle-in-a-haystack), multi-step reasoning, and tool-calling JSON adherence, as these degrade much earlier under aggressive quantization than standard perplexity benchmarks.


---

## Part 3: State-of-the-Art Research Survey (2023–2026)

### 1. Weight-Only & Activation-Aware Quantization

* **AWQ (Lin et al., 2023):** *Activation-aware Weight Quantization* (`arXiv:2306.00978`) demonstrated that protecting just ~1% of salient weight channels—identified by observing activation magnitudes rather than weight magnitudes—prevents severe 4-bit degradation. Instead of mixed-precision hardware, AWQ applies per-channel scaling that mathematically preserves salient channels without needing backpropagation or overfitting to calibration data.
* **AutoRound & Sign-Gradient PTQ:** Iterative rounding optimization methods like Intel's AutoRound (integrated into vLLM's `llm-compressor`) optimize rounding offsets and clipping ranges over short block-wise tuning passes, pushing 4-bit and sub-4-bit PTQ accuracy closer to `BF16` across diverse architectures.
* **QTIP & Trellis/Vector Quantization (EXL3):** Rather than quantizing scalars independently, trellis-coded quantization compresses blocks of weights jointly, enabling fractional bitrates (e.g., 2.5 to 4.5 bits per weight) with higher quality per gigabyte on consumer GPUs.

### 2. Outlier Elimination & Rotation Transforms (`W4A4` / `FP8` / `FP4`)

* **QuaRot & Hadamard Transforms:** *QuaRot* (Ashkboos et al., 2024) and subsequent transform-based methods (surveyed in `arXiv:2608.25188`) multiply activations and weights by orthogonal Hadamard matrices that fold directly into adjacent weight layers. This spreads extreme activation outliers smoothly across all channels without altering the mathematical output, enabling end-to-end 4-bit weights, activations, and KV caches.
* **Hardware-Format Co-Design (`NVFP4` / `MXFP4`):** Modern serving stacks pair block-wise floating-point formats with rotation transforms to run `W4A4` natively on Blackwell Tensor Cores, closing the gap between weight-only and compute-accelerated quantization.

### 3. KV-Cache Compression & Sub-4-Bit Decoding (2025–2026 Frontier)

* **TurboQuant (Zandieh & Mirrokni, Google Research, March 2026):** Introduces a training-free, theoretically grounded vector compression framework combining **PolarQuant** and **QJL** (Quantized Johnson-Lindenstrauss) transforms to compress the KV cache down to **~3 bits per value**—delivering at least a **6x KV memory reduction** with virtually zero measured accuracy loss.
* **vLLM's Empirical Study of TurboQuant (May 2026):** Benchmarked TurboQuant against `BF16` and `FP8` KV caches across long-context and reasoning workloads, mapping out exactly where 4-bit and 3-bit KV variants improve serving throughput versus where dequantization math offsets bandwidth gains.
* **Fast 4-bit KV-Cache Decoding on Hopper GPUs (Jian Zhang, Nov 2026 — `arXiv:2611.30027`):** Diagnoses *why* stock 4-bit KV-cache paths in vLLM often run slower than `FP8` on Hopper GPUs (which lack native `FP4` hardware) and demonstrates a custom fused 4-bit decode kernel that genuinely outperforms `FP8` serving.
* **System-Aware KV Surveys (2026):** Recent comprehensive surveys—*A Survey of KV Cache Management for LLM Serving* (`arXiv:2607.02574`) and *A Survey on System-Aware KV Cache Optimization* (`arXiv:2607.08057`)—map how quantization interacts with PagedAttention, allocator fragmentation, prefix caching, and tensor-parallel sharding.

### 4. Multimodal & Vision-Language Model (VLM) Quantization

Quantizing VLMs is harder than text-only LLMs because visual tokens exhibit vastly different activation distributions and higher sensitivity to quantization noise than text tokens:

* **MBQ (Li et al., CVPR 2025):** *Modality-Balanced Quantization* (`arXiv:2412.19509`) showed that naive PTQ over-optimizes for text tokens at the expense of vision tokens. MBQ re-weights reconstruction loss across vision and language modalities during calibration to preserve visual reasoning.
* **Q-VLM & FastCache (Surveyed in `arXiv:2609.19445`, Sept 2026):** Explore cross-layer dependency-aware quantization for visual encoders and lightweight KV-cache compression tailored specifically to redundant image/video patches.
* **LUQ (June 2026 — `arXiv:2509.23729`):** *Layerwise Ultra-Low Bit Quantization* empirically maps layer-by-layer sensitivity in multimodal models, showing that multimodal token distributions require heterogeneous bit allocation across layers rather than uniform low-bit compression.

---

## Part 4: Open-Source Libraries & Serving Engines

### Inference & Serving Engines

| Engine | Best Use Case | Key Quantization Support | Hardware Target |
| --- | --- | --- | --- |
| **vLLM** | High-throughput production serving of open models | `FP8`, `AWQ`, `GPTQ`, `AutoRound`, `FP8`/4-bit KV cache | NVIDIA, AMD, Intel, CPU, TPU |
| **SGLang** | Agentic workloads, prefix caching (RadixAttention), RL rollouts | `FP8`, `INT4`/`W4A16`, `FP4` recipes, KV quantization | Multi-vendor accelerators |
| **TensorRT-LLM** | Maximum efficiency on dedicated NVIDIA fleets | Native `NVFP4`, `MXFP4` (Blackwell), `FP8`, `AWQ` | NVIDIA GPUs only |
| **llama.cpp** | Local, edge, CPU, and hybrid CPU-GPU inference | `GGUF` (1.5-bit to 8-bit integer & K-quants) | x86, ARM/Apple Silicon, CUDA, ROCm, Vulkan |
| **MLX-LM** | Local serving and LoRA/QLoRA on Apple Silicon | Native 4-bit/8-bit affine & group quantization | Apple Silicon Macs |
| **ExLlamaV3** | Maximizing model quality on consumer NVIDIA GPUs | `EXL3` (QTIP-based fractional bitrates), 2–8 bit KV cache | Consumer NVIDIA GPUs |

*(Note: **Ollama** and **LM Studio** wrap `llama.cpp`—and `MLX` on Mac—to provide easy local UX rather than distinct quantization kernels. Under the hood, production servers like vLLM, SGLang, and TensorRT-LLM share specialized kernel libraries like **FlashInfer** and **FlashAttention**.)*

### Quantization & Calibration Toolkits

* **LLM Compressor (`vllm-project/llm-compressor`):** The primary open-source quantization library for vLLM, supporting `FP8`, `AWQ`, `GPTQ`, SmoothQuant, and `AutoRound` in the `compressed-tensors` format.
* **NVIDIA ModelOpt:** Production toolkit for calibrating `FP8` and `NVFP4`/`MXFP4` checkpoints optimized for TensorRT-LLM.
* **TorchAO:** PyTorch-native architecture optimization library for low-bit linear layers, `INT4`/`FP8` quantization, and QAT workflows.

### Curated Reading & Study Path

1. **Foundations:** Start with the **Efficient ML 2026 Quantization Lecture** (`ollie.academy/curated/efficient-ml-2026/quantization`) and the **AWQ paper** (`arXiv:2306.00978`) to internalize activation outliers and weight-only scaling.
2. **Systems & Kernels:** Read the **vLLM TurboQuant study** (`vllm.ai/blog/2026-05-11-turboquant`) alongside **Fast 4-bit KV-Cache Decoding on Hopper GPUs** (`arXiv:2611.30027`) to understand why theoretical compression ratios often diverge from real GPU latency.
3. **Frontier Compression:** Dive into **Google Research's TurboQuant blog** (`research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/`) and **MBQ** (`arXiv:2412.19509`) to see how vector transforms and modality balancing define the 2026 state of the art.