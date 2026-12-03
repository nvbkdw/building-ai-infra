# Quantization for LLM and multimodal serving

**A study guide and research survey · December 2, 2026**

Suppose an 8B model already fits on one H100. Would moving its weights to four bits help more than moving its KV cache to eight? For a single short chat, the GPU may spend much of each decode step fetching weights. With eight long documents in flight, reading and retaining earlier tokens can cost more. An image-heavy request can spend much of its time in the vision encoder before the first token appears. The experiments below let you identify which cost dominates. [Marlin][marlin] · [vLLM’s FP8 attention measurements][vllm-fp8] · [Qwen vision checkpoint][vl-base]

### A learning path

| Session | Start with | Produce |
|---|---|---|
| 1 · Represent a number | [The quantizer](#1-how-a-quantizer-works) and the [Ollie lecture][ollie] | Pack two weights into a byte. Explain the extra bytes a scale costs. |
| 2 · Identify the bottleneck | [Serving arithmetic](#2-where-serving-time-and-memory-go) and CPU labs 2–4 | Estimate KV bytes per request. Show how rounding K changes the attention distribution. |
| 3 · Serve one text model | [Qwen3 on one GPU](#3-run-the-text-serving-lab) | Four matched measurements isolating weight precision, cache precision, and their interaction. |
| 4 · Serve one vision-language model | [The multimodal lab](#4-run-the-multimodal-lab) | Compare paired answers on the same images and measure time before the first token. |
| 5 · Read the frontier | [Research survey](#5-research-survey) and [engineering resources](#6-engineering-resources) | Pick one paper result and reproduce its baseline, workload, and metric. |

The companion [CPU lab notebook](llm_serving_quantization_labs.ipynb) contains executed examples and an optional localhost evaluation client. For a short first pass, do notebook labs 1 and 4, then run configurations A and B below. For a kernel deep dive, go from lab 3 to Marlin, QServe, and the November Hopper paper.

## 1. How a quantizer works

A quantizer chooses a small set of representable values. A **scale** sets their spacing. In an affine integer quantizer the **zero point** is the integer code representing real zero. For step size $s>0$, code limits $q_{\min},q_{\max}$, and zero point $z$, encoding and reconstruction are

$$
q=\operatorname{clip}\!\left(\operatorname{round}(x/s)+z,\;q_{\min},q_{\max}\right),
\qquad \hat{x}=s(q-z).
$$

For example, use the symmetric INT4 subset $[-7,7]$, $z=0$, and $s=0.2$. The weights $[-1.40,-0.31,0.54,1.08]$ become $[-7,-2,3,5]$, and reconstruct to $[-1.4,-0.4,0.6,1.0]$. A larger scale covers a wider range but makes nearby small values indistinguishable. A smaller scale resolves small values but clips large ones. In the Ollie chapter, read the sections on numeric formats, K-means codebooks, linear quantization, and integer matrix multiplication in that order. Part II adds calibration and quantization-aware training. [Ollie I][ollie] · [Ollie II][ollie2] · [MIT lecture recording][mit-video]

**Granularity determines who shares the error.** One scale per tensor is cheap. One scale per output channel or group of input weights can follow local ranges. One activation scale per token adapts to each request. For tensors laid out as `[token, feature]`, “per channel” means that a given feature shares a scale across tokens, possibly within a token block. “Per token” means that features of one token share a scale, possibly within feature groups. Always write down the axis and group length.

**Count scales and exceptions.** An INT4 weight with one FP16 scale per 128 weights costs $4+16/128=4.125$ bits per weight in this layout. A zero point, padding, codebook, high-precision embedding, or an uncompressed output head adds bytes. The notebook packs actual nibbles and counts array sizes. On its synthetic weights, moving from groups of 128 to 16 increased storage from 4.125 to 5.0 bits per weight and lowered weight MSE from 0.387 to 0.052. Layer-output error is the more informative next measurement.

| Term | What changes in a serving implementation |
|---|---|
| **W4A16**, e.g. AWQ or GPTQ | Eligible weights occupy four bits. A typical GPU kernel unpacks tiles and multiplies with 16-bit activations. The KV cache has its own precision. |
| **W8A8**, e.g. INT8 or FP8 | Both operands of selected GEMMs use eight bits. INT8 uses an integer grid. FP8 uses floating-point levels, usually with external scaling. Accumulation, residuals and normalization can use wider types. |
| **W4A4**, e.g. NVFP4 | Selected GEMMs consume four-bit operands when a matching kernel exists. NVFP4 uses E2M1 values, an FP8 scale per 16 values, and a tensor-level FP32 scale. MXFP4 uses a power-of-two scale per 32 values. Their layouts and scale errors differ. |
| **KV8 / KV4** | The engine writes lower-precision keys and values into its attention cache. Attention may decode them during a read or compute with low-precision operands. Inspect the attention backend and query dtype. |
| **PTQ / QAT** | Post-training quantization converts an existing checkpoint, often using calibration samples. Quantization-aware training exposes parameters to simulated rounding during training or fine-tuning, before conversion to the serving format. |
| **Static / dynamic scales** | Static scales are determined in advance. Dynamic scales are computed from current inputs or blocks. Finer adaptation buys precision at a runtime and metadata cost. |

E4M3 trades some exponent range for more precision than E5M2. A format name alone leaves out the scale axes, accumulator dtype, and unquantized layers. For a concrete FP8 example, the official Qwen3-8B-FP8 config specifies E4M3, dynamic activations, and $128\times128$ weight blocks. [Qwen FP8 config][text-fp8] · [NVIDIA FP4 formats][nvfp4] · [PyTorch QAT tutorial][qat]

**Read a checkpoint label in layers.** RTN means round-to-nearest, the basic rounding rule used in the notebook. AWQ and GPTQ are ways to choose low-bit weights. NF4, introduced with QLoRA, is a nonuniform four-bit codebook designed for approximately normally distributed weights. A bitsandbytes layer can store NF4 and compute in BF16. GGUF is a file format that records tensor types and metadata. When someone reports “4-bit inference,” ask which numbers are stored at four bits and what arithmetic runs in the hot kernel. [QLoRA][qlora] · [bitsandbytes compute dtype][bnb-dtypes] · [GGUF specification overview][gguf]

## 2. Where serving time and memory go

**Prefill** processes the prompt. Many tokens can reuse one weight tile, making the matrix multiplications compute-intensive. **Decode** ordinarily generates one token per active sequence per step. At low concurrency a dense layer can spend much of its time streaming weights. At longer context it must also read previously cached keys and values. Batching increases weight reuse, while each distinct sequence still brings its own attention history. For a VLM, media preprocessing, encoder execution and projection can precede decoder prefill. [Marlin][marlin] · [KIVI][kivi] · [vLLM multimodal inputs][mm-inputs]

For a dense linear layer with $m$ token rows, $k$ input features, $n$ output features, and $b_w$ **bytes** per stored weight, its multiply-adds total about $2mkn$ FLOPs. Reading the weights once costs $knb_w$ bytes, so arithmetic intensity against **weight traffic alone** is roughly $2m/b_w$. At $m=1$, that is 1 FLOP/byte for BF16 and 4 FLOPs/byte for ideal packed INT4. Input/output traffic, scales, cache hits, padding, unpack instructions, and synchronization change the observed result. Profile a decode-sized matrix and a prefill-sized matrix before extrapolating to a server. [Marlin paper][marlin] · [kernel code][marlin-code]

**KV memory for ordinary full-attention MHA/GQA.** Let $L$ be the number of full-attention layers, $H_{kv}$ the number of KV heads, $D$ the head dimension, $b$ the bytes per cached scalar, and $T_i$ the resident token count of sequence $i$. With no shared prefixes, the raw model-wide payload is

$$
M_{KV}=2LH_{kv}Db\sum_i T_i.
$$

The factor two is for K and V. Qwen3-8B has 36 layers, 32 query heads, **8 KV heads**, and a head dimension of 128. That gives 144 KiB per token at BF16. One 32,768-token sequence costs **4.50 GiB** for BF16 KV, **2.25 GiB** for an 8-bit payload, or **1.125 GiB** for a packed 4-bit payload. Eight 8,192-token sequences cost 9 GiB at BF16. The memory saving from changing KV grows with live tokens. The saving from weight compression is roughly fixed once a replica is loaded. [Qwen model configuration][text-base]

For a real allocation, add scale arrays, page rounding, temporary workspaces and any retained high-precision tokens or layers. Count a shared prefix page once. For sliding-window layers, use their resident window. For tensor parallelism, use each rank’s local or replicated KV heads. MLA stores a latent representation and positional components specific to the model. A hybrid recurrent model also maintains state. Use its cache layout before applying a GQA estimate. [vLLM attention backends][backends] · [NVFP4-MLA][mla]

| Observation | First comparison to run | Metric that distinguishes the cause |
|---|---|---|
| Short, batch-one decode spends most GPU time in dense layers | 16-bit vs W4A16 weights with identical KV | Inter-token latency (ITL), linear-kernel time, HBM bytes |
| Long prompts spend most of prefill in GEMMs | BF16 vs W8A8 FP8 on Hopper, or native FP4 on a supported Blackwell backend | Prefill tokens/s and matched-load time to first token (TTFT) |
| Long sessions cause preemption or limit concurrency | Identical weights with BF16 KV vs FP8 KV, then INT4 KV | Available KV tokens, preemptions, sustained goodput, long-context accuracy |
| Image requests are slow before generation starts | Fix image size and decoder precision, time preprocessing, vision encoder and language prefill separately | Per-stage milliseconds, visual-token counts, TTFT |

## 3. Run the text serving lab

### Step 1 · Freeze the models and runtime

Use one Linux NVIDIA server, preferably an H100 80 GB for the reference exercise, Python 3.12, `uv`, and a driver compatible with the selected vLLM wheel. Run one replica at a time. An H200 is useful for the Hopper paper reproduction, and a B300 is useful for a separate native FP4 comparison. Treat a DGX Spark as its own hardware result. The CPU labs work without any of these GPUs. The commands below target the published **vLLM 0.30.0** interface. [GPU installation][install] · [versioned engine options][engine] · [release][vllm-release]

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install "vllm==0.30.0" --torch-backend=auto
mkdir -p results
uv pip freeze > results/packages.txt
nvidia-smi -q > results/gpu.txt
```

Save this as `fetch_models.py`. It records a full model revision on first use and reuses it on subsequent runs. Fetch only the variants you intend to measure. Run both terminals from the same directory.

```python
import sys
from pathlib import Path
from huggingface_hub import model_info, snapshot_download

repos = {
    "text-base": "Qwen/Qwen3-8B",
    "text-awq": "Qwen/Qwen3-8B-AWQ",
    "text-fp8": "Qwen/Qwen3-8B-FP8",
    "vision-base": "Qwen/Qwen2.5-VL-7B-Instruct",
    "vision-awq": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
}
locks = Path("revisions")
locks.mkdir(exist_ok=True)
for name in sys.argv[1:]:
    repo = repos[name]
    lock = locks / f"{name}.txt"
    if not lock.exists():
        lock.write_text(model_info(repo).sha + "\n")
    revision = lock.read_text().strip()
    snapshot_download(repo_id=repo, revision=revision, local_dir=f"models/{name}")
    print(name, revision)
```

Run `python fetch_models.py text-base text-awq`. Add `text-fp8` when you reach experiment E. Retain `revisions/`, `results/packages.txt`, hardware details, server commands, and logs with each benchmark. The AWQ checkpoint specifies four bits, group size 128 and a zero point. The FP8 checkpoint uses a different packing scheme and activation precision. [Hub download semantics][hub] · [AWQ config][text-awq] · [FP8 config][text-fp8]

### Step 2 · Change one precision choice at a time

| Run | Local checkpoint | `--kv-cache-dtype` | Question |
|---|---|---|---|
| A | `text-base` | `bfloat16` | What are reference speed, quality, and capacity? |
| B | `text-awq` | `bfloat16` | What does weight-only INT4 change? |
| C | `text-base` | `fp8_per_token_head` | What does dynamic FP8 KV change with baseline weights? |
| D | `text-awq` | `fp8_per_token_head` | Do the gains and quality changes compose? |
| E | `text-fp8` | `bfloat16` | What does W8A8 block FP8 change in prefill and decode? |
| F | `text-base` | `int4_per_token_head` | How does this backend’s INT4 KV compare with its FP8 KV? |

In terminal 1, choose the row and launch. Change `run`, `checkpoint` and `kv` together for each subsequent row. The attention backend is fixed for A–F because it supports all three cache choices in the pinned version. Fixing it makes the ablation interpretable. Afterward, rerun the best candidates with automatic backend selection to answer which deployment is fastest. The per-token-per-head FP8 route has its own scale for each token and KV head. The separate `fp8` route with missing checkpoint scales can use a scale of 1.0 and deserves its own calibration comparison. [Backend matrix][backends] · [KV scale options][kv-doc] · [AWQ kernel selection][awq-impl]

```bash
run=A
checkpoint=text-base
kv=bfloat16
set -o pipefail
vllm serve "./models/$checkpoint" \
  --served-model-name study --tokenizer ./models/text-base \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --kv-cache-dtype "$kv" --attention-backend TRITON_ATTN \
  --max-model-len 32768 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
  2>&1 | tee "results/server-$run.log"
```

Check that `curl -fsS http://127.0.0.1:8000/v1/models` lists `study`. Record the resolved checkpoint method, linear and attention backends, available KV tokens, GPU memory, and any fallback or preemption messages. At a fixed memory-utilization target the engine may reserve a similar amount of HBM for two variants and use the difference for more KV blocks. Compare weight-load bytes and KV capacity as well as the process memory. Stop the current server before starting the next row. [Engine options][engine]

### Step 3 · Measure the shape of the workload

In terminal 2, activate the same environment and set `run` to the row in terminal 1. The client uses one fixed tokenizer and sends requests to the same model alias for every row. It saves streaming metrics. Random token inputs isolate length and scheduling effects. Score quality on meaningful prompts in step 4.

```bash
source .venv/bin/activate
run=A
bench() {
  vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
    --model ./models/text-base --served-model-name study \
    --dataset-name random --random-input-len "$1" --random-output-len "$2" \
    --random-range-ratio 0 --ignore-eos --max-concurrency "$3" \
    --seed "$4" --num-warmups 8 --num-prompts 128 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir results \
    --result-filename "$run-i$1-o$2-c$3-s$4.json"
}
bench 256 256 1 42
bench 8192 32 8 42
bench 32000 128 8 42
```

The first row emphasizes interactive decode, the second long-prompt prefill, and the third attention and capacity. Add a `256/256` run at concurrency 8 to separate batch effects from prompt length. Repeat each configuration using the same independent seeds across variants and alternate their order. With 128 requests, p99 is a diagnostic. Collect many more requests and multiple runs for a tail-latency decision. [Versioned benchmark CLI][bench-doc]

**Measure sustained goodput separately.** A concurrency-capped run maintains pressure while the system is busy. An open-loop arrival-rate sweep reveals the point where queues grow. The example below offers two requests/s for roughly 15 minutes. Repeat at increasing rates using fresh filenames. The 1,000 ms TTFT and 80 ms TPOT bounds are example service objectives. Apply your own bounds and keep sampling queue depth, completed requests, and errors. Use a steady window after warm-up, include late arrivals during analysis, and report backlog at the end of the window. A run that finishes its queue only during drain has exceeded its steady capacity.

```bash
vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
  --model ./models/text-base --served-model-name study --dataset-name random \
  --random-input-len 8192 --random-output-len 128 --ignore-eos \
  --request-rate 2 --num-prompts 1800 --num-warmups 16 --seed 42 \
  --goodput ttft:1000 tpot:80 --save-result --save-detailed \
  --result-dir results --result-filename "$run-openloop-2rps.json"
```

**Read the results.** TTFT includes queueing and prompt work as observed by the client. ITL is the gap between successive streamed tokens or chunks. Per-request TPOT averages time after the first token across the remaining output tokens. A p95 ITL and a p95 TPOT summarize different distributions. Report output tokens/s, completed requests/s meeting both objectives, errors, and the traffic mix. A cost estimate per million output tokens is $10^6 \times \text{replica cost per hour}/(3600 \times \text{delivered output tokens/s})$ at the chosen service level. [Benchmark metrics and goodput][bench-doc] · [worked FP8 serving benchmark][vllm-fp8]

### Step 4 · Test accuracy and locate regressions

1. Freeze held-out text tasks, templates, maximum generated tokens, sampling settings, and tokenizer. For Qwen3, set thinking mode explicitly. Use short exact-answer or structured-output cases for a first pass, then your own reasoning, code, or tool-call traces with task-specific scoring. Keep model-generated lengths for the quality run. Forced EOS behavior in the synthetic speed test serves a different purpose. [Qwen model card][text-card] · [LM Evaluation Harness][lm-eval]
2. Test long prompts at multiple lengths and evidence positions. Include multi-key retrieval, variable tracking and an answer that requires combining two facts. Short-context perplexity or one easy needle can miss failures. Add multi-turn continuations and inspect late generated tokens. Save per-case baseline and candidate predictions. [RULER][ruler] · [Hopper long-context experiments][hopper-full]
3. Report paired score changes in **percentage points**, sample size, and an interval per important task. Use paired or document-grouped resampling where appropriate. An illustrative acceptance rule is a lower 95% bound above −1 point on each critical task **and** a positive sustained-goodput gain at the agreed SLO. Small samples can yield inconclusive results. The notebook includes an exact-match client and grouped paired comparison.
4. If B regresses, inspect layer-output error and high-precision layer exceptions. If C regresses, inspect scale range, per-head saturation, context length, and whether Q or attention computation also changed. If D alone regresses, reproduce both isolated arms before changing the combined recipe. Inspect a GPU trace for unpack kernels, temporary dequantized buffers, HBM throughput and tensor-core utilization if memory savings fail to improve latency.

### Step 5 · Calibrate and export your own checkpoint

Once the official checkpoint comparison works, build a second W4A16 checkpoint with GPTQ. This is a way to test how calibration data changes the result. Use a separate compression environment and freeze its versions. Take a disjoint calibration sample covering chat turns, code, long documents, or whichever traffic you actually serve. The minimal recipe below expects `calibration.jsonl` with a `text` field containing **already-formatted** model inputs. Start with 256 independent examples and a 2,048-token cap for a quick pass, then vary count, lengths and domain deliberately. Keep the held-out evaluation fixed. [LLM Compressor walkthrough][gptq-howto]

```python
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

src = "./models/text-base"
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForCausalLM.from_pretrained(src, dtype="auto")
ds = load_dataset("json", data_files="calibration.jsonl", split="train")
ds = ds.shuffle(seed=42).select(range(min(256, len(ds))))
ds = ds.map(lambda r: tok(r["text"], truncation=True, max_length=2048,
                          add_special_tokens=False), remove_columns=ds.column_names)
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
oneshot(model=model, dataset=ds, recipe=recipe,
        max_seq_length=2048, num_calibration_samples=len(ds))
out = "./models/text-gptq"
model.save_pretrained(out, save_compressed=True)
tok.save_pretrained(out)
```

Install the compressor in that environment with `uv pip install llmcompressor datasets transformers --torch-backend=auto` and record `uv pip freeze`. Inspect the exported `config.json`, group size, target modules, and packed tensor/scale dtypes. Rerun A and compare against the export with the same cache settings. To isolate calibration data, repeat **the same** GPTQ recipe with a different calibration split. A comparison against the AWQ checkpoint also changes the algorithm and exporter. [Recipe and packed export][gptq-howto] · [compressor repository][compressor]

## 4. Run the multimodal lab

A Qwen2.5-VL request passes through image preprocessing, a vision encoder and merger, and a language decoder that attends to visual and text tokens. Quantizing the large decoder can save substantial weight memory while leaving image encoding time essentially untouched. The **official Qwen2.5-VL-7B-Instruct-AWQ config explicitly excludes `visual`**. This makes the official pair a practical first experiment on decoder precision. In a custom export, inspect module names for the tower, merger or projector, language blocks, and head because boundaries vary by architecture. [Qwen VLM card][vl-base] · [AWQ exclusion in the config][vl-awq] · [component sensitivity study][vl-sensitivity]

1. Run `python fetch_models.py vision-base vision-awq`. Stop the text server. Use the command below first with `vision-base`, then with `vision-awq`. Keep the baseline tokenizer, media bytes, pixel budget, prompt, template, cache dtype, and decoding settings fixed. Record actual image dimensions, visual tokens and input tokens for each case.

```bash
checkpoint=vision-base
vllm serve "./models/$checkpoint" --served-model-name study \
  --tokenizer ./models/vision-base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype bfloat16 --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1003520}' \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
  2>&1 | tee "results/server-$checkpoint.log"
```

2. **Prove that the answer depends on the image.** The snippet creates two fixtures with identical text and different correct answers. Run it in the notebook working directory, using a Python environment with Pillow. In the notebook, execute `score_server("vision_cases.jsonl", "vision-base.jsonl")`. Restart the server on the AWQ checkpoint and repeat using `"vision-awq.jsonl"` as the output. Inspect both answers. These two prompts check the entire media pipeline. Use independent examples for conclusions about accuracy. [vLLM image request format][mm-inputs]

```python
import json
from pathlib import Path
from PIL import Image, ImageDraw

fixtures = Path("vision_fixtures")
fixtures.mkdir(exist_ok=True)
rows = []
for color in ("red", "blue"):
    canvas = Image.new("RGB", (320, 160), "white")
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((20, 30, 120, 130), fill=color)
    draw.rectangle((195, 30, 295, 130), fill="green")
    image = fixtures / f"{color}.png"
    canvas.save(image)
    rows.append({"id": color, "group": "same-scene", "image": str(image),
                 "prompt": "What color is the circle? Reply with one lowercase word.",
                 "answer": color})
Path("vision_cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
```

3. **Build a held-out suite that can fail in different ways.** Stratify by image resolution, number of images or frames, text density, and answer length. Keep a text-only control using the same VLM. For documents, pair a page with an edited digit, unit, or cell value and check whether the answer follows the edit. For video, keep prompt and frame budget fixed and reverse two events. For audio-language models, include both transcription and questions answerable only from the waveform. Text overlap alone can hide loss of acoustic information. [VLMEvalKit][vl-eval] · [Qwen2-Audio report][audio] · [waveform-dependence study][audio-case]
4. **Extend the ablation by component.** Start with high-precision tower and projector plus a quantized decoder. Then compare tower-only, projector-only where exportable, and the combined export with the identical baseline. For MoE models, also track expert routing by modality and ensure calibration exercises the experts used by image-heavy inputs. The upstream Qwen GPTQ example runs real images through the processor, targets decoder layers during sequential calibration, and skips visual modules. Use that example when building the first custom checkpoint. [Runnable multimodal calibration example][mm-recipe] · [VEQ][veq]

| Workload slice | Score | Serving measurements to retain |
|---|---|---|
| OCR, IDs and totals | Exact match, digit or character error, unit correctness | Resolution, visual-token count, preprocessing and encoder time |
| Charts and tables | Numeric accuracy using a declared tolerance, row/column grounding | TTFT split by visual-token bucket and decoder prefill time |
| Visual reasoning or video | Choice accuracy, counterfactual consistency, temporal-order accuracy | Frame count, encoder time, decoder ITL, peak memory |
| Speech and nonverbal cues | Word error rate plus an acoustic-only task such as event or speaker-change detection | Audio duration, encoder real-time factor, TTFT and generation rate |

For timing, control multimodal encoder/processor caches separately from the language prefix cache. A warm run with duplicate images can avoid encoding entirely. Run cold unique media first, then a declared reuse workload. Log queue wait and preprocessing separately where supported. A faster decoder with unchanged OCR accuracy can still be an unattractive trade if the user waits mainly for image ingestion. [Multimodal cache controls][engine] · [VLM evaluation toolkit][vl-eval]

## 5. Research survey

### Weights and activation computation

| Read | Technical idea | What to look for in a reproduction |
|---|---|---|
| [LLM.int8()][llmint8] (2022) | A small set of recurring activation features dominates quantization error. Compute those contributions at higher precision and the bulk in INT8. | At what model size, outlier threshold and batch shape does the extra path pay off? |
| [GPTQ][gptq] (2022 preprint) and [AWQ][awq] (2023 preprint, MLSys 2024) | GPTQ approximately minimizes layer reconstruction error using calibration curvature and compensates unrounded weights. AWQ uses activation statistics to rescale salient **weight channels** before low-bit rounding. Its standard weight-only path keeps activations at 16 bits. | Use the same base model, group size, calibration budget and linear kernel. Measure layer-output error and task accuracy. TinyChat’s reported speedup has a Hugging Face FP16 baseline. |
| [SmoothQuant][smooth] (2022 preprint, ICML 2023) | In $XW$, a diagonal transform gives $(XS^{-1})(SW)$. It moves difficulty from activation outliers into easier-to-quantize weights, enabling W8A8 INT8 GEMMs. | Inspect both input and weight ranges after smoothing. Compare dense prefill against an optimized 16-bit baseline. |
| [Marlin][marlin] and [QServe][qserve] (2024 preprints) | Marlin schedules packed weight loads, unpacking and FP16×INT4 computation to exploit weight bandwidth. QServe combines W4A8KV4, progressive weight quantization, weight reordering, and fused attention. | Marlin reports near-ideal weight-kernel acceleration up to roughly 16–32 token rows on its tested shapes. QServe measures server throughput against TensorRT-LLM on specified A100/L40S workloads. Replicate each denominator. |
| [QuaRot][quarot] and [SpinQuant][spin] (2024 preprints) | An orthogonal change of basis spreads concentrated outliers across coordinates. QuaRot exploits transformer invariances. SpinQuant learns rotations to reduce the post-quantization loss. | Which rotations can be folded into weights offline? Measure online transforms, weight and activation operands, KV choices, and quality on the intended model. |
| [QuIP#][quip] (ICML 2024) and [MXCode][mxcode] (2026 preprint) | QuIP# combines incoherence processing with lattice codebooks for very low bit rates. MXCode reconstructs native MXFP4 operands from codebook indices, letting storage precision differ from compute precision. | Count codebooks/scales and time lookup. MXCode reports about half the **model-load memory** of native FP4 with near-native-FP4 serving throughput for its Qwen3-235B GB300 experiment. |
| [NVFP4 format][nvfp4] (2025) and [Four Over Six][four-six] (2025 preprint) | Block-scaled FP4 maps operands to a native Blackwell path. Four Over Six can use a smaller representable maximum for selected blocks, trading clipping against finer steps for more numerous values. | Compare with block FP8 on the **same** Blackwell GPU. Record the exact block scale, exceptions, packed size, and attention/KV precision. |

Write the layer error as $X(W-\hat W)$ with weights in `[input, output]` layout. If an input feature is frequently large, a small rounding error in the corresponding row of $W$ can contribute disproportionately to output error. GPTQ accounts for input correlations through an approximate second-order model. AWQ uses activation-informed channel scaling. SmoothQuant uses a related invariance to make the **activations themselves** easier to quantize. The notebook’s held-out layer error drops from 0.089 to 0.058 on a deliberately outlier-heavy example. A change in your model’s accuracy still needs a downstream evaluation. [GPTQ][gptq] · [AWQ][awq] · [SmoothQuant][smooth]

### KV cache and attention kernels

For a query $q$, attention first scores keys with $qK^\top/\sqrt d$, applies softmax, then mixes values with those probabilities. Key error can move probability mass between tokens. Value error changes what a chosen token contributes. The two errors can merit different axes, bit budgets, or treatment of recent tokens. In CPU lab 3, changing only V leaves the score and probability distribution unchanged while the final attention output changes. [KIVI][kivi] · [KVQuant][kvquant]

| Read | Design choice | Serving question |
|---|---|---|
| [KIVI][kivi] and [KVQuant][kvquant] (2024) | KIVI uses channel-wise keys, token-wise values, and a recent full-precision residual window in its two-bit approach. KVQuant explores pre-RoPE key quantization, nonuniform levels and separately stored outliers. | How many live bytes go to recent tokens, outliers, scales and pages? Can the decoder consume the layout directly? |
| [TurboQuant paper][turbo] (2025 preprint, ICLR 2026) and [Google’s article][turbo-blog] | Random rotation makes coordinates statistically easier to quantize. The MSE variant uses scalar quantization after rotation. The inner-product variant adds a one-bit sketch of the residual to debias a dot-product estimate. | The paper reports parity on its evaluated KV tasks at an **average 3.5 bits/channel**. Google’s **up to 8×** on H100 times attention-logit computation with four-bit keys against a **32-bit** key baseline. Measure the full attention, then the server. |
| [SAW-INT4][saw] (2026 preprint) | Uses token-wise INT4 and a block-diagonal Hadamard rotation, with a fused write into a paged cache. The authors compare against simpler and more elaborate quantizers under paging and fusion constraints. | Does rotation recover accuracy at the same concurrency and throughput as plain INT4? Include the cost of appending K/V during prefill. |
| [FOSCAR][foscar] (November 2026 preprint) | Moves affine scale/offset operations to the query operand or output where possible. Warp-specialized kernels reduce the instructions required to feed packed KV to tensor cores. | Its H100 INT4 kernel reports **1.71×** geometric-mean speedup over TensorRT-LLM FP8. On B200 the INT4 kernel is **1.00×** against TensorRT-LLM NVFP4. Hardware and comparator change the conclusion. |
| [Fast 4-bit KV on Hopper, v2][hopper-full] (November 2026 preprint) | Pipelines TMA loads with unpacking, feeds decoded operands from registers, and adds accuracy protections for keys, initial tokens, and layer 0. | This is the supplied arXiv paper. Reproduce its H200 plugin experiment or its bare-kernel experiment under the corresponding baseline. See the result below. |
| [NVFP4-MLA][mla] (November 2026 preprint) | Co-designs the latent cache, block orientation, selected residuals, and both attention multiplies. The MLA representation lets the paper ask a different question from full-attention GQA. | It reports **3.20×** cache compression vs BF16 MLA on DeepSeek-R1. Its kernel and disaggregated-serving speedups are on NVIDIA Rubin. Treat those as hardware-specific research results. |

**Two “TurboQuant” runs can exercise different algorithms.** The vLLM 0.30 implementation documents rotated scalar-quantized keys, uniformly quantized values, and omission of the QJL residual stage. To study its four-bit preset, use the baseline text checkpoint with `--kv-cache-dtype turboquant_4bit_nc --attention-backend TURBOQUANT`. Compare against the best default BF16 and FP8 attention backends as a deployment comparison. Record the backend change. The resulting measurement applies to the vLLM preset. To test the paper’s estimator, reproduce its specified variant and bit budget. [Versioned vLLM source][turbo-vllm] · [supported presets][backends] · [original algorithm][turbo]

**What the November Hopper result establishes.** On H200 with vLLM 0.33.0 and Llama-3.1-8B, the authors report **1.12–1.64× faster decode steps** than FlashInfer FP8 at batch sizes of at least eight. Batch one was close to parity. The same cache budget held **1.63× as many tokens**. At 120K tokens their serving path lost about **15 points** versus BF16 KV on the reported long-context test. The v2 correction identifies the higher admitted request rate as a 600-second burst from an empty cache. Sustained request-rate gain remains unestablished. The paper’s plugin, hardware and model should be pinned separately from the Qwen teaching lab. [Versioned paper][hopper-full] · [authors’ code and supported shapes][hopper-code]

### Multimodal models

| Read | Contribution | Experiment it motivates |
|---|---|---|
| [Q-VLM][qvlm] (NeurIPS 2024) | Uses activation entropy to group dependent layers for calibration and includes the visual encoder. The authors measured a 1.44× generation speedup on their 13B LLaVA setup. | Time image encoding, prefill and generated tokens independently. Compare adjacent-block reconstruction with independent layer rounding. |
| [MBQ][mbq] (CVPR 2025) | Weights calibration errors according to differing sensitivities of language and visual tokens. It also provides a fused W3A16 implementation. | Compare text-only, mixed, and modality-balanced calibration with fixed evaluation data. Its reported 1.4× is on LLaVA-OneVision-7B and an RTX 4090 for the W3A16 implementation. |
| [Component sensitivity study][vl-sensitivity] (2026 preprint) and [VEQ][veq] (ICML 2026) | The first measures precision changes across vision model, connector and LLM. VEQ uses expert activation frequencies and modality affinity during MoE calibration. | Sweep component precision independently and inspect failure slices by modality and routed expert. Parameter count alone is a weak proxy for sensitivity. |
| [Rethinking PTQ for large VLMs][rrq] (November 2026 preprint) | Rotate-and-Refine Quantization combines local Hadamard transforms with groupwise quantization and group-aware execution. Its eight-task study attributes many low-bit failures to outliers consuming a shared range. | Inspect the fraction of zeros and clipped values by modality before and after rotation. Check whether aggregate gains survive OCR, numerics and image-heavy workloads. |
| [Qwen2-Audio case study][audio-case] (2026 preprint) | Finds that allocations selected by text translation can affect a waveform-dependent emotion task differently at the same nominal precision. | Evaluate an acoustic-only endpoint alongside transcription or translation. Pair accuracy with the runtime’s actual packed implementation. |

**Open research questions.** Which cache schemes preserve both long-context retrieval and long generated reasoning under continuous batching? Can an exporter choose layer, head, modality and expert precisions subject to the kernels the serving engine actually has? How often does compression improve user latency by keeping a prefix resident, even when per-token decode changes little? These are testable with a quality suite stratified by context, a cache-reuse trace, and side-by-side kernel and server measurements. [Hopper experiments][hopper-full] · [VEQ][veq] · [NVIDIA KV reuse case study][nv-kv]

## 6. Engineering resources

| Goal | Open-source library or engineering read | Start here |
|---|---|---|
| Quantize a checkpoint for vLLM | [LLM Compressor][compressor] | Use the [W4A16 GPTQ walkthrough][gptq-howto] or [Qwen VLM calibration code][mm-recipe]. Inspect saved targets, exceptions, and scales. |
| Compare serving engines | [vLLM quantization][vllm-quant] and [SGLang quantization][sglang] | Hold checkpoint, tokenizer, workload and GPU fixed. Record the selected attention and linear kernels. Check SGLang’s [KV implementation notes][sglang-kv] separately. |
| Run a native NVIDIA FP4 comparison | [Model Optimizer][modelopt] and [TensorRT-LLM][trt] | Model Optimizer calibrates/exports. TensorRT-LLM executes compatible paths. Read the [NVFP4 format walkthrough][nvfp4] and [KV prefix-reuse study][nv-kv] together. |
| Read the kernels | [Marlin][marlin-code], [FlashInfer][flashinfer], [OmniServe/QServe][omniserve], [kv4-hopper][hopper-code] | Trace packed weights or a cache page from its HBM layout through scale application to the tensor-core operands. Inspect the benchmark shapes first. |
| Build a local or edge baseline | [llama.cpp][llamacpp], [bitsandbytes][bnb], [torchao][torchao] | llama.cpp supports GGUF and mixed low-bit tensor types. bitsandbytes provides quick Transformers baselines including NF4. torchao exposes PyTorch-native quantization and QAT. Treat checkpoint loading, model fit, and production throughput as separate measurements. |
| Understand practical accuracy and latency | [Hugging Face’s KV cache article][hf-kv] and [vLLM’s FP8 attention blog][vllm-fp8] | The former explains a residual high-precision cache. The latter reports **14.9%** higher output throughput for Llama-3.1-8B on a single H100 at concurrency eight, roughly 20K input and 2K output tokens, FP8 vs BF16 KV. Read its calibration settings before transferring the result. |
| Test deployed behavior | [LM Evaluation Harness][lm-eval], [RULER][ruler], [VLMEvalKit][vl-eval] | Use the first for text, the second for length-sensitive tasks, and the third for images/video. Keep a paired workload from your own application alongside public scores. |

### A capstone for H100 and B300

On H100, complete A–D for Qwen3-8B and plot **sustained SLO-compliant requests/s against input length** for the configurations that pass the same quality gate. Profile one point on either side of the weight-to-attention bottleneck shift. On B300, repeat the matched BF16/FP8 comparisons before adding a supported NVFP4 checkpoint and runtime. Record scale format, operand dtype and kernel selection. If the gain appears only with repeated prefixes, rerun cold and warm traces and compare cache hit rates. For a VLM, repeat with fixed visual-token buckets and OCR accuracy. This produces a deployment decision for a particular model and traffic mix, plus a concrete explanation for the observed gain.

| Record for each run | Minimal evidence |
|---|---|
| Identity | GPU and memory, driver/CUDA, engine version, model/tokenizer revision, TP size, backend, cache block size, precision and scale scheme |
| Load | Input/output length distributions, visual tokens or media duration, concurrency/arrival rate, prefix and encoder cache policy, warm-up and measurement window |
| Quality | Task and sample count, baseline and candidate scores, paired deltas and intervals, largest regression slice |
| Performance | TTFT/ITL/TPOT percentiles, completed output tokens/s, sustained SLO goodput, queue and errors, KV token capacity, peak memory |

**Evidence boundary.** The notebook’s synthetic CPU experiments were executed. The model configuration, GPU commands and paper results were checked against primary sources. GPU comparisons in this guide are proposed experiments or measurements attributed to their authors.

[ollie]: https://ollie.academy/curated/efficient-ml-2026/quantization
[ollie2]: https://ollie.academy/curated/efficient-ml-2026/quantization-ptq-qat
[mit-video]: https://www.youtube.com/watch?v=Qg_3N8pdK9s
[awq]: https://arxiv.org/abs/2306.00978
[gptq]: https://arxiv.org/abs/2210.17323
[llmint8]: https://arxiv.org/abs/2208.07339
[smooth]: https://arxiv.org/abs/2211.10438
[marlin]: https://arxiv.org/abs/2408.11743
[qserve]: https://arxiv.org/abs/2405.04532
[quarot]: https://arxiv.org/abs/2404.00456
[spin]: https://arxiv.org/abs/2405.16406
[quip]: https://arxiv.org/abs/2402.04396
[mxcode]: https://arxiv.org/abs/2611.00403
[four-six]: https://arxiv.org/abs/2512.02010
[nvfp4]: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
[kivi]: https://arxiv.org/abs/2402.02750
[kvquant]: https://arxiv.org/abs/2401.18079
[turbo]: https://arxiv.org/abs/2504.19874
[turbo-blog]: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
[turbo-vllm]: https://docs.vllm.ai/en/v0.30.0/api/vllm/model_executor/layers/quantization/turboquant/
[saw]: https://arxiv.org/abs/2604.19157
[foscar]: https://arxiv.org/abs/2611.09722
[hopper-full]: https://arxiv.org/html/2611.30027v2
[hopper-code]: https://github.com/thomaszhang2661/kv4-hopper
[mla]: https://arxiv.org/abs/2611.18972
[qvlm]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/cffbaf4f47546ece96bb42c0edda40ee-Abstract.html
[mbq]: https://arxiv.org/abs/2412.19509
[vl-sensitivity]: https://arxiv.org/abs/2601.15287
[veq]: https://proceedings.mlr.press/v306/qin26d.html
[rrq]: https://arxiv.org/abs/2611.32096
[audio]: https://arxiv.org/abs/2407.10759
[audio-case]: https://arxiv.org/abs/2609.26823
[text-card]: https://huggingface.co/Qwen/Qwen3-8B
[text-base]: https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
[text-awq]: https://huggingface.co/Qwen/Qwen3-8B-AWQ/blob/main/config.json
[text-fp8]: https://huggingface.co/Qwen/Qwen3-8B-FP8/blob/main/config.json
[vl-base]: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
[vl-awq]: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/blob/main/config.json
[hub]: https://huggingface.co/docs/huggingface_hub/en/guides/download
[vllm-release]: https://pypi.org/project/vllm/0.30.0/
[install]: https://docs.vllm.ai/en/v0.30.0/getting_started/installation/gpu/
[engine]: https://docs.vllm.ai/en/v0.30.0/configuration/engine_args/
[bench-doc]: https://docs.vllm.ai/en/v0.30.0/cli/bench/serve/
[backends]: https://docs.vllm.ai/en/v0.30.0/design/attention_backends/
[kv-doc]: https://docs.vllm.ai/en/v0.30.0/features/quantization/quantized_kvcache/
[awq-impl]: https://docs.vllm.ai/en/v0.30.0/api/vllm/model_executor/layers/quantization/auto_awq/
[vllm-quant]: https://docs.vllm.ai/en/stable/features/quantization/
[vllm-fp8]: https://vllm.ai/blog/2026-04-22-fp8-kvcache
[mm-inputs]: https://docs.vllm.ai/en/v0.30.0/features/multimodal_inputs/
[compressor]: https://github.com/vllm-project/llm-compressor
[gptq-howto]: https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w4a16/
[mm-recipe]: https://github.com/vllm-project/llm-compressor/blob/main/examples/multimodal_vision/qwen_2_5_vl_example.py
[sglang]: https://docs.sglang.io/docs/advanced_features/quantization
[sglang-kv]: https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx
[modelopt]: https://github.com/NVIDIA/Model-Optimizer
[trt]: https://github.com/NVIDIA/TensorRT-LLM
[nv-kv]: https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/
[marlin-code]: https://github.com/IST-DASLab/marlin
[flashinfer]: https://github.com/flashinfer-ai/flashinfer
[omniserve]: https://github.com/mit-han-lab/omniserve
[llamacpp]: https://github.com/ggml-org/llama.cpp
[bnb]: https://github.com/bitsandbytes-foundation/bitsandbytes
[bnb-dtypes]: https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes
[qlora]: https://arxiv.org/abs/2305.14314
[gguf]: https://huggingface.co/docs/hub/en/gguf
[torchao]: https://github.com/pytorch/ao
[qat]: https://pytorch.org/blog/quantization-aware-training/
[hf-kv]: https://huggingface.co/blog/kv-cache-quantization
[lm-eval]: https://github.com/EleutherAI/lm-evaluation-harness
[ruler]: https://github.com/NVIDIA/RULER
[vl-eval]: https://github.com/open-compass/VLMEvalKit
