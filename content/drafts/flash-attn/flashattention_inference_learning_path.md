# FlashAttention for LLM Inference Learning Path
https://chatgpt.com/g/g-p-6abee9bfe14081919be05ae5c8ccd8e8-llm-inference/c/6abee609-67c0-8329-913b-59320ef0268b

Prepared for Ryan on October 1, 2026. This course builds on your PMPP study, CuTe DSL and GEMM work, and Mini-SGLang implementation. Use CuTe DSL for the main kernel projects, PyTorch for numerical references, and Triton as a readable comparison. Use Qwen3-8B for regular model experiments and Qwen3-32B for selected scaling experiments.

The central goal is to explain, implement, profile, and integrate attention for real inference workloads. That requires the FlashAttention papers plus decode parallelism, GQA, KV-cache layouts, numerical validation, and serving integration. The proposed schedule is 14 weeks at approximately 8–10 hours per week. Advance by the checkpoints; implementing a complete production FA3 or FA4 kernel can take substantially longer. The projects below intentionally isolate individual mechanisms.

The study sequence is: online softmax and FA1, a fused forward kernel and FA2, inference semantics and GQA, split-KV decoding, paging and FlashInfer, shared prefixes, Hopper and FA3, quantization, Blackwell and FA4, then a model-serving capstone. Backward kernels are an optional extension after this inference course.

**What changes between prefill and decoding**

Let B be batch size, M query length, L visible KV length, Hq query-head count, Hkv KV-head count, and d head dimension. The following table describes attention work, not the entire transformer forward pass.

| Workload | Typical shape | Main question to investigate |
|---|---|---|
| Fresh prompt prefill | M = L, many query tokens | How can tiles reuse K/V while avoiding the full score and probability matrices? |
| Incremental or chunked prefill | 1 < M < L | How should queries attend to a cached prefix plus their causal portion of the new chunk? |
| Autoregressive decode | M = 1 | How can enough GPU work be exposed while reading the KV cache efficiently? |
| Speculative verification | A short sequence or tree of queries | Which query positions may attend to which draft tokens, and which kernel mapping fits the short query dimension? |
| Shared-prefix batch decode | Different queries, partly shared KV | Can shared KV loads serve multiple requests without changing attention semantics? |

Prefill often rewards tensor-core utilization and data reuse. Decode can be limited by memory bandwidth, launch overhead, or insufficient parallelism. GQA, context length, batch size, and short multi-token queries can change that balance. These are hypotheses to check for each workload, rather than universal classifications. The [Flash-Decoding article](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) and [FlashInfer introduction](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html) explain the transition.

FlashAttention avoids storing the dense attention matrix; dense prefill still performs quadratic arithmetic in sequence length. It also leaves the model's KV cache necessary during decoding. [FA1](https://arxiv.org/abs/2205.14135) establishes the memory-traffic optimization; [MQA](https://arxiv.org/abs/1911.02150) and [GQA](https://arxiv.org/abs/2305.13245) address how many KV heads the model maintains.

**The algorithmic evolution**

| Milestone | What to understand | Why it belongs in an inference course |
|---|---|---|
| Online normalizer, 2018 | Maintain a running maximum and a rescaled normalization sum. | Makes a streaming softmax possible. |
| FlashAttention, 2022 | Tile attention and keep intermediate work on chip. | Establishes the fused forward computation used in prefill. |
| FlashAttention-2, 2023 | Reduce scalar work, expose query-tile parallelism, and assign query rows to warps. | Teaches efficient prefill execution and why this mapping needs adaptation for M = 1. |
| MQA and GQA, 2019 and 2023 | Several query heads share KV heads. | Changes cache size, memory traffic, and opportunities for packing queries. These are model architectures. |
| PagedAttention, 2023 | Address KV through logical-to-physical blocks. | Connects attention to cache allocation, fragmentation, and sharing in a serving system. |
| Flash-Decoding, 2023 | Split the KV sequence across GPU work units and merge partial attention states. | Exposes parallel work when the query sequence is short. |
| Cascade and Hydragen, 2024 | Separate shared-prefix and unique-suffix work, then combine the results. | Makes shared KV useful for bandwidth and computation reuse. |
| FlashAttention-3, 2024 | Overlap memory movement, matmul, and softmax on Hopper; study low-precision execution. | Teaches asynchronous kernel design, followed by decode-specific adaptations. |
| FlashInfer paper, 2025 | Combine attention templates, cache representations, and scheduling. | Shows the interface between kernels and dynamic serving workloads. |
| FlashAttention-4, 2026 | Redesign Blackwell pipelines around faster tensor cores and slower-scaling surrounding resources. | Extends performance reasoning to TMEM, exponential throughput, and specialized decode pipelines. |

This is a set of related developments, not a single sequence of replacement libraries. A paged KV layout can be consumed by a FlashAttention-style kernel. FlashInfer is an inference attention engine and kernel library, not another numbered FlashAttention paper. The original papers and author writeups are linked in the reading sequence below.

**Two derivations to do before kernel optimization**

First derive a streaming attention state for one query row. Incorporate scaling and the attention mask in the score s_j. For a visited set of keys, maintain:

```text
m = max_j(s_j)
l = sum_j exp(s_j - m)
u = sum_j exp(s_j - m) * v_j
output = u / l
```

For two disjoint sets A and B evaluated with the same query, merge their states:

```text
m = max(m_A, m_B)
a = exp(m_A - m)
b = exp(m_B - m)
l = a * l_A + b * l_B
u = a * u_A + b * u_B
output = u / l
```

The same algebra supports serial streaming through tiles and parallel reduction across KV partitions. In real arithmetic, it is independent of the reduction tree; floating-point rounding can change with the order. Define a separate empty-state rule so a pair of empty or fully masked states never evaluates negative infinity minus negative infinity. Read the [online-normalizer paper](https://arxiv.org/abs/1805.02867) and the [Cascade article](https://flashinfer.ai/2024/02/02/cascade-inference.html) for the foundations and compositional formulation.

Then derive a first-order decode roofline. Assume dense attention, one query token per request, equal K/V head dimension d, s bytes per KV element, and ideal reuse across GQA query heads. Ignore query/output traffic, scales, metadata, and temporary buffers for this estimate:

```text
attention matmul FLOPs ≈ 4 * B * Hq  * L * d
KV bytes              ≈ 2 * B * Hkv * L * d * s
arithmetic intensity  ≈ 2 * (Hq / Hkv) / s FLOPs per byte
```

For BF16 with ordinary multi-head attention, this estimate is about 1 FLOP per byte. With eight query heads per KV head, ideal reuse raises it to about 8. Independent-request batching scales both work and KV bytes, so it does not automatically raise this attention-specific intensity. Packing query heads, reusing shared prefixes, or processing more queries per KV set creates different reuse opportunities. This is our simplified derivation; [FlashInfer section 2](https://arxiv.org/html/2501.01005v2) discusses the general intensity and composition arguments. Measure actual traffic because caches, redundant loads, and split workspace can change the result.

**The core reading sequence**

Read the forward algorithms and implementation diagrams closely. Initially skim backward derivations and training benchmark sections. Each reading should produce an annotation explaining the removed bottleneck, the new bottleneck, and the workload assumptions.

| Order | Source | Reading target |
|---|---|---|
| 1 | [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), Milakov and Gimelshein, 2018 | Derive stable online normalization without looking at the pseudocode. |
| 2 | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), 2022 | Understand the tiling argument and where intermediate matrices would otherwise live. |
| 3 | [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), 2023 | Study forward algorithm 1 and sections 3.1–3.3; distinguish inter-block parallelism from intra-block warp ownership. |
| 4 | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150), 2019, and [GQA](https://arxiv.org/abs/2305.13245), 2023 | Understand the architectural source of smaller KV caches. |
| 5 | [Flash-Decoding for long-context inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html), 2023 | Study KV partitioning, local outputs, and the final normalization-aware reduction. This author article is the primary explanatory source. |
| 6 | [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), 2023 | Separate physical allocation from logical token order; inspect sharing and block tables. |
| 7 | [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005), 2025 | Read sections 2 and 3, then the appendix on head-group fusion. Trace cache representation, compute, and runtime scheduling. |
| 8 | [Cascade Inference](https://flashinfer.ai/2024/02/02/cascade-inference.html), 2024, and [Hydragen](https://arxiv.org/abs/2402.05099), 2024 | Study shared-prefix decomposition and reuse. |
| 9 | [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608), 2024, and [author walkthrough](https://tridao.me/blog/2024/flash3/) | Draw the producer/consumer dependencies and overlapping matmul/softmax timeline. |
| 10 | [Optimizing AI Inference at Character.AI, Part Deux](https://blog.character.ai/optimizing-ai-inference-at-character-ai-part-deux-2/), 2024 | Follow query-head packing and fused INT8 dequantization; inspect how packing interacts with split-KV. |
| 11 | [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451), 2026, and [author walkthrough](https://tridao.me/blog/2026/flash4/) | Prioritize forward-pass section 3.1, scheduling, and CuTe DSL; study backward-specific techniques later. |
| 12 | [S/P ping-pong for FlashAttention-4 decode](https://research.colfax-intl.com/optimization-diaries-s-p-ping-pong-for-flashattention-4-decode/), September 7, 2026 | Explain why the prefill pipeline has a decode bubble and how alternating TMEM slots can remove it. |

**Implementation tutorials and code to keep open**

| Resource | Recommended use |
|---|---|
| [Triton Fused Attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) | A readable implementation of the FA2 algorithm. Trace the forward loop before examining architecture-specific branches. |
| [NVIDIA CuTe DSL FA2 example](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/ampere/kernel/attention/flash_attention_v2.py) | The official bridge from CuTe GEMM to attention. It targets Ampere SM80; adapt target-specific details for your GPU rather than assuming universal compatibility. |
| [A Case Study in CUDA Kernel Fusion](https://arxiv.org/abs/2312.11918), Bikshandi and Shah | A detailed bridge to Hopper: layouts, back-to-back GEMMs, online softmax, TMA, WGMMA, and resource tradeoffs. |
| [FlashInfer KV-cache layout tutorial](https://docs.flashinfer.ai/tutorials/kv_layout.html) | Learn ragged tensors, page indexing, last-page lengths, and cache layouts before implementing paged attention. |
| [Official FlashAttention repository](https://github.com/Dao-AILab/flash-attention) | Trace interface dispatch, mask/softmax helpers, forward mainloop, KV-split combine, and scheduling. Read the selected backend at a pinned commit. |
| [SGLang attention backends](https://docs.sglang.io/docs/advanced_features/attention_backend) and [FlashInfer backend source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/flashinfer_backend.py) | Follow request metadata into the kernel call. Check the actual selected backend and its support matrix. |
| [FlexAttention plus FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) | Learn how score and mask customization reaches an optimized kernel; use after the core course. |

The live repositories evolve. Record the commit, dependency versions, GPU, and relevant compile options for each experiment so later results remain comparable.

**Week 1 — Streaming attention and a trusted reference**

Read the online-normalizer paper and FA1's forward algorithm. Write a dense PyTorch reference with explicit scaling and masking, then an independently structured streaming version. Start with tiny FP64 tensors; use larger FP32 cases once the algebra agrees. Keep these references independent of the GPU implementation.

Experiment with random chunk sizes and several reduction trees. Include one valid key, increasing score magnitudes, large negative logits, and empty partitions. Track m, l, and u for a hand-computable example.

Checkpoint: derive the merge from the definition of softmax and explain why ordinary averaging of independently normalized chunk outputs is wrong. Save a notebook and a short explanation of the invariants.

**Week 2 — A fused forward kernel in CuTe DSL**

Read the Triton forward loop and the NVIDIA CuTe FA2 example. Build a limited prefill kernel with a fixed head dimension, equal query/KV lengths, and no dropout. Start with a simple supported MMA path and explicit synchronization. Add causal masking after the unmasked kernel is correct.

Map the score tile to the threads that perform row reductions, then map probabilities to the layout needed by the second GEMM. Draw where Q, K, V, scores, normalization statistics, and output accumulators reside.

Checkpoint: no full attention matrix is written to device memory; outputs agree with the reference under a justified dtype-specific error budget. Record baseline latency and resource usage, including any register spills.

**Week 3 — FA2 work partitioning and prefill performance**

Study the forward portions of FA2 sections 3.1–3.3. Annotate the grid mapping for batch, head, and query tile. Explain the difference between warps dividing query rows and warps dividing contributions to the same output rows. Avoid confusing FA2's intra-block partitioning with inference split-KV across thread blocks.

Sweep a small number of query/KV tile shapes and warp counts. Predict which change should reduce communication or improve occupancy, then profile it. Keep the numerator unnormalized through the loop and normalize at the end.

Checkpoint: explain one improvement and one regression using GPU evidence. Plot performance by query length and head dimension, with causal and noncausal work counted consistently.

**Week 4 — Inference semantics and GQA**

Read MQA/GQA and the attention API contracts. Add a cached prefix, unequal query/KV lengths, multiple KV heads, and a KV append path. In your kernel, share KV heads through indexing and reuse; explicit head repetition is acceptable only in a small correctness reference.

For a contiguous cache containing P prior tokens and M new tokens, new query i may attend through key P+i. Test that a full causal prefill matches repeated one-token decoding and multiple chunk sizes with the same input tokens and positional treatment.

Checkpoint: verify cache positions, RoPE application, head mapping, and rectangular masks independently. PyTorch SDPA documents upper-left causal alignment for nonsquare masks, so a bare is_causal flag is not a sufficient cached-prefix oracle. Use an explicit mask derived from absolute positions. See the [SDPA documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html).

**Week 5 — Split-KV decoding**

Read the Flash-Decoding article. Implement a two-stage decode path: partial attention over KV partitions, followed by a normalization-aware merge. Reuse the Week 1 state algebra. Return either m/l/u or an output plus consistently defined log-sum-exp statistics.

Sweep split counts such as 1, 2, 4, 8, and 16 for small and larger batches. Account for partial-result workspace, the reduction kernel, and launches. Test odd context lengths and partitions with no valid keys.

Checkpoint: identify workloads where splitting helps and where it loses. Explain the crossover using available parallelism and overhead. The goal is a measured dispatch rule, not a maximum split count.

**Week 6 — Paged KV storage**

Read PagedAttention and the FlashInfer layout tutorial. Implement a paged cache with logical-to-physical block lookup and per-request lengths. Start with page allocation outside the timed kernel. Preserve the same mathematical reference by gathering a contiguous cache only for validation.

Randomize physical page order. Test a partially filled last page, appends across page boundaries, different lengths in the same batch, and reused physical pages for a read-only shared prefix. Define ownership before adding writable shared tails.

Checkpoint: storage layout changes leave logical attention unchanged. Report both latency and allocated memory; a page format can improve capacity even when a particular kernel benchmark is slower.

**Week 7 — FlashInfer and runtime scheduling**

Read the FlashInfer paper's design sections and inspect its current prefill/decode APIs. Use its paged wrappers as a production comparison. Trace the separation between planning metadata and executing attention.

Benchmark ragged request lengths, changing active batches, and CUDA Graph replay where supported. Time planning separately, then include its real frequency in a complete attention-path measurement. Check workspace lifetime and whether metadata or tensor addresses must stay stable during replay.

Checkpoint: explain the path from request lengths and page indices to scheduled GPU tiles. Establish a reproducible comparison against your own kernel with matched masks, cache dtype, layout, and output semantics.

**Week 8 — Query packing, shared prefixes, and the first integration**

Read the query-packing portion of the Character.AI article, then Cascade and Hydragen. First pack query heads that share a KV head. Then create a shared-prefix experiment that computes prefix and unique-suffix states separately and merges them.

Distinguish storage reuse from computation: cached K/V may be shared across requests, but attention output depends on the current query. Grouping different queries against a shared prefix can reuse KV loads; it does not justify reusing an old query's attention output.

Checkpoint: measure the effect of packing with and without KV splitting and vary shared-prefix length. Integrate a correct backend into your Mini-SGLang model path using Qwen3-8B. The first milestone is a working, instrumented inference path with clear workload limits.

**Week 9 — Hopper primitives and synchronization**

Read the Hopper kernel-fusion case study, then the hardware and scheduling parts of the FA3 walkthrough. Use an H100/H200 environment for these experiments. Trace a TMA transfer, producer/consumer handoff, WGMMA issue, and completion before buffer reuse.

Draw one pipeline iteration with buffer ownership and barrier phases. Add or instrument one overlap mechanism in a small attention experiment. Test enough iterations to cross buffer wraparound and include short tails.

Checkpoint: explain which dependencies are mathematical and which are synchronization requirements. Demonstrate correctness before comparing overlapped and serialized versions.

**Week 10 — FA3 as an inference kernel**

Study how FA3 overlaps matmul and softmax. Compare prefill and short-query shapes while tracing query-head packing and split-KV. Reuse a mature implementation for the full pipeline, and isolate one tuning decision such as tile size, packing, or split count.

Use profiler traces to explain where overlap is actually achieved. A high prefill TFLOP/s result does not establish efficient one-token decoding; report those workloads separately.

Checkpoint: produce one annotated execution timeline and a small dispatch table supported by measured results. Explain why the preferred configuration changes as M, B, and the GQA ratio change.

**Week 11 — Numerical behavior and low-precision KV**

Read FA3's low-precision discussion and Character.AI's dequantization design. Separate storage precision, MMA operand precision, accumulator precision, softmax statistics, and output precision. Quantized KV storage and low-precision arithmetic address different costs.

Keep numerical evaluation throughout the course, with a deeper audit this week. Compare BF16/FP16 baselines before attempting FP8 or INT8. If you add cache quantization, include scales, cache-update work, and fused or separate dequantization in the measurement boundary.

Checkpoint: explain where error enters and measure kernel error and teacher-forced model-logit differences on identical token inputs. An isolated maximum relative error, especially near zero, does not establish model degradation. Record task quality or perplexity when evaluating a lower-precision model path; compare latency under the same quality requirement.

**Week 12 — FA4 and Blackwell forward attention**

Read FA4 forward-pass section 3.1, scheduling, and the author walkthrough. Use B200/B300 hardware for TMEM/tcgen05 experiments, checking support in your pinned kernel version. Draw the lifetimes of score, probability, and output tiles across SMEM, registers, and TMEM.

Build a resource model for a tile: matmul work, exponential work, data movement, and synchronization. Inspect conditional softmax rescaling and the exponential implementation without changing numerical behavior casually. Reproduce one limited parameter study or ablation from an existing implementation.

Checkpoint: identify the active bottleneck from evidence rather than assuming tensor-core throughput dominates. Separate forward optimizations from FA4's backward-specific 2-CTA and atomic-reduction techniques.

**Week 13 — FA4 decode specialization**

Read Colfax's September 2026 S/P ping-pong article and inspect its linked implementation change. The article explains how decode's small query dimension leaves an overlap opportunity that the prefill schedule does not exploit.

Reproduce the before/after comparison at the linked revision, or study equivalent supported configurations if the code has moved. Trace alternating score/probability TMEM slots and the barrier phases controlling reuse. Compare single-token and short multi-token queries, relevant head dimensions, and multiple context lengths.

Checkpoint: explain the dependency removed and confirm that no needed dependency was lost. Treat the article's reported gain as a result for its specified configurations, not a speedup target for every GPU or workload.

**Week 14 — Serving capstone and research report**

Complete a replaceable attention backend in Mini-SGLang, then trace how the equivalent integration works in SGLang. Use Qwen3-8B for correctness and everyday experiments; use Qwen3-32B for selected scaling cases within the available memory budget. Preserve model weights, tokenization, masks, and scheduling settings when comparing kernels.

Run separate prefill, decode, and mixed-serving experiments. Measure TTFT, inter-token latency, throughput at a stated concurrency or request rate, and allocated KV memory. Use a fixed workload and warm-up procedure. Include the selected kernel/backend in the report.

Checkpoint: explain a case where a kernel improvement helps model serving and a case where its effect is small. Deliver reproducible results, an evidence-based dispatch policy, a numerical audit, and a concise technical article.

**Hardware plan**

| Hardware | Use in this course | Architectural boundary |
|---|---|---|
| Your DGX Spark | PyTorch references, cache semantics, early CuTe experiments, and model integration | GB10 reports compute capability 12.1. Use kernels supported on this device. |
| Rented H100 or H200 | Hopper labs, FA3, TMA/WGMMA overlap | The relevant Hopper features must be measured on Hopper hardware. |
| Rented B200 or B300 | FA4 pipelines and decode specialization | B200 is compute capability 10.0 and B300 is 10.3; these use the data-center Blackwell programming model. |

NVIDIA's [compute-capability table](https://developer.nvidia.com/cuda/gpus) gives these device mappings. Colfax's [SM12x programming tutorial](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/) explains that SM12x uses warp-level mma.sync rather than the SM10x tcgen05/TMEM model. Therefore, prepare references and workloads locally, then group the architecture-specific measurements into focused rental sessions. Local results remain useful without being substitutes for data-center Blackwell measurements.

**Benchmark design**

Use a small representative matrix first. The values below are proposed experiment settings, not benchmark results. Expand only when a hypothesis or regression requires it, and keep the product of batch and context within the device memory budget.

| Dimension | Starting values |
|---|---|
| Attention phase | Fresh causal prefill; cached-prefix append; one-token decode; short-query verification |
| Query length | Decode 1; short queries 4 and 16; append 128 and 512; prefill 1K, 4K, 16K |
| KV length | 1K, 4K, 16K, 64K where feasible; include nonmultiples of tile and page sizes |
| Batch size | 1, 4, 16, 64 where feasible |
| Head dimension | 64 and 128 initially; 256 as an extension |
| Hq/Hkv | 1, 4, 8; add model-derived configurations |
| Storage | Contiguous; paged; shared prefix plus unique suffix |
| Dtype | BF16 or FP16 baseline; selected FP8/INT8 experiments after validation |

Record kernel median and tail latency, logical KV bytes per unit time, actual memory traffic where available, register/shared-memory use, spills, and the number of work units. Report warm-cache and larger working-set behavior separately when cache residency affects conclusions. Label logical effective bandwidth separately from measured off-chip bandwidth.

For prefill, compute FLOPs for the actual mask and shape; causal and unmasked runs have different useful work. Decode latency and bandwidth are often more informative than TFLOP/s alone. When a kernel is underoccupied, memory bandwidth may be low even if its arithmetic intensity is low.

Use GPU timing with synchronization appropriate to the benchmark, compile and warm up first, exclude allocation from the isolated-kernel measurement, and count all split/merge launches. Then run a complete attention-path measurement including required indexing, planning, conversion, and cache updates at their actual frequency.

Use three baseline levels: the independent numerical reference, a controlled PyTorch SDPA backend for supported cases, and a compatible production kernel such as FlashAttention or FlashInfer. PyTorch SDPA can dispatch to optimized kernels, so record or force the backend; it is not automatically a naive baseline. For serving, also record the model's actual selected attention implementation.

**Numerical and semantic checks**

Run these checks at the stage that introduces the corresponding feature. They are part of learning correct kernel engineering.

- Compare against a small FP64 reference and a practical FP32 reference. Make sure the reference itself has the intended precision and mask.
- Cover unequal query/KV lengths, causal prefix offsets, GQA mapping, odd sizes, masked tails, page boundaries, and empty partitions.
- Keep dropout disabled for inference, and define how fully masked rows should behave in the supported API.
- Use FP32 softmax statistics and accumulation where the selected design supports it; inspect any casts before the second MMA and final store.
- When exp2 is used, track the score scaling and log-sum-exp base explicitly. A combine stage must use the same convention as its producer.
- Report maximum absolute error, RMS or normalized RMS error, error percentiles, and relative error with an explicit denominator floor. Choose tolerances by dtype, shape, and reference; there is no universal tolerance for all attention workloads.
- Compare full-sequence, chunked, and token-by-token execution using identical tokens and positions. For model comparisons, use teacher forcing before interpreting divergence in generated text.
- Treat a failed numerical check as a bug or an unresolved numerical tradeoff. Do not relax tolerances only to make a faster implementation pass.

**Capstone deliverables and mastery criteria**

Keep one growing project containing the references, CuTe kernels, cache data structures, profiler captures, benchmark harness, and integration layer. Every optimization should have a written hypothesis, a controlled change, and a result that explains where it helps or hurts.

The final report should answer:

1. What state is sufficient to compute attention over arbitrary KV partitions, and why?
2. Which workload dimensions create reuse, and which only create more independent work?
3. When should the implementation split KV, pack query heads, or choose a different kernel?
4. How does logical token order survive noncontiguous physical cache storage?
5. Which dependencies prevent overlap, and which can be removed safely?
6. Where does numerical error enter, and what is its observed model-level effect?
7. Why does a kernel speedup produce its measured TTFT or inter-token-latency change?
8. What evidence would make you change your dispatch policy on another GPU?

A strong result is a correct and explainable backend with measured strengths and limitations. Beating every production kernel is not the course's completion criterion. A targeted optimization or well-supported performance diagnosis is a suitable open-source contribution afterward.

For your textbook/blog goal, turn the project into six chapters: streaming attention algebra; FA2 layouts and parallelism; decode and GQA; paged/shared KV; Hopper and Blackwell pipelines; numerical validation and serving results.

**Further readings after the core course**

| Source | Question to investigate |
|---|---|
| [Self-attention Does Not Need O(n²) Memory](https://arxiv.org/abs/2112.05682) | What memory-efficient attention ideas preceded FA1, and what does the IO-aware kernel add? |
| [Lean Attention](https://arxiv.org/abs/2405.10480) | How does a stream-K-style work decomposition improve decode load balance? Compare against split-KV on your workload. |
| [FlashDecoding++](https://arxiv.org/abs/2311.01282) | Examine synchronization, softmax assumptions, and small-GEMM execution. This is separate research, not an official numbered FlashAttention release. |
| [Ring Attention](https://arxiv.org/abs/2310.01889) | How does blockwise attention interact with communication across devices? Model prefill and decode separately before implementing. |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | How do latent KV representation and MLA-specific shapes alter the problem? Treat this as an architecture-specific extension. |
| [FlexAttention plus FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) | How are score modifications and block masks compiled into the kernel pipeline? |
| [FlashInfer-Bench](https://arxiv.org/abs/2601.00227) | Can real serving traces and standardized workload definitions strengthen your benchmark corpus? |

Sparse token selection and other approximate attention methods are later extensions. Compare their quality and runtime explicitly; gains from skipping mathematical work answer a different question from executing the same dense attention more efficiently.

**First three study sessions**

1. Derive and implement the single-row streaming state, then show that different partitions yield the same mathematical output.
2. Implement a tiny causal attention reference and verify full prefill against token-by-token decoding with a KV cache.
3. Read FA2's forward algorithm beside the Triton tutorial, and mark where every mathematical state variable lives in the kernel.

The source links were investigated for this guide. The benchmark experiments and implementation checkpoints are proposed work; no GPU performance or model-quality results were measured while preparing it.
