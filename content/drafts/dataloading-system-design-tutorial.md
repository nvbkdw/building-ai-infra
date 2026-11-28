---
title: "Data Loading for Distributed Training: A Systems Tutorial"
date: 2026-10-31
tags: ["data-loading", "distributed-training", "multimodal", "ml-systems"]
author: "Ryan H."
description: "A mental model, a diagnosis procedure, and an optimization playbook for feeding GPUs at scale, from blob storage to GPU memory."
summary: "How to reason about, measure, and speed up training data pipelines: four laws, a calibration ladder, and a layer-by-layer playbook grounded in recent systems research."
---

GPUs are fast, samples are getting heavier, and every rank waits for the slowest one. (A *rank* is one training process, usually driving one GPU. In data-parallel training each rank processes a different slice of the batch, then all ranks average their gradients with an *all-reduce* before updating weights.) This tutorial gives you the tools to keep a training cluster fed:

1. **A mental model**: the input pipeline is a chain of shared resources, and a handful of simple laws predict its throughput and tail latency.
2. **A diagnosis procedure**: a five-step calibration ladder that locates the bottleneck before you change anything.
3. **A playbook**: optimizations grouped by pipeline layer, each with when it helps, what it costs, and the systems that pioneered it.
4. **A map of the state of the art**: what production systems and 2022–2026 research papers do, and where the field is heading.

## The mental model: a chain of shared resources

Every training sample travels the same path. It is fetched from storage, decoded and transformed on the CPU, batched, copied to the GPU, and consumed by the training step. Each hop consumes a different physical resource:

```mermaid
flowchart TB
  S[("Blob storage<br/>S3 · GCS · distributed FS")] -->|"NIC bandwidth · request rate"| C["Local cache<br/>RAM · NVMe"]
  C -->|"CPU cores · DRAM bandwidth"| P["Decode · transform<br/>DataLoader workers"]
  P -->|"shared-memory IPC"| B["Collate · pin<br/>main process"]
  B -->|"PCIe copy engines"| G["GPU HBM<br/>training step"]
```

A few terms from the diagram. *HBM* (high-bandwidth memory) is the GPU's own memory. *IPC* (inter-process communication) is how worker processes hand finished samples to the main process, here through shared memory. *Pinning* locks a host buffer in physical RAM so the GPU can copy from it directly. *Copy engines* are the GPU's DMA units that move data over PCIe without using compute cores.

| Stage              | Work                                                | Resource that runs out first                               |
|--------------------|-----------------------------------------------------|------------------------------------------------------------|
| Storage fetch      | Range requests, retries, read amplification         | Request rate, in-flight requests, NIC bandwidth            |
| Cache              | RAM/NVMe hits, misses, cache fills (writes)          | Capacity, NVMe read+write bandwidth                        |
| Preprocessing      | Decompress, decode, tokenize, augment, collate      | CPU core-seconds, DRAM bandwidth                           |
| DataLoader runtime | Sampling, dispatch, IPC, ordering, pinning          | Serial Python sections, worker slots, shared memory        |
| Device transfer    | Host-to-device (H2D) copy, GPU-side augmentation    | Pinned memory, PCIe, copy engines, GPU SMs                 |

*Read amplification* is fetching more bytes than you use, e.g. downloading a whole 1 GB shard to read one sample. *SMs* (streaming multiprocessors) are the GPU's compute cores.

Two habits make this model useful.

**Count work per *useful* sample.** Rejected samples, padding, full-shard downloads for a few rows, and cache fills all consume resources without producing training signal. Charge them to the samples that do.

**Don't double-count nested work.** In PyTorch, decode and augmentation run *inside* DataLoader workers. They are one CPU budget, not two pipeline stages.

## Four laws that predict performance

### Law 1: the slowest resource sets the ceiling

Define, for each resource $r$ (the CPU, the NIC, an NVMe drive, ...):

- $D_r$, the **demand**: how much of $r$ one useful sample consumes, e.g. 0.012 CPU core-seconds or 0.5 MB of NIC traffic.
- $C_r$, the **capacity**: how much of $r$ is available per second, e.g. 24 cores or 1.25 GB/s.
- $X$, the pipeline's **throughput** in useful samples per second.

Resource $r$ alone can support at most $C_r / D_r$ samples/s, so the whole pipeline is bounded by its tightest resource:

$$
X \le X_{\mathrm{cap}} = \min_r \frac{C_r}{D_r}, \qquad \rho_r = \frac{X D_r}{C_r}.
$$

$X_{\mathrm{cap}}$ is the throughput ceiling, and $\rho_r$ is the **utilization** of resource $r$: the fraction of its capacity in use at throughput $X$. The resource with $\rho_r$ closest to 1 is the bottleneck. Use *measured* capacities under realistic contention, not datasheet peaks. If 24 effective cores each spend 12 ms per sample, the CPU ceiling is $24 / 0.012 = 2{,}000$ samples/s no matter how fast the network is.

Two consequences follow. Fixing a resource that isn't the bottleneck changes nothing. And an optimization that saves one resource while spending another can make things *slower* (see the [worked example](#worked-example-a-cache-that-makes-training-slower)).

### Law 2: concurrency = throughput × latency

Little's law, $L = \lambda W$, tells you how much parallelism you need to hide latency. In a steady system, $L$ is the average number of items in progress (here, requests in flight), $\lambda$ is the arrival rate (requests per second), and $W$ is the average time each item spends in the system (request latency). Object storage is the classic case. Amazon S3 serves small objects with roughly 100–200 ms latency. To sustain 2,000 single-GET samples/s you need $2{,}000 \times 0.15 \approx 300$ requests in flight. That's far more than a typical `num_workers=8`. This is why AWS found that raising `num_workers` to 64 or more on an 8-vCPU instance significantly improved throughput when reading random samples directly from S3 [S3-blog]. The fix for request latency is concurrency or bigger reads, not faster CPUs.

### Law 3: buffers absorb jitter, not deficits

A *prefetch queue* holds batches that are ready before the GPU asks for them. If it holds $Q$ ready batches and each training step takes $T_{\mathrm{step}}$ seconds, it can hide a loading stall of roughly $Q \times T_{\mathrm{step}}$. With 500 ms steps, riding out a 2 s slow read needs at least 4 ready batches. But if the pipeline's *average* production rate is below the GPU's consumption rate, any buffer eventually drains. Prefetching can't fix a throughput deficit.

Near saturation, queueing makes every hiccup worse. Kingman's approximation, a classic queueing-theory result, says the average wait in front of a busy stage grows as $\rho/(1-\rho)$, where $\rho$ is that stage's utilization from Law 1 (it also grows with how variable arrivals and service times are): a stage at 50% utilization queues 1 unit of delay, at 90% it queues 9, at 95% it queues 19. Leave headroom on the bottleneck resource.

A prefetch *setting* also isn't a readiness *guarantee*. In PyTorch, `num_workers × prefetch_factor` is a budget of outstanding tasks, some of which may still be fetching or decoding. Measure the ready queue, not the setting.

### Law 4: synchronization amplifies tails

Data-parallel ranks all-reduce gradients every step, so the step finishes only when the slowest rank does. Let $W_r$ be how long rank $r$ waits for its batch, and $F(t)$ the probability that one rank's wait is at most $t$ seconds (the wait's cumulative distribution). If the $N$ ranks wait independently, the whole step avoids a wait longer than $t$ only if *every* rank does:

$$
\Pr\left(\max_r W_r \le t\right) = F(t)^N.
$$

The p99 wait is the value exceeded in only 1% of steps, i.e. $F(t) = 0.99$. A per-rank p99 is a cluster-wide disaster: with $N = 1{,}024$, the probability that *no* rank exceeds its p99 is $0.99^{1024} \approx 3 \times 10^{-5}$. To hold the cluster at p99 you need each rank at about p99.999. At scale, optimize the tail of the critical rank, not the mean throughput of a typical rank.

## Diagnose before you optimize

The bottleneck moves every time you change the model, the hardware, or the data mix. Find it by substituting one pipeline layer at a time while keeping the samples, shapes, and packing fixed:

| Step | Feed the training loop with...                   | What it measures                          |
|------|--------------------------------------------------|-------------------------------------------|
| 1    | Batches already resident on the GPU              | The training ceiling (no input cost)      |
| 2    | Pre-built pinned host batches                    | H2D copy and its overlap with compute     |
| 3    | Decoded samples from a local cache               | Collate, IPC, and DataLoader runtime      |
| 4    | Encoded samples from local NVMe                  | Decode and transform cost                 |
| 5    | Cold samples from remote storage                 | Network and storage service               |

The step where throughput falls off is your bottleneck. Then sweep only the knobs that act on it.

What to record along the way:

- **Per sample**: source, size, cache route (RAM / NVMe / remote), decode time, rank. Heavy-tailed samples cause most stalls.
- **Storage**: bytes requested vs. bytes used, request latency percentiles, retries, throttling (e.g., S3 `503 Slow Down`).
- **Host**: worker CPU time vs. wall time, ready-queue depth, shared and pinned memory, page faults.
- **Device**: CUDA events or a profiler trace showing exposed idle gaps before each step.
- **Every rank**: joint traces, because stragglers only show up when you compare ranks.

One trap: time spent inside `next(dataloader)` is host-side waiting. It may overlap GPU work already launched, so it isn't automatically GPU idle time. Measure idle gaps on the GPU timeline.

## The playbook, layer by layer

### Storage and data format

| Technique | When it helps | Watch out for |
|---|---|---|
| **Pack samples into large shards**: files that each bundle thousands of samples (tar, MosaicML's MDS, Parquet, Lance). AWS recommends 100 MB–1 GB shards [S3-blog]; WebDataset, MosaicML Streaming, and Megatron-Energon all read sequential tar-style shards. | Millions of small files, where *time-to-first-byte* (the fixed latency before any data arrives, tens of ms per S3 GET) dominates. | Bigger shards coarsen shuffling. Shuffle the shard list, then shuffle within a bounded buffer. |
| **Parallel, ranged reads.** Issue many concurrent byte-range GETs (Law 2). S3 sustains at least 5,500 GET/s *per prefix* (the leading path of an object key, like `train/part-07/`), so spread hot data across prefixes [S3-perf]. | Request-latency-bound loading. | Stop when NIC, CPU, or service throttling saturates. |
| **Columnar, indexed formats**, which store each field contiguously with an index, for random access: Lance reports ~100× faster random access than Parquet (vendor benchmark) [Lance]; YOUMU uses global page indices to read only needed pages [YOUMU]. | Selective reads of a few columns or rows; flexible data mixtures (the sampling ratios across data sources). | Fine-grained reads suit low-latency storage; on object storage, coalesce ranges. |
| **Faster storage tiers.** S3 Express One Zone offers single-digit-ms latency and up to 2M requests/s per directory bucket [S3-express]. DeepSeek's 3FS, a disaggregated NVMe+RDMA file system, sustained ~6.6 TiB/s aggregate reads across 180 storage nodes while training jobs ran, enabling random access without pre-shuffling [3FS]. | Random-access-heavy workloads at scale. | Cost per byte and operational complexity. |
| **Deterministic, resumable ordering.** MosaicML Streaming derives the global order from one random seed and a fixed number of "canonical nodes" (a virtual node count used only for shuffling), so the sample order is the same for any real GPU count, and resumes mid-epoch in seconds [Streaming]. | Elastic jobs, preemption, exact restarts. | Checkpoint sampler, mixture, and RNG state together. |

### Caching

Caching only helps when data is *reused*: multiple epochs (full passes over the dataset), multiple jobs, or repeated reads by ranks that split one model and therefore need the same batch (tensor- or pipeline-parallel ranks). Single-pass pretraining gains little from retention, though a staging buffer still hides latency.

The key design choice is **what representation to cache**:

| Cache                 | Saves                          | Costs                                                     |
|-----------------------|--------------------------------|-----------------------------------------------------------|
| Encoded (raw bytes)   | Network and storage reads      | Nothing else. Decode still runs every time.               |
| Decoded               | Network + decode CPU           | 10–100× more bytes per sample; more NVMe and DRAM traffic |
| Fully preprocessed    | Everything up to the tensor    | Largest size; freezes deterministic transforms            |
| Model latents         | Everything, including encoders | Ties the dataset to one frozen encoder version            |

*Latents* are the compact outputs of a pretrained encoder, such as a VAE (variational autoencoder) that compresses images or video into a small tensor the generative model trains on.

Seneca models exactly this trade-off, partitioning cache between encoded, decoded, and augmented forms [Seneca]. SHADE shows that not all samples deserve equal cache space: ranking samples by importance raises hit ratio up to 4.5× over LRU (least-recently-used eviction) with a small cache [SHADE]. CoorDL partitions a shared cache across concurrent jobs to stop them from evicting each other's data [CoorDL], and SiloD lets the cluster scheduler allocate cache and remote I/O bandwidth as first-class resources [SiloD].

The last row is how generative-media teams skip the hardest part of loading. Stable Diffusion 3 precomputes image and text embeddings once for the whole dataset [SD3]. Meta's Movie Gen precomputes and caches video autoencoder latents before backbone training, because the encoder's activations are too large to run inline [MovieGen]. NVIDIA reports that encoding videos to tokenizer latents can shrink a dataset by over 100× [NeMo-video]. The price is flexibility: change the encoder and you re-encode everything. And you can no longer apply augmentations to the raw pixels.

Always key cache entries by dataset version, transform graph, and encoder version, so you never serve stale data.

### CPU and DataLoader execution

The PyTorch `DataLoader` has a simple architecture: the main process samples indices and dispatches them to worker processes, workers fetch and transform samples, results return through shared memory, and an optional thread pins them. Each piece has a tuning lever:

| Technique | When it helps | Watch out for |
|---|---|---|
| **Sweep `num_workers` and `prefetch_factor`** while watching the ready queue and GPU idle time. | CPU- or latency-bound pipelines. | There's no universal workers-per-GPU number. Too many workers contend for cores, memory bandwidth, and shared memory. |
| **Out-of-order delivery** (`in_order=False`, PyTorch 2.6+). The loader yields whichever batch is ready first instead of blocking on a slow one [PT-data]. MinatoLoader goes further, building batches from whichever *samples* are ready and finishing slow ones in the background: up to 7.5× faster training on a 4×A100 server, GPU utilization from 46% to 90% [Minato]. | Heavy-tailed per-sample cost (slow reads, long videos). | Batch order no longer matches the sampler, which breaks bit-exact replay and batch-count-based resumption. |
| **Threads instead of processes.** Python's GIL (global interpreter lock) lets only one thread run Python code at a time, which is why the DataLoader uses processes. Native code (C/C++ decoders) can release the GIL. Meta's SPDL runs stages in thread pools around such GIL-releasing ops: 74% faster ImageNet iteration with 38% less CPU and 50 GB less memory than the DataLoader, plus 33% more on free-threaded Python 3.13t, a build without the GIL [SPDL]. | Native decode/transform libraries; memory-constrained hosts. | Python-heavy transforms still serialize on the GIL unless you use free-threaded Python. |
| **Batched fetch** (`__getitems__`): read all of a batch's samples concurrently instead of one at a time. | Remote storage with high per-request latency. | Memory for in-flight samples. |
| **Bound native thread pools and pin to NUMA nodes.** Cap OpenMP/decoder threads per worker; budget workers across all local ranks. A *NUMA node* is one CPU socket with its directly attached memory; crossing sockets is slower. | Hosts with 8 ranks × N workers × M threads oversubscribing cores. | Reserve cores for the training process and networking. |
| **Decode only what you need.** Select frames, crops, and channels early; reorder transforms so size-reducing ops run first [Pecan, cedar]. | Video and high-res images. | Compressed video stores full *keyframes* only every so often and encodes other frames as differences from them, so seeking to frame *t* means decoding from the previous keyframe [FFmpeg]. Cost depends on the encoder's keyframe interval. Reordering can change augmentation semantics. |
| **Stateful loaders.** `StatefulDataLoader` and `torchdata.nodes` checkpoint loader position for mid-epoch resume [torchdata]. | Long jobs with preemption. | State is per-rank; coordinate across ranks yourself. |

How much CPU is "enough"? Meta's production recommendation training is a sobering data point. With preprocessing on the trainer's own CPUs, 56% of GPU cycles stalled at 92% CPU utilization, and their disaggregated service needed 9–55 preprocessing servers per trainer node. Storage and preprocessing together consumed more power than the GPU trainers [DPP]. At Google, 20% of jobs spent more than a third of their compute time on input processing [tf.data].

### Host-to-device transfer

| Technique | When it helps | Watch out for |
|---|---|---|
| **Pin memory in the loader** (`pin_memory=True`), so pinning runs on a background thread. | Always, for GPU training. | Calling `t.pin_memory().to(dev, non_blocking=True)` yourself can be up to 2× *slower* than a plain `.to(dev)` [PT-pin]. Pinned memory is a finite host budget. |
| **Async copies on a side stream** with double or triple buffering, so batch *k+1* copies while batch *k* computes. A CUDA *stream* is a queue of GPU operations that run in order; work on different streams can overlap. *Double buffering* alternates between two device buffers so one fills while the other is in use. | Large batches where H2D time is significant. | `non_blocking=True` alone doesn't guarantee overlap. Don't modify the source buffer before the copy completes. |
| **Copy compact data.** Transfer encoded bytes or `uint8` pixels and decode/convert on the GPU. Encoded packets are much smaller than decoded frames [torchcodec]. | PCIe-bound or CPU-bound pipelines. | Moves work onto the GPU. |
| **GPUDirect Storage** DMAs from NVMe or network storage straight into GPU memory, skipping the CPU bounce buffer. NVIDIA's design guide cites ~50 GB/s through a PCIe switch vs ~25 GB/s through the CPU on a Gen4 HGX [GDS]. | Large, already-preprocessed tensors. | Useless if the CPU must still decode the data. |

### GPU-side decoding and preprocessing

Training GPUs carry dedicated media engines that sit idle during training. *NVDEC* is NVIDIA's fixed-function video decoder (H.264, HEVC, VP9, AV1); *NVENC* is the matching encoder. Both run separately from the SMs, so decoding on them doesn't steal training compute:

| GPU  | NVDEC video decoders     | Notes                                              |
|------|--------------------------|----------------------------------------------------|
| A100 | 5                        | Plus a 5-core hardware JPEG decoder; no AV1 decode |
| H100 | 7                        | Plus hardware JPEG decoders; no NVENC encoders     |
| B200 | 7 (per NVIDIA's matrix)  | Adds AV1 decode                                    |

*Source: NVIDIA Video Codec SDK support matrix [NVDEC]; JPEG engines from NVIDIA's A100 and Hopper blogs.*

Libraries that use them: **NVIDIA DALI** (operators placed on CPU, GPU, or "mixed" decode) [DALI], **nvImageCodec** (batched image decode) [nvImageCodec], and **torchcodec** (PyTorch-native video decoding, with NVDEC on CUDA) [torchcodec]. The gains can be large. NVIDIA's NeMo video pipeline reports a 3× speedup from hardware decode and transcode [NeMo-video], and Cosmos raised transcoding throughput from 0.10 to 0.37 videos/s by replacing ffmpeg with PyNvVideoCodec [Cosmos].

Research extends this to general preprocessing on idle GPU cycles. FusionFlow splits augmentation between CPUs and spare GPU capacity, beating CPU-only pipelines by 16–285% [FusionFlow]. RAP fuses recommendation-model preprocessing into training GPUs at 2% below ideal throughput [RAP].

The catch: GPU preprocessing competes with training for SMs, HBM, and memory. If the model already saturates the GPU, moving work there slows training. Measure with the real model running.

### Disaggregated preprocessing

When one host's CPUs can't keep up, move preprocessing to a separate, independently scaled CPU pool:

| System | Key idea | Reported result |
|---|---|---|
| tf.data service [tf.data-svc] | Remote CPU workers serve batches to trainers. | Independent scaling, ephemeral sharing across jobs |
| Cachew [Cachew] | Autoscale workers by throughput; decide compute vs. cache per job. | Service-level autotuning |
| FastFlow / Pecan [FastFlow, Pecan] | Measure local vs. remote cost before offloading; reorder transforms to shrink data early. | Lower cost at equal throughput |
| GoldMiner [GoldMiner] | Find stateless preprocessing in the graph automatically; scale it elastically. | Up to 12.1× training speed (vendor report) |
| Meta DPP [DPP] | Stateless workers + master + client; autoscale until buffers never empty. | Production recommendation training at Meta |
| Ray Data [RayData] | Stream partitions through heterogeneous CPU and GPU operators. | 31% shorter Stable Diffusion training on 704 CPUs + 72 GPUs |
| MegaScale-Data [MegaScale] | Role-specific actors and a central data plane for multi-source training. | Up to 4.5× throughput, 13.5× less CPU memory |
| PreSto [PreSto] | Preprocess inside storage devices. | 9.6× faster preprocessing for recommendation models |

Disaggregation adds network, serialization, and operational cost. Decoded payloads are larger than encoded ones, so shipping them can erase the CPU savings. Ship the smallest representation that lets the trainer finish cheaply.

### Batch construction and load balancing

In LLM and multimodal training, the loader's last job is deciding *which samples go together*. Equal sample counts or equal token counts are not equal work: attention cost grows quadratically with sequence length, and a long video can be cheap to train on but expensive to decode. A batch's GPU cost is better modeled as

$$
G(b) \approx \alpha \sum_{s \in b} \ell_s + \beta \sum_{s \in b} \ell_s^2 + \gamma V(b) + \delta,
$$

where $b$ is a batch, $s$ a sample in it, and $\ell_s$ that sample's sequence length in tokens. The $\alpha$ term covers work linear in tokens (MLPs, projections). The $\beta$ term covers attention, whose cost grows with the square of each sequence's length. $V(b)$ is the measured cost of the vision/audio encoders for the batch, scaled by $\gamma$, and $\delta$ is a fixed per-step overhead. Fit the coefficients $\alpha, \beta, \gamma, \delta$ by profiling your model and kernels; it's a regression, not a law.

Recent systems balance on this kind of cost estimate, often re-planning every step on idle CPUs. They interact with how the model is split. *Context* or *sequence parallelism* splits one long sequence across several GPUs. *Pipeline parallelism* splits the model's layers into stages fed by small *microbatches*; stages that sit idle waiting for work form *bubbles*.



- **WLB-LLM** (OSDI'25) packs variable-length documents by workload, not token count, and shards long documents evenly across context-parallel ranks: 1.23× average speedup at Meta [WLB-LLM].
- **FlexSP** and **ByteScale** choose different sequence-parallel group sizes for short and long sequences within one step: up to 1.98× and 7.89× respectively, the latter at 2,048K context on more than 12,000 GPUs [FlexSP, ByteScale].
- **OrchMLLM** rebalances multimodal batches *after* loading, separately for the encoder and LLM phases: 41.6% MFU (model FLOPs utilization: useful model math as a fraction of the GPUs' peak) on 2,560 H100s, up to 3.1× over Megatron-LM [OrchMLLM].
- **DistTrain**, **DynaPipe**, and **DIP** reorder microbatches and plan per-modality pipeline schedules to shrink pipeline bubbles [DistTrain, DynaPipe, DIP].

Rebalancing must preserve the global batch's contents, loss normalization by valid (non-padding) tokens, and the data-mixture targets. Reordering within a global batch is safe; silently dropping expensive samples is not.

## Worked example: a cache that makes training slower

A hypothetical 8-GPU node consumes 256 samples per step. With data already on the GPU, a step takes 80 ms, so the training ceiling is 3,200 samples/s. Each sample is 0.5 MB encoded, becomes a 4 MB tensor, and costs 12 ms of CPU. 60% of samples hit a local NVMe cache; misses fetch 1.6× the useful bytes from blob storage and fill the cache as they stream.

| Resource          | Demand per sample          | Capacity       | Ceiling (samples/s) |
|-------------------|----------------------------|----------------|---------------------|
| Blob/NIC          | 0.4 × 1.6 × 0.5 = 0.32 MB  | 1.25 GB/s      | 3,906               |
| NVMe read + fill  | 0.6 × 0.5 + 0.32 = 0.62 MB | 4 GB/s         | 6,452               |
| **CPU**           | **0.012 core-s**           | **24 cores**   | **2,000**           |
| Host DRAM         | 12 MB of traffic           | 50 GB/s        | 4,167               |
| H2D               | 4 MB                       | 40 GB/s        | 10,000              |
| GPU               | 256 per 80 ms              | —              | 3,200               |

The CPU caps the pipeline at 2,000 samples/s (Law 1). A step takes 128 ms instead of 80 ms, so the GPU waits 48 ms every step.

**Fix A: double the CPU** to 48 cores. The CPU ceiling rises to 4,000/s, the next bottleneck is the NIC at 3,906/s, and both exceed the GPU's 3,200/s. Training hits its ceiling: **1.6× faster**.

**Fix B: cache preprocessed tensors** on NVMe for half the samples, skipping their CPU work. CPU demand halves (ceiling 4,000/s), but each cached sample now reads a 4 MB tensor instead of 0.5 MB:

$$
D_{\mathrm{NVMe}} = 0.5 \times 4 + 0.5 \times 0.62 = 2.31\ \text{MB/sample} \;\Rightarrow\; 4{,}000 / 2.31 \approx 1{,}732\ \text{samples/s}.
$$

Training gets **slower** (148 ms steps instead of 128 ms), because the cache moved the bottleneck from CPU to NVMe. Always recompute every resource's demand after a change, not just the one you meant to save.

## Choosing a strategy by workload

| Workload | Usual bottleneck | Start with |
|---|---|---|
| Text LLM pretraining | Rarely bandwidth; shuffling, mixture control, resumption, and length imbalance | Pretokenized indexed shards, deterministic resumable sampling, workload-aware packing |
| Image / vision | CPU decode and augmentation | More or better workers, GPU JPEG decode (DALI / nvImageCodec), compact formats (FFCV, WebDataset) |
| Video generation and world models | Decode CPU, payload expansion, stragglers | Uniform re-encoding, NVDEC decode, precomputed latents where the encoder is frozen, out-of-order delivery |
| Multimodal LLMs | Per-sample heterogeneity across modalities | Cost-aware batch balancing (OrchMLLM, DistTrain), disaggregated preprocessing |
| Recommendation models | Massive CPU feature preprocessing | Disaggregated service (DPP), GPU (RAP) or in-storage (PreSto) preprocessing |
| Multi-epoch, shared clusters | Repeated remote reads | Coordinated or importance-aware caching (CoorDL, SHADE, SiloD) |

## Where the field is heading

1. **Balance by compute, not by count.** Quadratic attention and heterogeneous modalities make equal-token batches unequal work. Loaders are becoming planners that estimate per-sample cost and co-design batches with the parallelism strategy (WLB-LLM, FlexSP, ByteScale, OrchMLLM, DIP).
2. **Design for the tail.** One slow sample stalls a batch, and one slow rank stalls the cluster. Out-of-order delivery (MinatoLoader, PyTorch `in_order=False`) and importance-aware caching (SHADE) treat samples as non-interchangeable.
3. **Preprocess wherever there's spare capacity.** Remote CPU pools (DPP, Ray Data, MegaScale-Data), idle GPU cycles and media engines (FusionFlow, RAP, NVDEC), and even storage devices (PreSto), because host CPUs no longer scale with GPUs.
4. **Shift work offline.** Generative-media teams precompute encoder latents (SD3, Movie Gen), trading flexibility for a 100× smaller, decode-free dataset.
5. **Treat the loader as stateful infrastructure.** Deterministic, resumable, elastic data planes (Streaming, Mixtera, StatefulDataLoader, Grain) matter as much as raw speed at the scale of thousands of preemptible GPUs.

## References

**Foundations and modeling**
- [Plumber] Kuchnik et al., *Plumber: Diagnosing and Removing Performance Bottlenecks in ML Data Pipelines*, MLSys 2022. [paper](https://proceedings.mlsys.org/paper_files/paper/2022/file/d0e90e9a9310570dfa643aa3b2da6e89-Paper.pdf)
- [tf.data] Murray et al., *tf.data: A Machine Learning Data Processing Framework*, VLDB 2021. [arXiv](https://arxiv.org/abs/2101.12127)
- [DPP] Zhao et al., *Understanding Data Storage and Ingestion for Large-Scale Deep Recommendation Model Training*, ISCA 2022. [arXiv](https://arxiv.org/abs/2108.09373)
- [CoorDL] Mohan et al., *Analyzing and Mitigating Data Stalls in DNN Training*, VLDB 2021. [arXiv](https://arxiv.org/abs/2007.06775)
- Little, *A Proof for the Queuing Formula L = λW*, Operations Research 1961. [doi](https://doi.org/10.1287/opre.9.3.383) · Kingman, *The Single Server Queue in Heavy Traffic*, 1961. [doi](https://doi.org/10.1017/S0305004100036094)

**Storage, formats, and caching**
- [Seneca] Desai et al., *Preparation Meets Opportunity: Enhancing Data Preprocessing for ML Training With Seneca*, FAST 2026. [paper](https://www.usenix.org/system/files/fast26-desai.pdf)
- [SHADE] Khan et al., *SHADE: Enable Fundamental Cacheability for Distributed Deep Learning Training*, FAST 2023. [paper](https://www.usenix.org/conference/fast23/presentation/khan)
- [SiloD] Zhao et al., *SiloD: A Co-design of Caching and Scheduling for Deep Learning Clusters*, EuroSys 2023. [paper](https://www.microsoft.com/en-us/research/publication/silod-a-co-design-of-caching-and-scheduling-for-deep-learning-clusters/)
- [NoPFS] Dryden et al., *Clairvoyant Prefetching for Distributed Machine Learning I/O*, SC 2021. [paper](https://spcl.inf.ethz.ch/Publications/.pdf/dryden-nopfs.pdf)
- [YOUMU] *YOUMU: Efficient Columnar Data Pipeline for LLM Training*, MLSys 2025. [paper](https://proceedings.mlsys.org/paper_files/paper/2025/file/136b9a13861308c8948cd308ccd02658-Paper-Conference.pdf)
- [Mixtera] *Mixtera: A Data Plane for Foundation Model Training*, SIGMOD 2026. [arXiv](https://arxiv.org/abs/2502.19790)
- [3FS] DeepSeek, *Fire-Flyer File System*. [GitHub](https://github.com/deepseek-ai/3FS)
- [Lance] *Lance columnar format*. [GitHub](https://github.com/lance-format/lance)
- [Streaming] MosaicML, *Streaming*. [docs](https://docs.mosaicml.com/projects/streaming/en/stable/)
- [S3-perf] AWS, *Best practices design patterns: optimizing Amazon S3 performance*. [docs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)
- [S3-blog] AWS, *Applying data loading best practices for ML training with Amazon S3 clients*. [blog](https://aws.amazon.com/blogs/machine-learning/applying-data-loading-best-practices-for-ml-training-with-amazon-s3-clients)
- [S3-express] AWS, *S3 Express One Zone*. [page](https://aws.amazon.com/s3/storage-classes/express-one-zone/)

**CPU pipelines and DataLoader**
- [PT-data] PyTorch, *torch.utils.data*. [docs](https://docs.pytorch.org/docs/stable/data.html)
- [PT-pin] PyTorch, *A guide on good usage of non_blocking and pin_memory()*. [tutorial](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)
- [torchdata] PyTorch, *torchdata.nodes* and *StatefulDataLoader*. [docs](https://meta-pytorch.org/data/beta/torchdata.nodes.html)
- [SPDL] *Scalable and Performant Data Loading*, 2025. [arXiv](https://arxiv.org/abs/2504.20067)
- [Minato] *MinatoLoader: Accelerating ML Training Through Efficient Data Preprocessing*, EuroSys 2026. [arXiv](https://arxiv.org/abs/2509.10712)
- [Pecan] Graur et al., *Pecan: Cost-Efficient ML Data Preprocessing with Automatic Transformation Ordering and Hybrid Placement*, ATC 2024. [paper](https://www.usenix.org/system/files/atc24-graur.pdf)
- [cedar] *cedar: Optimized and Unified Machine Learning Input Data Pipelines*, VLDB 2024. [arXiv](https://arxiv.org/abs/2401.08895)
- [FFmpeg] FFmpeg, *Seeking*. [wiki](https://trac.ffmpeg.org/wiki/Seeking)

**GPU-side I/O and preprocessing**
- [NVDEC] NVIDIA, *Video Encode and Decode GPU Support Matrix*. [page](https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new)
- [DALI] NVIDIA, *DALI*. [docs](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html)
- [nvImageCodec] NVIDIA, *nvImageCodec*. [docs](https://docs.nvidia.com/cuda/nvimagecodec/)
- [torchcodec] PyTorch, *torchcodec*. [GitHub](https://github.com/pytorch/torchcodec)
- [GDS] NVIDIA, *GPUDirect Storage Design Guide*. [docs](https://docs.nvidia.com/gpudirect-storage/design-guide/index.html)
- [FusionFlow] Kim et al., *FusionFlow: Accelerating Data Preprocessing for ML with CPU-GPU Cooperation*, VLDB 2024. [paper](https://www.vldb.org/pvldb/vol17/p863-kim.pdf)
- [RAP] *RAP: Resource-aware Automated GPU Sharing for Multi-GPU Recommendation Model Training and Input Preprocessing*, ASPLOS 2024. [doi](https://doi.org/10.1145/3620665.3640406)

**Disaggregated preprocessing**
- [tf.data-svc] Audibert et al., *tf.data service: A Case for Disaggregating ML Input Data Processing*, SoCC 2023. [arXiv](https://arxiv.org/abs/2210.14826)
- [Cachew] Graur et al., *Cachew: Machine Learning Input Data Processing as a Service*, ATC 2022. [paper](https://www.usenix.org/system/files/atc22-graur.pdf)
- [FastFlow] Um et al., *FastFlow: Accelerating Deep Learning Model Training with Smart Offloading of Input Data Pipeline*, VLDB 2023. [paper](https://www.vldb.org/pvldb/vol16/p1086-um.pdf)
- [GoldMiner] Zhao et al., *GoldMiner: Elastic Scaling of Training Data Pre-Processing Pipelines*, SIGMOD 2023. [doi](https://doi.org/10.1145/3589773)
- [RayData] *The Streaming Batch Model for Efficient and Fault-Tolerant Heterogeneous Execution*, 2025. [arXiv](https://arxiv.org/abs/2501.12407)
- [MegaScale] *MegaScale-Data: Scaling Dataloader for Multisource Large Foundation Model Training*, EuroSys 2026. [arXiv](https://arxiv.org/abs/2504.09844)
- [PreSto] *PreSto: An In-Storage Data Preprocessing System for Training Recommendation Models*, ISCA 2024. [arXiv](https://arxiv.org/abs/2406.14571)

**Batch construction and load balancing**
- [WLB-LLM] *WLB-LLM: Workload-Balanced 4D Parallelism for LLM Training*, OSDI 2025. [arXiv](https://arxiv.org/abs/2503.17924)
- [FlexSP] *FlexSP: Accelerating LLM Training via Flexible Sequence Parallelism*, 2024. [arXiv](https://arxiv.org/abs/2412.01523)
- [ByteScale] *ByteScale: Efficient Scaling of LLM Training with a 2048K Context Length on More Than 12,000 GPUs*, SIGCOMM 2025. [arXiv](https://arxiv.org/abs/2502.21231)
- [OrchMLLM] *OrchMLLM: Orchestrate Multimodal Data with Batch Post-Balancing*, 2025. [arXiv](https://arxiv.org/abs/2503.23830)
- [DistTrain] *DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal LLMs*, SIGCOMM 2025. [arXiv](https://arxiv.org/abs/2408.04275)
- [DynaPipe] *DynaPipe: Optimizing Multi-task Training through Dynamic Pipelines*, EuroSys 2024. [paper](https://cdn.amazon.science/33/e5/023653cb46d9abb4baa576c571b3/dynapipe-optimizing-multi-task-training-through-dynamic-pipelines.pdf)
- [DIP] *DIP: Efficient Large Multimodal Model Training with Dynamic Interleaved Pipeline*, ASPLOS 2026. [arXiv](https://arxiv.org/abs/2504.14145)

**Generative-media data pipelines**
- [SD3] Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, 2024. [arXiv](https://arxiv.org/abs/2403.03206)
- [MovieGen] Meta, *Movie Gen: A Cast of Media Foundation Models*, 2024. [arXiv](https://arxiv.org/abs/2410.13720)
- [Cosmos] NVIDIA, *Cosmos World Foundation Model Platform for Physical AI*, 2025. [arXiv](https://arxiv.org/abs/2501.03575)
- [NeMo-video] NVIDIA, *Training Video Foundation Models with NVIDIA NeMo*, 2025. [arXiv](https://arxiv.org/abs/2503.12964)
