---
title: "Accelerating Data Loading for Distributed Training"
date: 2026-11-27
tags: ["distributed-training", "data-loading", "multimodal", "storage", "distributed-cache"]
author: "Ryan H."
description: "Why blob storage can't keep GPUs fed for multimodal training, how to model the input pipeline from first principles, and how a distributed NVMe cache on the GPU nodes removes the bottlenecks between storage and GPU."
summary: "Model the dataloader as a chain of shared resources, tune the PyTorch DataLoader, and move training data off blob storage into a distributed cache on the GPU nodes' own NVMe."
ShowToc: true
TocOpen: true
math: true
---

# Introduction

Large models are trained on clusters of GPUs, and the most common way to scale up training is **data parallelism**: every *rank* holds a replica of the model and consumes its own, unique slice of each global batch. A rank is one GPU, or a group of GPUs when the model itself is also split with tensor or pipeline parallelism. Every training step on every rank runs the same loop:

1. **Load**: the host CPU fetches and preprocesses the rank's next batch and copies it into GPU memory.
2. **Forward**: the GPU runs the model on the batch and computes the loss.
3. **Backward**: the GPU backpropagates the loss to compute *local* gradients.
4. **Synchronize**: ranks average their gradients with an all-reduce collective, so every replica sees the gradient of the full global batch.
5. **Update**: the optimizer applies the averaged gradients, leaving the weights identical on every rank.

Then the next batch must be ready, and the loop repeats. The **dataloader** owns step 1. Its job is to have batch $k+1$ sitting in memory before the GPU finishes step $k$, so the GPU never waits for data.

Data loading used to be an afterthought because the GPU was the slow part. Three trends have changed that.

**GPU compute has outgrown the host.** Dense BF16 throughput per GPU went from 312 TFLOPS (A100, 2020) to 989 (H100, 2022) to about 2,250 (B200, 2024), roughly 7× in two generations. Everything on the host that feeds those GPUs grew far more slowly. Here are the nominal specs of three generations of NVIDIA's 8-GPU DGX server:

| Per 8-GPU server            | DGX A100 (2020)       | DGX H100 (2022)       | DGX B200 (2024)       | Growth |
|-----------------------------|-----------------------|-----------------------|-----------------------|--------|
| GPU dense BF16              | 2.5 PFLOPS            | 7.9 PFLOPS            | 18 PFLOPS             | 7.2×   |
| CPU cores                   | 128 (2× EPYC 7742)    | 112 (2× Xeon 8480C)   | 112 (2× Xeon 8570)    | 0.9×   |
| Host memory bandwidth       | 410 GB/s (DDR4-3200)  | ~563 GB/s (DDR5-4400) | ~563 GB/s (DDR5-4400) | ~1.4×  |
| Local NVMe read (RAID 0)    | ~28 GB/s (4× Gen4 U.2) | ~56 GB/s (8× Gen4 U.2) | ~56 GB/s (8× U.2)     | ~2×    |
| Storage network             | 2 × 200 Gb/s          | 2 × 400 Gb/s          | 2 × 400 Gb/s          | 2×     |

For each FLOP of GPU compute, a B200 server has roughly 4–8× less CPU, memory bandwidth, disk bandwidth, and storage network bandwidth than an A100 server did. Every generation shortens the step time the dataloader must beat, with relatively fewer host resources to beat it.

**Samples are getting heavier.** Frontier models have moved beyond text: multimodal LLMs read images, audio, and video; diffusion models generate images and video; and world models learn from long video sequences, often paired with actions. Each shift turns the dataloader's job from shuffling kilobytes of pre-tokenized IDs into fetching megabytes of compressed media and decoding it on the CPU:

| Sample                         | Stored                      | Decoded            |
|--------------------------------|-----------------------------|--------------------|
| Text, 2,048 tokens             | ~8 KB (int32 token IDs)     | ~8 KB              |
| Image, 1024×1024 RGB           | ~0.3–1 MB (JPEG)            | ~3 MB              |
| Audio, 30 s at 16 kHz mono     | ~0.5 MB (FLAC)              | ~2 MB (float32)    |
| Video, 5 s of 1080p at 30 fps  | ~3–6 MB (H.264, 5–10 Mb/s)  | ~930 MB (150 frames) |

These models are data hungry. A single video clip carries about 100,000× the decoded bytes of a text sample, and training consumes millions of clips. Each step pulls more bytes from storage and expands them more than 100× in the decoder. As models grow and shift toward richer media, the dataloading throughput they demand grows faster than the hosts that feed them.

**Synchronization amplifies every stall.** Step 4 is a barrier, so the cluster runs at the pace of its slowest rank. If each rank independently stalls on data in 1% of steps, an 8-GPU job hits a stall in about 8% of steps. A 1,024-GPU job hits one in nearly every step ($1 - 0.99^{1024} \approx 99.997\%$). Tail latency at a single rank becomes the cluster's median step time.

An idle GPU still costs the same per hour. A dataloader that leaves GPUs waiting 10% of the time on a 1,000-GPU cluster wastes the equivalent of 100 GPUs.

The GPU waits on data less than this loop suggests, because three components run concurrently:

- **Dataloader** (CPU worker processes): reads, decodes, transforms, and collates samples into batches, then parks them in a bounded prefetch queue.
- **Training loop** (the Python main process): pulls the next batch from the queue, issues the host-to-device copy, and *launches* the forward, backward, and optimizer kernels. Launches are asynchronous, so they return immediately.
- **GPU executor** (CUDA streams and the GPU): drains the queue of launched kernels in order and does the actual math and communication.

```mermaid
flowchart LR
  subgraph DL["Dataloader · CPU workers"]
    W["read · decode<br/>transform · collate"] --> Q[("prefetch<br/>queue")]
  end
  subgraph TL["Training loop · CPU"]
    S["next(batch)<br/>H2D copy<br/>launch kernels"]
  end
  subgraph GX["GPU executor"]
    ST[["CUDA stream<br/>kernel queue"]] --> G["fwd · bwd<br/>all-reduce · step"]
  end
  Q -- "batch k+1" --> S
  S -- "async launch" --> ST
```

While the GPU is busy with step $k$, the training loop has already queued its work, and the workers are preparing batches $k+1, k+2, \dots$. The GPU stalls only when the training loop asks for a batch and the prefetch queue is empty. Prefetching hides short hiccups but not a sustained deficit: in steady state the dataloader must *produce* batches at least as fast as the GPUs *consume* them.

Producing a batch is more than a function call. Behind the dataloader sits a data-movement pipeline that moves raw bytes from blob storage (such as S3) over the network, through caches in RAM or NVMe, through CPU decode and augmentation, into pinned host memory, and finally across PCIe into GPU HBM. Each hop has its own bandwidth, latency, and contention, and the slowest one sets the ceiling.


# Storage Hierarchies and Data Flow

Every training sample travels the same path. It is fetched from storage, decoded and transformed on the CPU, batched, copied to the GPU, and consumed by the training step. Each hop runs on a different physical resource. This section maps that path and builds a first-principles model of its performance. Later sections cover how to implement each stage.

## The storage and transfer hierarchy

```mermaid
flowchart TB
  S[("Blob storage · S3<br/>PB+ · ~100 ms first byte")]
  DC[("Distributed cache<br/>10–100s TB · sub-ms to ms")]
  subgraph H["Training host"]
    NV[("Local NVMe<br/>15–30 TB")]
    D[("Host DRAM<br/>1–2 TB")]
    CPU["CPU<br/>decode · transform · collate<br/>112–128 cores"]
    G[("GPU HBM<br/>80–180 GB · 2–8 TB/s")]
  end
  S -.->|"cache fill"| DC
  S -->|"network · ≤12.5 GB/s per node"| D
  DC -->|"network · NIC 50–100 GB/s"| D
  NV <-->|"NVMe read / fill · 28–56 GB/s"| D
  D <-->|"memory bus · 410–563 GB/s"| CPU
  CPU -->|"PCIe host-to-device<br/>32–64 GB/s per GPU"| G
```

| Tier | Shared by | Capacity | Bandwidth | Latency |
|---|---|---|---|---|
| Blob storage (e.g. S3) | Whole region | Effectively unlimited | ≤100 Gb/s (12.5 GB/s) per instance; ≥5,500 GET/s per key prefix | ~100–200 ms to first byte |
| Distributed cache | Whole cluster | 10–100s of TB | Scales with cache nodes; each client capped by its NIC | Sub-ms to ms |
| Host NIC | One node | — | 50–100 GB/s on DGX (2 × 200–400 Gb/s); often less in the cloud | µs |
| Local NVMe (RAID 0) | One node | 15–30 TB | ~28–56 GB/s sequential read | ~100 µs |
| CPU and host DRAM | One node | 112–128 cores, 1–2 TB | ~410–563 GB/s | ~100 ns |
| PCIe host-to-device | One GPU | — | ~32 GB/s (Gen4 x16) to ~64 GB/s (Gen5 x16) per direction | µs |
| GPU HBM | One GPU | 80 GB (A100, H100) to 180 GB (B200) | 2 TB/s (A100) to 8 TB/s (B200) | — |

Four patterns in this table drive everything that follows:

1. **Bandwidth shrinks with distance from the GPU.** HBM moves 8 TB/s; a node pulls at most ~12.5 GB/s from S3, about 640× less. Capacity grows in the opposite direction. Each tier exists to bridge the gap between its neighbors.
2. **Latency spans six orders of magnitude**, from ~100 ms at blob storage to ~100 ns in DRAM. Far tiers deliver throughput only when many requests are in flight at once.
3. **Far tiers are shared.** Blob storage and the distributed cache serve every rank and every job, so they add contention and correlated slowdowns. Many ranks stall at once.
4. **Bytes change size along the way.** Tiers before the decoder carry compressed bytes; tiers after it carry decoded tensors, 10–100× larger (see the sample-size table in the introduction). A 1 GB/s stream from storage can become 100 GB/s of DRAM traffic after decode.

## The pipeline as a chain of shared resources

Model the input pipeline as a **resource-constrained dataflow graph with finite buffers**:

- **Stages** (fetch, cache lookup, decode, transform, collate, copy) do the work. Each consumes one or more physical resources: NIC bandwidth, NVMe bandwidth, CPU core-seconds, DRAM bandwidth, PCIe bandwidth.
- **Resources** are often shared by several stages. Decode and augmentation compete for the same cores. Cache fills and cache reads compete for the same NVMe drives. Input traffic can share a NIC with checkpoints.
- **Buffers** (request queues, worker queues, the prefetch queue) sit between stages and decouple them, but they are finite.

This model answers four questions, in order: what throughput the pipeline can sustain, how much concurrency it needs to get there, how much buffering protects the GPU from variance, and how variance at one rank spreads to the whole cluster.

Measure all work per **useful training sample**. Padding, filtered-out samples, bytes fetched but never used, and cache-fill writes all consume resources without producing training signal; charge them to the samples that do.

## The slowest resource sets the ceiling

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

## Worked example: a cache that makes training slower

A hypothetical 8-GPU node consumes 256 samples per step. With data already on the GPU, a step takes 80 ms, so the training ceiling is 3,200 samples/s. Each sample is 0.5 MB encoded, becomes a 4 MB tensor, and costs 12 ms of CPU. 60% of samples hit a local NVMe cache; misses fetch 1.6× the useful bytes from blob storage and fill the cache as they stream. The capacities below are measured under contention, so they sit well below the datasheet peaks in the hierarchy table.

| Resource          | Demand per sample          | Capacity       | Ceiling (samples/s) |
|-------------------|----------------------------|----------------|---------------------|
| Blob/NIC          | 0.4 × 1.6 × 0.5 = 0.32 MB  | 1.25 GB/s      | 3,906               |
| NVMe read + fill  | 0.6 × 0.5 + 0.32 = 0.62 MB | 4 GB/s         | 6,452               |
| **CPU**           | **0.012 core-s**           | **24 cores**   | **2,000**           |
| Host DRAM         | 12 MB of traffic           | 50 GB/s        | 4,167               |
| H2D               | 4 MB                       | 40 GB/s        | 10,000              |
| GPU               | 256 per 80 ms              | —              | 3,200               |

The CPU caps the pipeline at 2,000 samples/s. A step takes 256 / 2,000 = 128 ms instead of 80 ms, so the GPU waits 48 ms every step.

**Fix A: double the CPU** to 48 cores. The CPU ceiling rises to 4,000/s, the next bottleneck is the NIC at 3,906/s, and both exceed the GPU's 3,200/s. Training hits its ceiling: **1.6× faster**.

**Fix B: cache preprocessed tensors** on NVMe for half the samples, skipping their CPU work. CPU demand halves (ceiling 4,000/s), but each cached sample now reads a 4 MB tensor instead of 0.5 MB:

$$
D_{\mathrm{NVMe}} = 0.5 \times 4 + 0.5 \times 0.62 = 2.31\ \text{MB/sample} \;\Rightarrow\; 4{,}000 / 2.31 \approx 1{,}732\ \text{samples/s}.
$$

Training gets **slower** (148 ms steps instead of 128 ms), because the cache moved the bottleneck from CPU to NVMe. Always recompute every resource's demand after a change, not just the one you meant to save.

# On-Host Dataloader

## PyTorch DataLoader Anatomy

The `torch.utils.data.DataLoader` is the on-host end of the pipeline: it turns sample indices into batches sitting in pinned host memory, ready to copy to the GPU. With the default `num_workers=0`, it fetches, decodes, and collates every batch inside the training loop itself, so the GPU waits for all of it. With `num_workers > 0`, it switches to a multiprocess design (`_MultiProcessingDataLoaderIter` in [`dataloader.py`](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py)) in which dataset I/O, transforms, and collation run inside worker processes. The main process only dispatches indices and receives results; an optional pinning thread prepares host tensors for the copy; the training loop schedules the host-to-device copy and GPU work.

```mermaid
flowchart TB
  subgraph MP["Main process (one per rank)"]
    SA["Sampler · BatchSampler<br/>yields batch indices"]
    DI["Dispatcher<br/>_try_put_index"]
    PT["pin_memory thread"]
    DQ[("data_queue")]
    NX["__next__<br/>reorder buffer _task_info"]
    TL["Training loop<br/>batch.to(cuda, non_blocking=True)"]
  end
  IQ[("index_queue × num_workers<br/>one per worker")]
  subgraph WK["Worker processes × num_workers"]
    W["_worker_loop<br/>dataset.__getitems__ or dataset[i]<br/>→ collate_fn"]
  end
  RQ[("worker_result_queue<br/>shared by all workers")]
  SA --> DI
  DI -->|"(task_idx, indices)<br/>round-robin"| IQ
  IQ --> W
  W -->|"(task_idx, batch)<br/>tensors in shared memory"| RQ
  RQ --> PT
  PT -->|"page-locked batch"| DQ
  DQ --> NX
  NX -->|"batch k, in sampler order"| TL
  NX -.->|"each batch consumed<br/>dispatches one new task"| DI
```

Cylinders are queues (data at rest); rectangles are processes and threads (work); arrows show what moves between them. One batch flows through the system like this:

1. **Sample indices.** The sampler (and `BatchSampler`) in the main process produces the next list of sample indices.
2. **Dispatch.** `_try_put_index` tags the indices with a sequential task number and puts `(task_idx, indices)` on one worker's private `index_queue`, cycling through workers round-robin.
3. **Fetch and collate.** The worker's `_worker_loop` pulls the task and calls the fetcher. For a map-style dataset, the fetcher calls `dataset.__getitems__(indices)` if the dataset defines it, and otherwise `[dataset[i] for i in indices]`: one sample at a time. Then `collate_fn` merges the samples into a batch. Inside a worker, `default_collate` stacks tensors directly into shared memory.
4. **Return.** The worker puts `(task_idx, batch)` on the single `worker_result_queue` shared by all workers. Because the tensors already live in shared memory, the queue pickles only a handle to them, not the bytes.
5. **Pin.** With `pin_memory=True`, a thread in the main process copies each batch into page-locked (pinned) memory and forwards it to `data_queue`.
6. **Reorder and yield.** `__next__` takes results off `data_queue`. With the default `in_order=True`, a batch that arrives early waits in a reorder buffer (`_task_info`) until every earlier batch has been yielded.
7. **Refill.** Each batch handed to the training loop triggers exactly one new dispatch, keeping the pipeline primed.

### Mechanics that set performance

These details from the source map directly onto the performance model of the previous section:

- **Concurrency is one batch per worker.** A worker processes its tasks one at a time, and without `__getitems__` it fetches a batch's samples one after another. So the loader has at most `num_workers` batches, and often `num_workers` sample reads, in flight. That's $L$ in Little's law.
- **The prefetch budget counts tasks, not ready batches.** When an epoch starts, the iterator dispatches `prefetch_factor × num_workers` tasks (`prefetch_factor` defaults to 2) and then replaces each batch it yields with one new task. Outstanding work therefore never exceeds that budget, but the budget includes batches still being fetched or decoded. It caps the prefetch buffer $Q$ from above; it doesn't guarantee that $Q$ batches are ready.
- **Order is enforced in the main process.** Dispatch is round-robin, and with `in_order=True` the main process must yield batch $k$ before $k+1$. One slow batch holds back all the finished batches behind it.
- **Pinning is one serial thread.** All batches pass through a single `pin_memory` thread that copies them into pinned memory. That is an extra full copy of every batch, on one thread that shares the main process with the training loop. For large batches it can become the serial bottleneck.
- **Workers are single-threaded by default.** Each worker calls `torch.set_num_threads(1)` and seeds its random number generators with `base_seed + worker_id`, so augmentations differ across workers. Native libraries (OpenCV, decoders) may still spawn their own thread pools, which the core budget must account for.
- **Memory scales with the budget.** Up to `prefetch_factor × num_workers` batches can sit in shared memory at once, plus their pinned copies. Large decoded batches can exhaust `/dev/shm`, which container runtimes often size small by default.
- **Workers restart every epoch** unless `persistent_workers=True`. Each restart respawns the processes and, with the `spawn` start method, re-pickles the dataset object, which pauses the pipeline at every epoch boundary.


## DataLoader Optimizations

Each DataLoader knob acts on one term of the performance model. `num_workers` and `__getitems__` set the concurrency $L$ that hides read latency. `prefetch_factor` bounds the buffer $Q$ that absorbs jitter. `in_order` decides whether one slow batch stalls the batches behind it. The numbers below come from [a small benchmark script](/dataloader-bench.py) that simulates a remote read with a 150 ms sleep per sample (batch size 32, 8 workers; PyTorch 2.15, Apple M4 Max), so you can rerun it and change the parameters.

### More workers: concurrency = throughput × latency

The throughput ceiling assumes every resource is kept busy, and far tiers stay busy only with enough requests in flight. Little's law, $L = \lambda W$, says how many: in a steady system, the average number of items in progress $L$ equals their arrival rate $\lambda$ times the time $W$ each one spends in the system.

To pull 2,000 samples/s from S3 with one ~150 ms GET per sample, the loader must keep $2{,}000 \times 0.15 = 300$ requests in flight. A stock DataLoader keeps far fewer. Each worker handles one batch at a time and, by default, the fetcher reads that batch's samples one after another (`[dataset[i] for i in indices]`), so in-flight reads equal `num_workers`. With 8 workers that's $8 / 0.15 \approx 53$ samples/s whatever the network bandwidth; the benchmark measures 50.

Adding workers raises $L$ one read at a time, but each worker is a full process with its own memory, its own copy of the dataset object, and its own shared-memory buffers. Reaching 300 in flight with processes alone is impractical. The fixes are more concurrency per worker or fewer, larger requests, not faster hardware.

### Batched reads: concurrency inside each worker

If the dataset defines `__getitems__`, the fetcher calls it once with the whole batch's indices instead of looping over `__getitem__`. That lets one worker issue all of a batch's reads at once, for example with a thread pool. Threads work well here because waiting on I/O releases the GIL:

```python
import time
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.utils.data import Dataset, DataLoader

class RemoteDataset(Dataset):
    """Each sample costs one remote read with ~150 ms latency."""

    def __init__(self, n, latency=0.15, max_inflight=32):
        self.n, self.latency, self.max_inflight = n, latency, max_inflight
        self._pool = None  # created lazily inside each worker process

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        time.sleep(self.latency)  # stand-in for an S3 GET
        return torch.full((1024,), i)

    def __getitems__(self, indices):  # called once per batch by the fetcher
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.max_inflight)
        return list(self._pool.map(self.__getitem__, indices))

loader = DataLoader(RemoteDataset(100_000), batch_size=32, num_workers=8)
```

Now in-flight reads equal `num_workers × max_inflight` $= 8 \times 32 = 256$, for a predicted $256 / 0.15 \approx 1{,}700$ samples/s. The benchmark measures 1,470, about **29× the sequential loader** with the same 8 processes. Create the pool lazily, as above: the dataset object is pickled into each worker, and a thread pool can't be. Threads only overlap waiting. CPU-heavy decode written in Python still serializes on the GIL unless the decoder is native code that releases it.

### Prefetch buffers absorb jitter, not deficits

A prefetch queue holding $Q$ ready batches, with steps of $T_{\mathrm{step}}$ seconds, hides a stall of roughly $Q \times T_{\mathrm{step}}$. With 500 ms steps, riding out a 2 s slow read takes at least 4 ready batches. But a buffer only shifts work in time. If the average production rate is below the GPU's consumption rate, any buffer eventually drains.

In the DataLoader, the buffer is set by `prefetch_factor`. At most `prefetch_factor × num_workers` batches (16 with the defaults of 2 and 8 workers) are outstanding, counting both batches still being produced and batches finished but not yet consumed. So size the budget for jitter *plus* work in progress, and remember that every outstanding batch occupies shared memory and, with `pin_memory=True`, a pinned copy.

Don't rely on buffers alone; leave headroom on the bottleneck. Utilization sets how often buffers drain. Queueing theory (Kingman's approximation) says the average wait in front of a stage grows as $\rho/(1-\rho)$: 1 unit of delay at 50% utilization, 9 at 90%, 19 at 95%. A bottleneck running near 100% turns every small hiccup into a long stall.

### Synchronization amplifies the tail

As the introduction showed, data-parallel ranks all-reduce gradients every step, so a step finishes only when the slowest rank does. Let $W_r$ be how long rank $r$ waits for its batch, and $F(t)$ the probability that one rank's wait is at most $t$ seconds (the wait's cumulative distribution). If the $N$ ranks wait independently, a step avoids any wait longer than $t$ only if *every* rank does:

$$
\Pr\left(\max_r W_r \le t\right) = F(t)^N.
$$

The p99 wait is the value exceeded in only 1% of steps, i.e. $F(t) = 0.99$. A per-rank p99 is a cluster-wide disaster: with $N = 1{,}024$, the probability that *no* rank exceeds its p99 is $0.99^{1024} \approx 3 \times 10^{-5}$. To hold the cluster at p99, each rank needs to hold about p99.999. Shared tiers break the independence assumption: a slow storage service delays many ranks at once. Those correlated stalls can't be tuned away rank by rank; they have to be fixed at the shared tier. At scale, optimize the tail of the slowest rank, not the mean throughput of a typical rank.

### Out-of-order delivery: `in_order=False`

The DataLoader's default ordering creates exactly this kind of tail. With `in_order=True`, the main process dispatches batch indices to workers round-robin, up to `prefetch_factor` tasks per worker, and must yield batch $k$ before batch $k+1$. If the worker holding batch $k$ hits a slow read, batches $k+1, k+2, \dots$ sit finished in the reorder buffer while the training loop waits. That's **head-of-line blocking**: one slow read stalls the whole rank.

With `DataLoader(..., in_order=False)` (PyTorch 2.6+), two things change in the source:

1. **Yield order.** `__next__` returns whichever finished batch arrives first on the result queue instead of storing it for later.
2. **Dispatch.** A new task skips workers that already hold `prefetch_factor` outstanding tasks, rather than going strictly round-robin. A slow worker doesn't pile up more work behind its stuck read.

Neither change makes any worker faster. A slow read now delays only its own batch instead of every batch behind it. In the benchmark, 2% of batches hit an extra 2 s read and the training loop simulates a 50 ms GPU step:

| Setting          | Throughput      | Batch-wait p99 |
|------------------|-----------------|----------------|
| `in_order=True`  | 419 samples/s   | 1.29 s         |
| `in_order=False` | 565 samples/s   | ~0 s           |

The tail collapses because the other workers keep delivering while one is stuck. Throughput rises here too, because this loader has spare capacity; when the loader itself is the bottleneck, expect the tail to improve but not the mean.

One side effect for training: batches reach the rank in a different order from the sampler's. That's harmless with random sampling. It does matter if you need bit-exact reproducibility, or if you resume mid-epoch by counting batches yielded.


# Blob Storage: The Constraint

Training data lives in object storage (S3, GCS, Azure Blob) for good reasons. It is durable, effectively unlimited, cheap per byte stored, and readable by every team, pipeline, and tool. It is the right **source of truth**. It is the wrong place to read from on every training step.

## What blob storage looks like from a GPU node

| Property | Typical value (S3) | Why it hurts training |
|---|---|---|
| First-byte latency | Tens of ms at p50, 100–200 ms for large GETs, seconds at the tail | By Little's law, every 100 ms of latency must be paid for with in-flight requests |
| Path bandwidth | Each GET crosses a multi-hop north-south path (front-end NIC, oversubscribed uplinks, gateways, shared storage servers and disks); one TCP flow outside a placement group is capped at 5 Gb/s (~0.6 GB/s) | A stream runs at the speed of its narrowest, most contended hop, far below the GPU node's NIC; you need dozens of parallel ranged GETs |
| Request rate | ≥5,500 GET/s per partitioned prefix; partitions scale up gradually, returning `503 SlowDown` meanwhile | Thousands of ranks starting an epoch hit the same prefixes in the same second |
| Tenancy | Shared front ends, partitions, and network with every other tenant and job | Latency you can't control, correlated across all of your ranks |

Four properties follow from that table, and they map directly onto the performance model from earlier.

**Latency becomes concurrency.** On one of our multimodal training datasets, reading a single large, high-resolution image sample took about **1.6 s** from S3. A node that consumes 200 samples/s must therefore keep about 316 reads in flight, which means dozens of DataLoader processes per node, each with its own memory and CPU, all of it taken from the trainer.

**Bandwidth is set by the narrowest hop, not by the NIC.** A GPU cluster has two networks. The **east-west** fabric (EFA or InfiniBand, 3.2–6.4 Tb/s per node) connects GPUs to each other for collectives, is non-blocking within the cluster, and never leaves it. Traffic to blob storage goes **north-south** instead: out of the node's front-end NIC (300 Gb/s on a p6-b300), up through the rack and aggregation layers, through a VPC gateway, into a regional storage service, and finally to a storage server reading from shared disks.

```mermaid
flowchart LR
  G["GPU node<br/>front-end NIC"] --> T["Top-of-rack<br/>switch"]
  T -->|"oversubscribed<br/>uplinks"| A["Aggregation /<br/>spine"]
  A --> V["VPC gateway /<br/>region border"]
  V --> F["Storage front end<br/>(auth · routing)"]
  F --> N["Storage server<br/>(shared)"]
  N --> D[("Shared disks")]
```

A single stream crosses every one of those hops, and each hop is shared with someone else: other nodes in the rack, other jobs in the cluster, other tenants in the region. Its bandwidth is the minimum, over the hops $h$ on its path, of that hop's capacity $B_h$ divided among the $n_h$ flows sharing it at that moment:

$$
B_{\text{stream}} = \min_{h \,\in\, \text{path}} \frac{B_h}{n_h}.
$$

Several hops are narrow by design. Uplinks from the rack are oversubscribed because north-south traffic is normally a small fraction of east-west traffic. AWS caps any single TCP flow that leaves a placement group at 5 Gb/s. At the far end, the object you want sits on a few storage servers and disks that are serving many tenants at once; S3 is built mostly on hard drives, each delivering only around a hundred random reads per second, and a hot object or prefix concentrates load on exactly those devices. The result: a node with a 300 Gb/s front-end NIC still sees ~0.6 GB/s from any single S3 connection, and less whenever any hop on the path is busy. Throughput comes only from parallelism across many paths, and every additional connection adds request overhead and another chance to hit the slowest hop.

**Shared means correlated.** The [tail amplification](#synchronization-amplifies-the-tail) analysis assumed ranks stall independently. Blob storage breaks that assumption. When a prefix is being repartitioned, or a neighbor saturates the front end, *many ranks slow down at once*, and synchronous training waits for the slowest of them. No amount of per-rank tuning fixes a slowdown in a shared tier.

**Every epoch pays again.** Training reads the same dataset many times: across epochs, hyperparameter sweeps, ablations, and every restart after a failure. Blob storage keeps no memory of that reuse. Each pass crosses the same long, shared path again, with the same latency and the same narrow hops.

## Why a node can't read S3 at line rate

Per-node demand is simple to write down:

$$
B_{\text{node}} = \text{GPUs/node} \times \text{samples/s/GPU} \times \text{bytes/sample (on the wire)}.
$$

For image-scale samples, 8 GPUs × 50 samples/s × 4 MB ≈ **1.6 GB/s per node**. For heavy multimodal and video samples, 8 × 50 × 64 MB ≈ **25 GB/s per node**, two-thirds of a 300 Gb/s (37.5 GB/s) front-end NIC. The NIC could carry it. The question is what stops a node from actually pulling that much from blob storage.

Start with one connection. A GET of $S$ bytes pays a fixed time to first byte $T_{\text{first}}$ (request routing, authentication, locating the object, a disk seek), then streams at no more than the per-flow cap $B_{\text{flow}}$. Each connection carries one request at a time, so its throughput is

$$
X_{\text{conn}} = \frac{S}{T_{\text{first}} + S / B_{\text{flow}}},
$$

and filling a NIC of bandwidth $B_{\text{NIC}}$ takes $B_{\text{NIC}} / X_{\text{conn}}$ concurrent connections, issuing $B_{\text{NIC}} / S$ GETs per second. With $T_{\text{first}} = 50$ ms and $B_{\text{flow}} = 5$ Gb/s (0.625 GB/s):

| Request size $S$ | Time per GET | Per connection | Connections to fill 37.5 GB/s | GETs/s per node |
|---|---|---|---|---|
| 256 KB (one chunk) | ~50 ms | ~5 MB/s | ~7,200 | ~143,000 |
| 4 MB (one image) | ~57 ms | ~74 MB/s | ~500 | ~9,000 |
| 64 MB (one shard) | ~157 ms | ~430 MB/s | ~90 | ~560 |

Every row runs into a wall before the NIC does:

1. **Small requests are latency-bound.** A 256 KB GET spends 99% of its time waiting for the first byte. Reaching line rate takes thousands of connections in flight and ~143,000 GETs/s from one node, 26× the 5,500 GET/s that a single S3 prefix supports. Thousands of in-flight requests also means thousands of DataLoader threads, sockets, and buffers on the host.
2. **Large requests are flow-cap-bound.** A 64 MB GET mostly streams, but at 0.6 GB/s no matter how fast the NIC is. It still takes ~90 parallel connections, and a large object lives on a few storage servers and disks, so those connections pile onto the same far-end devices.
3. **Every byte costs host CPU.** TLS decryption, HTTP parsing, checksums, and kernel TCP processing cost roughly one core per 10–20 Gb/s received. Line rate needs 15–30 cores, the same cores that decode and augmentation need.
4. **The path is shared, and the minimum wins.** Even if one node opened enough connections, all of its flows share the rack's oversubscribed uplinks, the VPC gateway, and the storage service with every other node and tenant. Thirty-two nodes each pulling 37.5 GB/s is 1.2 TB/s of north-south traffic, which those links are not provisioned to carry. In practice, S3's guidance for a single instance tops out around 100 Gb/s (12.5 GB/s), a third of this NIC.

So the per-node ceiling from blob storage is set by request latency, per-flow caps, request-rate limits, host CPU, and the shared path, not by the NIC. And all of this describes the *average*. The [tail](#synchronization-amplifies-the-tail) of a shared service is wider still, and the worst moments are bursts: an epoch boundary or a restart of a 1,000-GPU job asks every rank for a cold start at once, on the same prefixes, through the same links.

# First Principles: Remove the Middle Layers

Strip the problem down to what must be true. Every rank must receive batch $k+1$ before it finishes step $k$, every step, *including at the slowest rank*. A distributed blob storage itself isn't the bottleneck. It holds the bytes durably and can serve enormous aggregate throughput. What limits dataloading throughput is how data is been transfered: everything *between* the bytes and the GPU. 

Go back through the previous section and ask, for each wall, which layer of the path put it there:

| Bottleneck | Introduced by | What removes it |
|---|---|---|
| ~50 ms to first byte, so small reads are latency-bound | Request routing, authentication, and object lookup in the storage service, plus a disk seek | A tier with µs access (NVMe) and no per-request service overhead |
| ~0.6 GB/s per flow | Traffic leaving the cluster's placement group | Traffic that stays inside the cluster (10–25 Gb/s per flow over TCP; no per-flow cap over RDMA) |
| Oversubscribed uplinks and gateways | The north-south hops out of the cluster | One east-west hop to a peer, or zero hops to a local disk |
| Per-prefix request rate; hot objects on a few disks | A multi-tenant service partitioned by key | Dedicated servers, with data striped across many of them |
| Host CPU per byte | HTTPS (TLS, HTTP parsing, checksums) over an untrusted path | A lightweight protocol inside a trusted network (TCP with `sendfile`, RDMA), or a local read |
| Wide, correlated tail | Sharing every layer with other tenants and jobs | Isolation: a tier that serves only your cluster |
| All of the above, every epoch | No memory of reuse along the path | Keeping the bytes after the first read |

Every row points at the same place: the layers between the storage service and the node. None of them is a property of the bytes.

## Working around the layers doesn't remove them

The usual fixes keep reading from blob storage and try to hide the middle layers. Each one hits the next wall in the [per-connection table](#why-a-node-cant-read-s3-at-line-rate):

- **Bigger requests.** Streaming formats (WebDataset, MosaicML MDS) pack samples into large shards, amortizing the first-byte latency. But a large GET is then capped at ~0.6 GB/s per flow, a node still needs ~90 connections to the same far-end servers, and shard-level shuffle only approximates a global shuffle.
- **More concurrency.** Thousands of in-flight requests hide latency, but run into the per-prefix request rate, host CPU, and the shared path.
- **Hedged reads and retries.** Duplicating slow requests trims the tail, but adds load to the very shared tier that causes it.
- **A preprocessing service in between** (tf.data service, Ray Data). It frees host CPU, but adds a hop instead of removing one, and ships decoded tensors that are 10–100× larger than the encoded samples.

These techniques are worth using, and later sections use several of them. But each one trades one layer's limit for another's. As long as every epoch crosses the same path, the path's slowest, most shared link sets the ceiling.

## Move the data inside the cluster

The bottlenecks can only be removed by taking the layers out of the path: put the training data in a tier **inside the cluster**, one east-west hop from the GPUs or on their local disks, on dedicated NVMe, behind a lightweight protocol. Blob storage is read once to fill it.

```mermaid
flowchart TB
  subgraph Before["Every read, every epoch"]
    direction LR
    G1["GPU node"] --> U["Uplinks ·<br/>gateway"] --> F["Storage<br/>service"] --> D1[("Shared<br/>disks")]
  end
  subgraph After["After the first read"]
    direction LR
    G2["GPU node"] -->|"1 hop"| P[("Peer NVMe")]
    G2 -->|"0 hops"| L[("Local NVMe")]
  end
```

The difference is physical, not incremental:

| Read from | Bandwidth per node | Latency | Shared with |
|---|---|---|---|
| Blob storage | ≤12.5 GB/s, ~0.6 GB/s per flow | ~50–100 ms | Every tenant in the region |
| Peer NVMe over the cluster network | Up to NIC line rate (37.5 GB/s on 300 Gb/s; more with RDMA) | 10s–100s of µs | Your cluster only |
| Local NVMe | 28–56 GB/s | ~100 µs | Your node only |

Roughly 1,000× lower latency, several times more bandwidth, and no other tenants. Reuse multiplies the effect: over $E$ epochs, the bytes that cross the north-south path fall from $E \times D$ to roughly $D$.

Three corollaries shape everything that follows:

1. **Blob storage stays the source of truth.** The in-cluster tier is a disposable, read-only replica. Losing it must cost performance, never correctness.
2. **Store encoded bytes, not decoded tensors.** Encoded samples are 10–100× smaller, so the tier holds more of the dataset and reads less per sample. (The [worked example](#worked-example-a-cache-that-makes-training-slower) shows how caching decoded tensors can move the bottleneck onto NVMe.)
3. **The question becomes *where* that tier lives.** It can be a specialized storage system next to the cluster, or the GPU nodes' own disks.

# Survey: Specialized High-Speed Storage

The established answer to "fast storage next to the GPUs" is a **parallel file system**. The products differ, but the architecture rhymes.

```mermaid
flowchart LR
  C["Client<br/>(GPU node)"] -->|"1 · open: get layout"| M["Metadata servers"]
  C -->|"2 · read stripes in parallel"| O1[("Storage server 1")]
  C --> O2[("Storage server 2")]
  C --> O3[("Storage server N")]
  O1 -.->|"hydrate / tier"| S[("Blob storage")]
  O2 -.-> S
  O3 -.-> S
```

- **Separate metadata from data.** Metadata servers answer *where* a file's bytes are. After that, clients read directly from storage servers, with no gateway in the data path.
- **Stripe files across many servers.** Each file is split into fixed-size stripes spread over many servers and drives. One client reading one file pulls from all of them in parallel, so **aggregate bandwidth scales with the number of servers**.
- **Fast transport.** RDMA (InfiniBand, RoCE, or EFA on AWS), kernel-bypass networking, and **GPUDirect Storage**, which DMAs from storage straight into GPU memory without a bounce through host memory.
- **Integration with object storage.** The file system presents a bucket as a namespace: it imports metadata, lazily hydrates objects on first access, and tiers cold data back out.

**Lustre** (Amazon FSx for Lustre, Azure Managed Lustre, Google Cloud Managed Lustre, DDN EXAScaler) is the HPC workhorse. Metadata servers (MDS) own the namespace and file layouts on metadata targets; object storage servers (OSS) serve file stripes from object storage targets; a kernel client talks to both over LNet (TCP or RDMA). FSx for Lustre links a file system to an S3 prefix, lazily loads each object on first read, and provisions throughput **per TiB of capacity** (for example 125–1,000 MB/s per TiB on Persistent-2). Recent versions add EFA and GPUDirect Storage. Each file system lives in a single availability zone.

**WEKA** is software-defined and runs on NVMe servers, either dedicated or converged onto application nodes. It shards metadata across *all* nodes instead of using dedicated metadata servers, runs its network stack in user space (DPDK) to bypass the kernel, protects data with distributed erasure coding, and tiers cold data to object storage behind one namespace.

**VAST** uses a disaggregated, shared-everything design: stateless front-end servers reach every flash enclosure over NVMe-oF, so any server can serve any request, and clients mount over NFS with RDMA and multipathing.

Others follow the same pattern: IBM Storage Scale (GPFS), Google Parallelstore (built on DAOS), and Hammerspace.

These systems are fast, and for the right workload they are the right answer. For a read-only training input path, they have four costs:

| Cost | Why it matters |
|---|---|
| **You pay for a second fleet of SSDs** | GPU nodes already ship with 15–30 TB of NVMe each, mostly idle. Provisioned throughput is tied to provisioned capacity. |
| **It scales separately from the GPU fleet** | Every cluster expansion needs a storage resizing decision, and a shared file system is a shared tier again, with noisy neighbors between jobs. |
| **Another copy to keep in sync** | Import and export with blob storage are explicit operations. In our case, a 57.6 TiB FSx file system had accumulated 5.7 TiB of data that existed nowhere else. |
| **It provides more than training needs** | POSIX semantics, writes, multi-client consistency, and durability are expensive features that an immutable, read-only input path never uses. |

# Invent and Simplify: A Cache on the GPU Nodes' NVMe

Look at the hardware we already own. A p6-b300 node has 8 × 3.84 TB of local NVMe, about **30 TB**, that training barely touches. Across 32 nodes that is roughly **800 TB of flash** with tens of GB/s of read bandwidth per node, already paid for, and sitting one network hop from every GPU.

So we put the cache there. A distributed cache that runs on the GPU nodes themselves has three properties no external system has:

- **$0 of incremental storage hardware.**
- **It scales with the GPU fleet.** Every node added to the cluster brings its own capacity, disk bandwidth, and NIC. Cache bandwidth grows in proportion to the demand.
- **No cross-AZ or cross-region traffic.** The cache is in the same placement as the GPUs, by construction.

The simplification comes from what we chose *not* to build. The cache is not a file system. It is a read-only replica of immutable, versioned datasets. It doesn't provide writes, POSIX semantics for arbitrary tools, checkpoint storage, or multi-writer consistency. That removes most of the hard parts of the parallel file systems above.

We adopted **[Curvine](https://github.com/CurvineIO/curvine)**, an open-source (Apache-2.0) distributed cache written in Rust, rather than build one. We chose it for three properties:

1. **Cache mode keeps blob storage authoritative**, with a 1:1 path mapping. An object is readable from S3 at the same path whether or not the cache is up. This ruled out JuiceFS, whose own chunk format makes the cache the source of truth.
2. **Rust, no garbage collector.** That means predictable tail latency compared to the JVM-based Alluxio, which was also slower on our benchmarks (0.6 vs 2.2 GiB/s for single-threaded 256 KB sequential reads).
3. **A simple, familiar architecture**: a Raft-replicated master, NVMe-backed workers, and a client library.

## Architecture

```mermaid
flowchart TB
  subgraph Node["GPU node × 32"]
    DL["DataLoader processes<br/>+ cache client"]
    W["Cache worker<br/>~25 TB NVMe"]
  end
  M["Masters × 3 · Raft<br/>namespace · block locations<br/>mount table · load jobs"]
  S3[("S3<br/>source of truth")]
  DL -->|"1 · block locations"| M
  DL -->|"2 · hit: read blocks<br/>(short-circuit if local)"| W
  DL -->|"miss: read inline"| S3
  DL -.->|"submit load job"| M
  M -.->|"assign fill"| W
  W -.->|"fill: temp → rename → valid"| S3
```

**Masters** (three replicas in a Raft group, on dedicated CPU nodes away from the GPUs) hold all metadata in RocksDB:

- The **namespace**: inodes, and each file's list of blocks.
- The **block location table**: which worker holds each block.
- The **mount table**: which path prefixes map to which S3 buckets, in cache mode.
- The **job runner**, which schedules cache fills onto workers.

**Workers** (one per GPU node, deployed as a StatefulSet with anti-affinity) store blocks as files on local NVMe and serve them over TCP using `sendfile`, so a hit costs no copies on the worker. They heartbeat every 3 s and report the blocks they hold to the master. We run 16 MB blocks and **one replica**: S3 is the durable copy, so a second replica would double the NVMe cost to avoid an occasional S3 read.

**Clients** are a library inside each DataLoader process. They ask the master where a file's blocks are, then read directly from the workers, or straight from local disk ("short-circuit") when the block is on the same node.

**The read path:**

1. The client asks the master for the file's block locations and checks that the cached copy is valid (complete, and not older than the S3 object).
2. **Hit:** read blocks from the local or a remote worker.
3. **Miss:** the client reads S3 directly, so the first reader isn't slowed down by cache writes, and submits an asynchronous load job. The master assigns a worker, which reads the object, writes it to a temporary file, renames it into place, and marks it valid.
4. Any error other than an authoritative "not found" (timeout, dead worker, short read) falls back to S3.

## Living next to the trainer

Co-locating the cache with training means it competes with the trainer for the same node. Three lessons:

- **Size thread pools from the cgroup, not the host.** The worker's runtime sized its thread pools from the host's 192 cores while its container was limited to 16 vCPU. CFS throttling pushed the p99 socket round trip to **14 ms against a 55 µs fabric floor**. Setting the pools explicitly and carving out CPU between the trainer and the worker (172 + 16 vCPU of 192) fixed it. It is the same bug as an unset `GOMAXPROCS` in a container.
- **Don't cache in tmpfs next to a trainer.** A RAM tier's pages are charged to the worker's cgroup and risk an OOM kill on the same node as the trainer. The kernel page cache over NVMe gives most of the benefit for free.
- **The disks are ephemeral.** Replacing or rebooting a node wipes its NVMe. The cache must be *disposable by design*, which shapes the failure handling below.

## Results

| Measurement | S3 (or cache lost) | Cache |
|---|---|---|
| One large high-resolution image sample | 1.58 s | **0.175 s** (9×) |
| 4 MB safetensors reads, 64 concurrent | 319 MB/s | **2,024 MB/s** warm (6.3×) |
| Training step time | 0.5 s | **0.3 s** |

The step-time row is a natural experiment. When a worker replacement silently lost about 5 TB of cached blocks (a bug described below), step time went from 0.3 s to 0.5 s and stayed there until the blocks were reloaded.

# Optimizing the Cache for Training

A general-purpose cache gets you the first order of magnitude. The rest comes from fitting it to how training actually reads.

## The read path: a concurrency × latency product

Production pods plateaued at **~6.5 GB/s** per node against a 37.5 GB/s NIC. Tracing the client showed the plateau wasn't the network. It was the same Little's law product as the DataLoader, one level down:

- The client reads each block in **128 KB chunks, one request outstanding at a time** (stop-and-wait).
- Each reader uses **one TCP connection**, which AWS caps at 5–10 Gb/s per flow.
- Parallel readers turn on only for files over **10 GB**, larger than any training shard.

Per-stream bandwidth with stop-and-wait is the chunk size divided by the time per chunk:

$$
BW_{\text{stream}} \approx \frac{C}{\mathrm{RTT} + C / B_{\text{flow}} + t_{\text{server}}} \approx \frac{128\ \text{KB}}{200\text{–}330\ \mu\text{s}} \approx 0.4\text{–}0.65\ \text{GB/s}.
$$

At 6.5 GB/s, only 10–16 streams are effectively in flight per node: a handful of DataLoader workers, each with about one read outstanding. The levers, in order of cost:

| Lever | Effect |
|---|---|
| Larger chunks (1–4 MB) | 8–32× fewer round trips per byte; one stream reaches the per-flow cap |
| Parallel readers for shard-sized files | Several flows per file, past the per-flow cap |
| Client-side sub-range splitting | Split a large ranged read into concurrent block-aligned pieces, each on its own flow and often a different worker |
| ENA Express | Moves TCP onto AWS's SRD transport; 25 Gb/s per flow |
| Remove client copies | Skip zero-filling the buffer and copy chunks once; frees DataLoader CPU |
| Pipelined or credit-based streaming | Keep $W$ chunks in flight per stream, or let the worker push; per-stream bandwidth becomes $\min(B_{\text{flow}}, W C / \mathrm{RTT})$ |
| RDMA over EFA | No per-flow cap, near-zero CPU per byte, but it shares NICs with NCCL collectives; worth it only once TCP hits its CPU-per-byte limit |

## Metadata off the hot path

Every `open` costs one master RPC, served under a single global namespace lock that is also held, exclusively, by cache fills and block reports. Whether that matters depends on the data layout: one file per Zarr chunk can mean hundreds of thousands of opens per second, while one open per shard is a few thousand. In order:

1. **Fix the layout.** Shard small objects into larger files, and read them with ranged reads.
2. **Cache metadata on the client.** Training data is immutable, so a file's status and block list can be cached indefinitely, keyed by dataset version. Block *locations* change when workers die, so use them optimistically: on a failed read, invalidate, refetch, and tell the master the location was bad.
3. **Cache shard indexes.** A sharded read is an index read followed by a chunk read; caching the index halves the round trips.
4. **Only then scale out the master**, by federating independent master groups per dataset group.

## Failure recovery: optional, never wrong

The cache contract is that it may be slow or absent, but it may never return wrong, partial, or falsely missing data. In machine learning, wrong data is worse than slow data, because it silently corrupts experiments instead of failing them. That contract is enforced at the client boundary:

- **A successful read delivered every byte it promised.** We saw intermittent *empty* reads from entries still being filled and from a length that raced the reader. Any short read is now an error, which falls back to S3.
- **"Not found" must mean not found.** On a cache-mode mount, the cache's not-found has already consulted S3, so it is authoritative and makes no further S3 calls. Every other error falls back. Getting this wrong once caused training workers to silently skip samples.

**Stale locations are the classic bug of this architecture.** The master's block-location table is *soft state*, rebuilt from worker reports, as in HDFS. It can disagree with reality in both directions: a replaced worker with a wiped disk re-registers under a new ID while its old locations survive ("ghost" locations), and a delayed report can resurrect a block that was invalidated. Clients fell back to S3 silently, the reload logic checked file validity rather than live locations, and so the cache never healed. That is the incident that cost us 5 TB of cached blocks and 0.2 s per step. The fixes, from patch to principle:

- Validate reported blocks against the inode's current block list, atomically with the commit (our upstream fix).
- **Client-reported read failures**, so the master drops a bad location within seconds.
- **Worker incarnation epochs**: accept a report only from the worker's current session.
- Consider a design with *no* location table at all (below).

**Dead workers must be detected in seconds, not minutes.** A pooled connection to a worker that died without closing its sockets looks healthy until a read on it stalls for the full 60 s timeout, separately in every DataLoader process. The defenses: TCP keepalive and `TCP_USER_TIMEOUT` measured in seconds, per-chunk deadlines near a few times p99 instead of 120 s, evicting a worker's whole connection pool on its first hard failure, and subscribing to cluster membership so departed workers are dropped proactively.

**Protect the source of truth during an outage.** When the cache is down, every read falls back to S3 at once. A **circuit breaker** stops paying the timeout on every read, and a shared **fallback budget** (a token bucket) prevents a thundering herd of `503 SlowDown`.

**Replication doesn't protect against correlated failures.** Our worst outage came from an unrotated log file that filled the disks of all three masters; Kubernetes evicted all three for disk pressure, and their journals came back corrupt. Raft tolerates independent failures, not the same bug on every replica. For a read cache, the right recovery is cheap: rebuild empty and refill from S3.

**Pre-warm, don't wait for organic refill.** Refilling a wiped worker one miss at a time takes weeks. Bulk load jobs at job admission bring a node back in hours.

## Locality-aware caching and scheduling

Co-locating cache and GPUs doesn't by itself make reads local. Under a **global shuffle**, any sample is read by a random one of the $N$ nodes, so a block is on the reading node with probability $1/N$: about 3% on 32 nodes. What matters at that point is aggregate bandwidth and an even spread of blocks across workers, not locality.

Locality has to be *designed in*, and data-parallel training allows it. Which rank processes a sample doesn't matter, because gradients are averaged across ranks. A **cache-aware sampler** gives each rank, every epoch, a fresh random permutation of the samples cached *on its own node*, with blocks hash-partitioned across nodes. Each global batch is then a stratified sample over random partitions, which is statistically close to a uniform shuffle, and reads go from $1/N$ local to nearly 100% local. The costs are balancing partitions of uneven size and remapping on failure; rendezvous hashing keeps the remap to $1/N$ of the data.

At larger scale, the same idea extends to the scheduler:

- **Dataset-affine placement.** Place each dataset on a *cell* of nodes, sized by the read bandwidth it needs rather than its capacity, so its traffic stays within a rack or network block instead of crossing an oversubscribed spine.
- **Cache-aware scheduling.** Prefer to schedule a job onto the cell where its dataset is already warm, using soft affinity and delay scheduling, never hard constraints, so GPUs never sit idle waiting for locality. Kueue's topology-aware scheduling and admission checks are natural hooks; an admission check can also trigger the pre-warm.
- **Dataset-granular eviction.** Evict whole datasets, not least-recently-used blocks, so one job's cold scan can't evict another job's working set.

## Taming the tail under synchronous training

Synchronous training turns each rank's p99.999 into the cluster's step time. The cache removes the biggest source of tail latency, the shared blob store, but the remaining tail needs explicit work:

- **Prefetch from the known future.** The sampler is seeded, so the whole epoch's access order is computable in advance. A prefetcher that runs minutes ahead of training turns tail latency into a buffering problem.
- **Evict for epochs, not recency.** When the dataset is larger than the cache and every epoch reshuffles, the reuse distance of every sample is a full epoch. LRU then achieves the hit rate of simply pinning a fixed fraction of the dataset, while constantly churning NVMe writes and S3 refills. Pin a stable subset, or evict the block needed furthest in the future (Belady's algorithm is implementable here, because the future is known).
- **Hedge slow reads.** After a read exceeds the p95 latency, issue a duplicate to another source (another replica, or S3), under a budget that caps the extra load.
- **Fail fast to the fallback.** Short per-chunk deadlines and the circuit breaker bound the worst case of any one read.
- **Don't let one slow batch block the others.** [`in_order=False`](#out-of-order-delivery-in_orderfalse) keeps a slow read from stalling the finished batches behind it.
- **Measure the stall, per rank.** Export each rank's `data_wait / step_time` and alert on the slowest rank, not the average. The data-stall fraction is the metric that ties every optimization in this post back to GPU utilization.


# Reference

Dataloading pipeline performance modeling
https://arxiv.org/pdf/2609.

https://arxiv.org/pdf/2504.09844
https://spcl.inf.ethz.ch/Publications/.pdf/dryden-nopfs.pdf

https://spcl.inf.ethz.ch/Publications/.pdf/dryden-nopfs.pdf?utm_source=chatgpt.com_