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

You launch a multimodal training job on a cluster of B300 GPUs, and the profiler shows the GPUs sitting idle between steps, waiting for the next batch. Adding DataLoader workers helps a little, then stops helping. The data lives in S3, the NIC is mostly idle, and the GPUs still wait. **Why can't the input pipeline keep up with the GPUs, and what does it take to keep them fed?**

By the end of this post, you'll be able to model any data-loading pipeline as a chain of shared resources, find the stage that sets its ceiling, and choose the fix that removes that bottleneck instead of moving it somewhere else. The path there follows the bytes from the GPU outward:

1. **A performance model** for the whole pipeline: the slowest resource sets the ceiling, latency must be paid for with concurrency, and synchronization turns one rank's tail into the cluster's step time.
2. **The on-host DataLoader:** how PyTorch's DataLoader works inside, and which knobs raise concurrency and absorb jitter.
3. **Blob storage:** why a GPU node can't read S3 anywhere near its NIC's line rate, and why the fix is to remove the layers between storage and GPU rather than work around them.
4. **Where the data should live:** specialized parallel file systems compared with a distributed cache on the GPU nodes' own NVMe.
5. **The cache read path:** each stage of a read through the cache, what limits it, and what removes the limit.

# Introduction

Large models are trained on clusters of GPUs, and the most common way to scale up training is **data parallelism**: every *rank* holds a replica of the model and consumes its own unique slice of each global batch. A rank is one GPU, or a group of GPUs when the model itself is also split with tensor or pipeline parallelism. Every training step on every rank runs the same loop:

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

These models are data hungry. A single video clip carries about 100,000× the decoded bytes of a text sample, and training consumes millions of clips. Each step pulls more bytes from storage and expands them more than 100× in the decoder. As models grow and shift toward richer media, the data-loading throughput they demand grows faster than the hosts that feed them.

**Synchronization amplifies every stall.** Step 4 is a barrier, so the cluster runs at the pace of its slowest rank. If each rank independently stalls on data in 1% of steps, an 8-GPU job hits a stall in about 8% of steps. A 1,024-GPU job hits one in nearly every step ($1 - 0.99^{1024} \approx 99.997\%$). Tail latency at a single rank becomes the cluster's median step time.

An idle GPU still costs the same per hour. A dataloader that leaves GPUs waiting 10% of the time on a 1,000-GPU cluster wastes the equivalent of 100 GPUs.

The GPU waits on data less than this loop suggests, because four components run concurrently:

- **Data storage** (blob storage such as S3, optionally fronted by a cache): holds the encoded samples and serves the dataloader's read requests over the network or from local disk.
- **Dataloader** (CPU worker processes): reads samples from storage, decodes, transforms, and collates them into batches, then parks the batches in a bounded prefetch queue.
- **Training loop** (the Python main process): pulls the next batch from the queue, issues the host-to-device copy, and *launches* the forward, backward, and optimizer kernels. Launches are asynchronous, so they return immediately.
- **GPU executor** (CUDA streams and the GPU): drains the queue of launched kernels in order and does the actual math and communication.

```mermaid
flowchart LR
  subgraph DS["Data storage"]
    B[("blob storage<br/>· cache")]
  end
  subgraph DL["Dataloader · CPU workers"]
    W["read · decode<br/>transform · collate"] --> Q[("prefetch<br/>queue")]
  end
  subgraph TL["Training loop · CPU"]
    S["next(batch)<br/>H2D copy<br/>launch kernels"]
  end
  subgraph GX["GPU executor"]
    KQ[["CUDA stream<br/>kernel queue"]] --> G["fwd · bwd<br/>all-reduce · step"]
  end
  B -- "encoded samples" --> W
  Q -- "batch k+1" --> S
  S -- "async launch" --> KQ
```

While the GPU is busy with step $k$, the training loop has already queued its work, and the workers are reading and preparing batches $k+1, k+2, \dots$. The GPU stalls only when the training loop asks for a batch and the prefetch queue is empty. Prefetching hides short hiccups but not a sustained deficit: in steady state the dataloader must *produce* batches at least as fast as the GPUs *consume* them.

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

The same model applies to every stage of the pipeline. The next section starts with the stage closest to the GPU: the dataloader on each host.

# The On-Host DataLoader

## PyTorch DataLoader anatomy

The `torch.utils.data.DataLoader` is the on-host end of the pipeline: it turns sample indices into batches sitting in pinned host memory, ready to copy to the GPU. With the default `num_workers=0`, it fetches, decodes, and collates every batch inside the training loop itself, so the GPU waits for all of it. With `num_workers > 0`, it switches to a multiprocess design (`_MultiProcessingDataLoaderIter` in [`dataloader.py`](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py) [1]) in which dataset I/O, transforms, and collation run inside worker processes. The main process only dispatches indices and receives results; an optional pinning thread prepares host tensors for the copy; the training loop schedules the host-to-device copy and GPU work.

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

- **Concurrency is one batch per worker.** A worker processes its tasks one at a time, and without `__getitems__` it fetches a batch's samples one after another. So the loader has at most `num_workers` batches, and often `num_workers` sample reads, in flight. That is the concurrency $L$ in Little's law, covered below.
- **The prefetch budget counts tasks, not ready batches.** When an epoch starts, the iterator dispatches `prefetch_factor × num_workers` tasks (`prefetch_factor` defaults to 2) and then replaces each batch it yields with one new task. Outstanding work therefore never exceeds that budget, but the budget includes batches still being fetched or decoded. It caps the prefetch buffer $Q$ from above; it doesn't guarantee that $Q$ batches are ready.
- **Order is enforced in the main process.** Dispatch is round-robin, and with `in_order=True` the main process must yield batch $k$ before $k+1$. One slow batch holds back all the finished batches behind it.
- **Pinning is one serial thread.** All batches pass through a single `pin_memory` thread that copies them into pinned memory. That is an extra full copy of every batch, on one thread that shares the main process with the training loop. For large batches it can become the serial bottleneck.
- **Workers are single-threaded by default.** Each worker calls `torch.set_num_threads(1)` and seeds its random number generators with `base_seed + worker_id`, so augmentations differ across workers. Native libraries (OpenCV, decoders) may still spawn their own thread pools, which the core budget must account for.
- **Memory scales with the budget.** Up to `prefetch_factor × num_workers` batches can sit in shared memory at once, plus their pinned copies. Large decoded batches can exhaust `/dev/shm`, which container runtimes often size small by default.
- **Workers restart every epoch** unless `persistent_workers=True`. Each restart respawns the processes and, with the `spawn` start method, re-pickles the dataset object, which pauses the pipeline at every epoch boundary.


## DataLoader optimizations

Each DataLoader knob acts on one term of the performance model. `num_workers` and `__getitems__` set the concurrency $L$ that hides read latency. `prefetch_factor` bounds the buffer $Q$ that absorbs jitter. `in_order` decides whether one slow batch stalls the batches behind it. The numbers below come from [a small benchmark script](/dataloader-bench.py) that simulates a remote read with a 150 ms sleep per sample (batch size 32, 8 workers; PyTorch 2.15, Apple M4 Max), so you can rerun it and change the parameters.

### More workers: concurrency = throughput × latency

The throughput ceiling assumes every resource is kept busy, and far tiers stay busy only with enough requests in flight. Little's law [2], $L = \lambda W$, says how many: in a steady system, the average number of items in progress $L$ equals their arrival rate $\lambda$ times the time $W$ each one spends in the system.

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

The p99 wait is the value exceeded in only 1% of steps, i.e. $F(t) = 0.99$. A per-rank p99 is a cluster-wide disaster: with $N = 1{,}024$, the probability that *no* rank exceeds its p99 is $0.99^{1024} \approx 3 \times 10^{-5}$. To hold the cluster at p99, each rank needs to hold about p99.999. Shared tiers break the independence assumption: a slow storage service delays many ranks at once. Those correlated stalls can't be tuned away rank by rank; they have to be fixed at the shared tier. At scale, optimize the tail of the slowest rank, not the mean throughput of a typical rank [3].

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

These knobs raise concurrency and absorb jitter on the host. They can't speed up the tier the DataLoader reads from. For most training data, that tier is blob storage.

# Blob Storage: The Constraint

Training data lives in object storage (S3, GCS, Azure Blob) for good reasons. It is durable, effectively unlimited, cheap per byte stored, and readable by every team, pipeline, and tool. It is the right **source of truth**. It is the wrong place to read from on every training step.

## What blob storage looks like from a GPU node

| Property | Typical value (S3) | Why it hurts training |
|---|---|---|
| First-byte latency | Tens of ms at p50, 100–200 ms for large GETs, seconds at the tail | By Little's law, every 100 ms of latency must be paid for with in-flight requests |
| Path bandwidth | Each GET crosses a multi-hop north-south path (front-end NIC, oversubscribed uplinks, gateways, shared storage servers and disks); one TCP flow outside a placement group is capped at 5 Gb/s (~0.6 GB/s) | A stream runs at the speed of its narrowest, most contended hop, far below the GPU node's NIC; you need dozens of parallel ranged GETs |
| Request rate | ≥5,500 GET/s per partitioned prefix; partitions scale up gradually, returning `503 SlowDown` meanwhile [4] | Thousands of ranks starting an epoch hit the same prefixes in the same second |
| Tenancy | Shared front ends, partitions, and network with every other tenant and job | Latency you can't control, correlated across all of your ranks |

Four properties follow from that table, and they map directly onto the performance model from earlier.

**Latency becomes concurrency.** Reading a single large, high-resolution image sample from S3 can take about **1.6 s**. A node that consumes 200 samples/s must therefore keep about 316 reads in flight, which means dozens of DataLoader processes per node, each with its own memory and CPU, all of it taken from the trainer.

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
4. **The path is shared, and the minimum wins.** Even if one node opened enough connections, all of its flows share the rack's oversubscribed uplinks, the VPC gateway, and the storage service with every other node and tenant. A hundred nodes each pulling 37.5 GB/s is 3.75 TB/s of north-south traffic, which those links are not provisioned to carry. In practice, S3's guidance for a single instance tops out around 100 Gb/s (12.5 GB/s), a third of this NIC.

So the per-node ceiling from blob storage is set by request latency, per-flow caps, request-rate limits, host CPU, and the shared path, not by the NIC. And all of this describes the *average*. The [tail](#synchronization-amplifies-the-tail) of a shared service is wider still, and the worst moments are bursts: an epoch boundary or a restart of a 1,000-GPU job asks every rank for a cold start at once, on the same prefixes, through the same links.

# First Principles: Remove the Middle Layers

Strip the problem down to what must be true. Every rank must receive batch $k+1$ before it finishes step $k$, every step, *including at the slowest rank*. The blob storage service itself isn't the bottleneck. It holds the bytes durably and can serve enormous aggregate throughput. What limits data-loading throughput is how the data travels: everything *between* the bytes and the GPU.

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
- **A preprocessing service in between** (tf.data service [5], Ray Data, MegaScale-Data [6]). It frees host CPU, but adds a hop instead of removing one, and ships decoded tensors that are 10–100× larger than the encoded samples.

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

**Lustre** (Amazon FSx for Lustre, Azure Managed Lustre, Google Cloud Managed Lustre, DDN EXAScaler) is the HPC workhorse. Metadata servers (MDS) own the namespace and file layouts on metadata targets; object storage servers (OSS) serve file stripes from object storage targets; a kernel client talks to both over LNet (TCP or RDMA). FSx for Lustre links a file system to an S3 prefix, lazily loads each object on first read, and provisions throughput **per TiB of capacity** (for example 125–1,000 MB/s per TiB on Persistent-2). Recent versions add EFA and GPUDirect Storage [7]. Each file system lives in a single availability zone.

**WEKA** is software-defined and runs on NVMe servers, either dedicated or converged onto application nodes. It shards metadata across *all* nodes instead of using dedicated metadata servers, runs its network stack in user space (DPDK) to bypass the kernel, protects data with distributed erasure coding, and tiers cold data to object storage behind one namespace.

**VAST** uses a disaggregated, shared-everything design: stateless front-end servers reach every flash enclosure over NVMe-oF, so any server can serve any request, and clients mount over NFS with RDMA and multipathing.

Others follow the same pattern: IBM Storage Scale (GPFS), Google Parallelstore (built on DAOS), and Hammerspace.

These systems are fast, and for the right workload they are the right answer. For a read-only training input path, they have four costs:

| Cost | Why it matters |
|---|---|
| **You pay for a second fleet of SSDs** | GPU nodes already ship with 15–30 TB of NVMe each, mostly idle. Provisioned throughput is tied to provisioned capacity. |
| **It scales separately from the GPU fleet** | Every cluster expansion needs a storage resizing decision, and a shared file system is a shared tier again, with noisy neighbors between jobs. |
| **Another copy to keep in sync** | Import and export with blob storage are explicit operations. |
| **It provides more than training needs** | POSIX semantics, writes, multi-client consistency, and durability are expensive features that an immutable, read-only input path never uses. |

# Invent and Simplify: A Cache on the GPU Nodes' NVMe

Those costs point to an alternative: the GPU nodes already have NVMe disks attached. A p6-b300 node has 8 × 3.84 TB of local NVMe, about **30 TB**, that training barely touches. A cluster of 100 such nodes holds roughly **3 PB of flash**, with tens of GB/s of read bandwidth per node, already paid for, and sitting one network hop from every GPU.

So put the cache there. A distributed cache that runs on the GPU nodes themselves has three properties no external system has:

- **$0 of incremental storage hardware.**
- **It scales with the GPU fleet.** Every node added to the cluster brings its own capacity, disk bandwidth, and NIC. Cache bandwidth grows in proportion to the demand.
- **No cross-AZ or cross-region traffic.** The cache is in the same placement as the GPUs, by construction.

The simplification comes from what the design chooses *not* to build. The cache is not a file system. It is a read-only replica of immutable, versioned datasets. It doesn't provide writes, POSIX semantics for arbitrary tools, checkpoint storage, or multi-writer consistency. That removes most of the hard parts of the parallel file systems above.

You don't have to build the engine from scratch. **[Curvine](https://github.com/CurvineIO/curvine)**, an open-source (Apache-2.0) distributed cache written in Rust [8], fits this design for three reasons:

1. **Cache mode keeps blob storage authoritative**, with a 1:1 path mapping. An object is readable from S3 at the same path whether or not the cache is up. JuiceFS doesn't fit this requirement: its own chunk format makes the cache the source of truth.
2. **Rust, no garbage collector.** That means predictable tail latency compared to JVM-based caches such as Alluxio.
3. **A simple, familiar architecture**: a Raft-replicated master, NVMe-backed workers, and a client library.

## Architecture: masters, workers, and clients

```mermaid
flowchart TB
  subgraph Node["GPU node × N"]
    DL["DataLoader processes<br/>+ cache client"]
    W["Cache worker<br/>~30 TB NVMe"]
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

**Masters** form the metadata service: three replicas in a Raft group, on dedicated CPU nodes away from the GPUs. They hold all metadata in RocksDB:

- The **namespace**: inodes, and each file's list of blocks.
- The **block location table**: which worker holds each block.
- The **mount table**: which path prefixes map to which S3 buckets, in cache mode.
- The **job runner**, which schedules cache fills onto workers.

**Workers** (one per GPU node) store blocks as files on local NVMe and serve them over TCP using `sendfile`, so a hit costs no copies on the worker. They heartbeat every 3 s and report the blocks they hold to the master. A typical configuration uses 16 MB blocks and **one replica**: S3 is the durable copy, so a second replica would double the NVMe cost to avoid an occasional S3 read.

**Clients** are a library inside each DataLoader process. They ask the master where a file's blocks are, then read directly from the workers, or straight from local disk ("short-circuit") when the block is on the same node.

**The read path:**

1. The client asks the master for the file's block locations and checks that the cached copy is valid (complete, and not older than the S3 object).
2. **Hit:** read blocks from the local or a remote worker.
3. **Miss:** the client reads S3 directly, so the first reader isn't slowed down by cache writes, and submits an asynchronous load job. The master assigns a worker, which reads the object, writes it to a temporary file, renames it into place, and marks it valid.
4. Any error other than an authoritative "not found" (timeout, dead worker, short read) falls back to S3.

## Living next to the trainer

Co-locating the cache with training means it competes with the trainer for the same node. Three lessons:

- **Size thread pools from the cgroup, not the host.** Runtimes often size their thread pools from the host's core count (192 vCPU on a p6-b300) even when the worker's container is limited to, say, 16 vCPU. CFS throttling then pushes the p99 socket round trip from tens of µs to milliseconds. Size the pools explicitly, and give the worker a fixed CPU budget carved out of the trainer's. It is the same bug as an unset `GOMAXPROCS` in a container.
- **Don't cache in tmpfs next to a trainer.** A RAM tier's pages are charged to the worker's cgroup and risk an OOM kill on the same node as the trainer. The kernel page cache over NVMe gives most of the benefit for free.
- **The disks are ephemeral.** Replacing or rebooting a node wipes its NVMe. The cache must be *disposable by design*: losing a node's blocks costs refills from S3, never correctness.

## Representative results

On p6-b300 nodes, a warm cache changes per-read numbers by close to an order of magnitude:

| Measurement | S3 | Cache (warm) |
|---|---|---|
| One large high-resolution image sample | 1.58 s | **0.175 s** (9×) |
| 4 MB object reads, 64 concurrent | 319 MB/s | **2,024 MB/s** (6.3×) |

Losing the cache shows the same effect in reverse: when cached blocks disappear and reads fall back to S3, step time regresses until the blocks are reloaded.

# Optimizing the Cache Read Path

A general-purpose cache gets you the first order of magnitude. The rest comes from fitting it to how training actually reads, because a warm cache can still starve the GPUs. The cache takes the north-south layers out of the path, but a read through it crosses a new chain of stages, shown below. The [performance model](#the-slowest-resource-sets-the-ceiling) applies to each one: the tightest stage sets the throughput, and every stage's latency must be paid for with concurrency.

```mermaid
sequenceDiagram
  participant D as DataLoader
  participant C as Cache client
  participant M as Metadata service
  participant W as Worker
  participant S as S3
  D->>C: read(file, range)
  C->>M: 1 · look up blocks
  M-->>C: block → worker
  C->>W: 2–3 · open block, request chunks
  W->>W: read NVMe
  W-->>C: chunks
  C-->>D: buffer
  Note over C,S: on a miss: read S3, then fill a worker
```

## Tracing one node's reads

Start with a concrete node: 8 GPUs, each fed by 2 DataLoader workers, each worker reading one file at a time. That is 16 reads in flight. Suppose the cache client pulls each block from the worker in 128 KB chunks and waits for each chunk before requesting the next, a simple protocol that many clients use by default.

One chunk costs a network round trip (~50–80 µs inside an AWS cluster), the time to push 128 KB through one TCP flow (105–210 µs at AWS's 5–10 Gb/s per-flow cap), and some server and client time (~20–40 µs). That is ~200–330 µs per 128 KB, or **0.4–0.65 GB/s per stream**. Sixteen streams deliver **6.5–10 GB/s**, against a 300 Gb/s (37.5 GB/s) NIC.

The NIC is three-quarters idle. Disk, CPU, and network all have headroom. The node is limited by the same Little's law product as the DataLoader, one level down: too few streams, each too slow. The rest of this section walks the read path stage by stage. Each stage names what happens, what limits it, and what removes the limit.

## 1. Metadata: one lookup per open becomes the hot spot

**What happens.** Before reading, the client asks the metadata service which blocks make up the file and which worker holds each block.

**The limit.** In a design with a central metadata service, this is one RPC per `open`, and the same service also handles control-plane work such as cache fills, block reports from workers, and eviction. Demand scales with the number of files, not bytes. A 1,024-GPU job reading 20 samples/s per GPU opens about 20,000 files/s if each sample is one file. If each sample is stored as 50 small chunk files, it opens about **1,000,000 files/s**. A restart is worse: every rank reopens everything in the same few seconds.

**What removes it:**

1. **Fewer, larger files.** Pack small objects into shards and read them with ranged reads. This cuts lookups by the packing factor (50× in the example above) and makes every later fix cheaper.
2. **Cache metadata on the client.** Training data is immutable, so a file's size and block list never change for a given dataset version and can be cached indefinitely. Share the cache per node rather than per process, and keep it on local disk so a restart doesn't stampede the metadata service. Block locations, however, *do* change when workers die or are replaced. Use cached locations optimistically; on a failed read, invalidate, refetch, and report the bad location so the metadata service can fix it.
3. **Batch lookups at job start.** One call that returns every file and block under a dataset prefix replaces millions of individual lookups.
4. **Distribute the metadata service.** When the remaining load still exceeds one server, spread the metadata across machines. A single Raft group sends every write, and often every read, through one leader, so adding replicas adds durability but not throughput. Do this last: it is the most expensive fix, and the first three remove most of the load. The options, in rising order of cost:

| Option | How it works | Gains | Costs |
|---|---|---|---|
| **Follower reads** | Raft followers serve lookups, using a read index or leader lease to stay consistent | Read capacity scales with the replica count; no partitioning | Block locations are often leader-only soft state, rebuilt from worker reports rather than replicated through the log. Followers need workers to report to every replica, as HDFS DataNodes report to both NameNodes [9]. |
| **Static federation** | Partition the namespace by dataset or path prefix; each partition is an independent metadata group; the client routes with a static map | Metadata capacity scales linearly; each partition is its own failure domain. Training never renames across datasets, so no transaction spans partitions. | Workers must belong to one group (fragmenting cache capacity) or serve several groups with a separate block pool per group, as in HDFS Federation |
| **Sharded metadata store** | Store inodes and block maps in a distributed transactional key-value store (Tectonic on ZippyDB [10], Colossus on Bigtable, HopsFS on NDB), or migrate subtrees between servers (CephFS) | Fully elastic | Cross-shard transactions for create and rename; months of work, mostly for mutable-namespace features an immutable read cache never uses |
| **No location table** | Compute each block's worker from a hash: `owner = rendezvous_hash(block_id, live_workers)`. The only shared state is a small, epoch-numbered membership list. | Lookups disappear from the read path. Stale block locations become impossible, and a membership change moves only $1/N$ of the blocks. | No placement flexibility: data can't be pinned to a chosen node, and rebalancing follows the hash. That suits shuffled training reads, and nothing else. |

For an immutable training cache, static federation plus a client-side metadata cache covers most clusters. Move to hash-based placement when stale block locations, rather than lookup load, become the main source of trouble.

## 2. Placement: a shuffled read is almost never local

**What happens.** The metadata service decides which worker stores each block, and therefore which worker serves each read.

**The limit.** Two effects limit bandwidth. First, if a whole file lands on the worker that filled it, every reader of a popular file shares one worker's NIC and disks. Second, under a **global shuffle**, any sample is read by a random one of the $N$ nodes, so a block is on the reading node with probability $1/N$: 1% on a 100-node cluster. Putting the cache on the GPU nodes doesn't, by itself, make reads local.

**What removes it:**

- **Stripe blocks, not files, across workers.** Hash each block to a worker, so reads spread evenly and aggregate bandwidth grows with the node count. With a global shuffle, an even spread matters more than locality.
- **Make locality part of the sampler.** In data-parallel training, which rank processes a sample doesn't matter, because gradients are averaged across ranks. A cache-aware sampler, in the spirit of CoorDL's partitioned caching [11], gives each rank, every epoch, a fresh random permutation of the samples cached *on its own node*. Each global batch is then a stratified sample over random hash partitions, statistically close to a uniform shuffle. Reads go from $1/N$ local to nearly 100% local, and a local read skips the network entirely. The costs: partitions of uneven size need balancing, and a failed node's samples must be remapped (rendezvous hashing limits the remap to $1/N$ of the data).
- **Place by topology at scale.** Put each dataset on a *cell* of nodes inside one rack or network block, sized by the read bandwidth it needs, so its traffic never crosses an oversubscribed spine. Prefer to schedule jobs onto the cell where their data is warm, with soft affinity and a bounded wait, never a hard constraint. Kueue's topology-aware scheduling and admission checks are natural hooks.

## 3. Transfer: stop-and-wait caps each stream

**What happens.** The client opens a block on a worker and pulls it over TCP in chunks of size $C$.

**The limit.** With one chunk outstanding at a time, one stream delivers

$$
BW_{\text{stream}} \approx \frac{C}{\mathrm{RTT} + C / B_{\text{flow}} + t_{\text{server}}},
$$

which is the 0.4–0.65 GB/s from the trace above. Two terms cap it. Small chunks make the round trip dominate, and AWS's per-flow cap $B_{\text{flow}}$ limits even a perfectly pipelined stream. Node throughput is then streams × per-stream rate, and the DataLoader supplies only a few streams.

**What removes it**, in order of cost:

| Fix | Effect on the formula |
|---|---|
| Larger chunks (1–4 MB) | Round trips shrink to a few percent of chunk time; one stream rises from ~0.5 GB/s to the per-flow cap |
| Several streams per read | Split a large read into concurrent, block-aligned sub-ranges, each on its own flow and often a different worker; node throughput multiplies by the split factor |
| ENA Express | Moves TCP onto AWS's SRD transport, raising $B_{\text{flow}}$ to 25 Gb/s (~3 GB/s) |
| Pipelining or server push | Keep $W$ chunks in flight per stream, or let the worker stream under credit-based flow control; one stream delivers $\min(B_{\text{flow}},\, W C / \mathrm{RTT})$ |
| RDMA over EFA | Removes the per-flow cap and nearly all CPU per byte, but shares NICs with the training job's collectives; worth it once TCP reaches its CPU-per-byte limit |

Rerun the trace with two of these fixes. Larger chunks bring each stream to the cap, ~1.25 GB/s inside a placement group. Splitting each read four ways turns 16 reads into 64 streams. That is up to 80 GB/s of demand, more than the 37.5 GB/s NIC, so the NIC becomes the limit, which is where it should be.

## 4. Connections: per-process pools hide dead workers

**What happens.** Clients keep pools of open TCP connections to workers, so a read skips the handshake.

**The limit.** Pooling saves less than it seems. A new connection inside a cluster costs one round trip plus socket setup, about 0.1–0.3 ms, a few percent of a multi-millisecond block read. What actually hurts is *scope* and *failure detection*. Pools are usually per process, so connections multiply by the number of DataLoader processes, and each process discovers a failed worker on its own. A pooled connection to a worker that died without closing its sockets looks healthy. The next read on it waits out the full timeout, often a minute, separately in every process. Under synchronous training, one such stall on one rank stalls the job.

**What removes it:**

- **One pool per node.** A node agent owns all connections, and DataLoader processes reach it over a Unix socket or shared memory. There are fewer connections, a failure seen once is known to every process, and no socket is ever inherited across `fork()`.
- **Size pools by bandwidth, not by requests.** Keep $K = \lceil \text{target bandwidth per worker} / B_{\text{flow}} \rceil$ connections per worker.
- **Detect failure in seconds.** Set TCP keepalive and `TCP_USER_TIMEOUT` in seconds, give each chunk a deadline of a few times its p99 instead of minutes, evict a worker's whole pool on its first hard failure, and subscribe to cluster membership so departed workers are dropped before anyone reads from them.

## 5. Copies: every pass over the bytes costs trainer CPU

**What happens.** The worker reads the block from NVMe and sends it. The client receives the bytes into a buffer and hands it to the DataLoader.

**The limit.** The cache shares the node with the trainer and the decoder, which want every core. Each pass over the bytes, and each oversized thread pool, takes CPU from them. Common waste: copying through user space on the worker, zero-filling a client buffer before overwriting it, copying each chunk again on the client, extra copies in Python, and runtimes that size thread pools from the host's cores instead of the container's limit.

**What removes it:**

- **Zero-copy on the worker:** `sendfile` from the page cache, large aligned NVMe reads at high queue depth (`io_uring`), and a volume striped across all drives.
- **Zero-copy on the client:** receive directly into the final buffer, expose it to NumPy or PyTorch through the buffer protocol, and release the GIL during I/O.
- **Coalesce ranges:** merge adjacent byte ranges, such as neighboring chunks inside a shard, into one longer read.
- **Pin and size threads:** size thread pools to the cgroup, and keep worker threads and memory on the NIC's NUMA node.

## 6. Misses: cold blocks hit S3 twice

**What happens.** On a miss, the data comes from S3 and is written into the cache.

**The limit.** If the client reads S3 inline while a worker separately fills the cache, every miss is read from S3 twice. Without coordination, many ranks missing the same cold block each go to S3 at once. And a cold cache at job start puts the whole first epoch back on the north-south path.

**What removes it:**

- **Worker read-through with single-flight.** The worker that owns the block fetches it from S3 once, holds concurrent requests for it until it arrives, streams it to all of them, and keeps it.
- **Pre-warm at job admission.** Bulk-load the dataset before the job starts instead of refilling it one miss at a time.
- **Prefetch from the known future.** The sampler is seeded, so the epoch's whole access order is computable. A prefetcher running minutes ahead of training turns misses into a buffering problem; NoPFS [12] builds its distributed caching policy on exactly this clairvoyance.
- **Evict for epochs, not recency.** When the dataset is larger than the cache and every epoch reshuffles, every sample's reuse distance is a full epoch. LRU then gets the same hit rate as pinning a fixed fraction of the dataset, while constantly churning NVMe writes and S3 refills [11]. Pin a stable subset, or evict the block needed furthest in the future; Belady's algorithm [13] is implementable here because the future is known.

## Which stage to check first

Each stage leaves a distinct signature. Check the symptom, then the metric that confirms it:

| Symptom | Stage | Confirm with | First fix |
|---|---|---|---|
| Node read throughput far below the NIC, with CPU and disks idle | Transfer | Streams in flight × per-stream rate | Larger chunks, then more streams per read |
| `open` latency spikes at job start or during fills | Metadata | Metadata RPC rate and queueing per training step | Larger files; a node-level metadata cache |
| A few workers' NICs saturated while others idle | Placement | Bytes served per worker | Stripe blocks across workers |
| Stalls that last exactly the client timeout, after a worker restart | Connections | Stall duration vs. configured timeout | Keepalive, per-chunk deadlines, pool eviction |
| DataLoader cores busy in `memcpy` or `memset` | Copies | CPU flame graph of a DataLoader process | Zero-copy hand-off |
| S3 GETs at about twice the miss rate, `503 SlowDown` at job start | Misses | S3 request rate vs. cache miss rate | Single-flight read-through; pre-warm |

# Putting It Together

Every idea in this post comes from one model. A data-loading pipeline is a chain of stages that share physical resources: NIC, NVMe, CPU cores, memory bandwidth, PCIe. Three rules govern it:

1. **The tightest resource sets the ceiling.** Throughput is $\min_r C_r / D_r$. Fixing anything else changes nothing, and a fix that spends a different resource can make training slower.
2. **Latency must be paid for with concurrency.** By Little's law, a stage with latency $W$ needs $\lambda W$ requests in flight to sustain rate $\lambda$. Buffers absorb jitter, never a sustained deficit.
3. **Synchronization turns the tail into the median.** With $N$ ranks, a step waits for the slowest one, so each rank must hold roughly its p99.999 for the cluster to hold its p99.

Apply those rules layer by layer, from the GPU outward, and each layer turns out to have a characteristic bottleneck and a characteristic fix:

| Layer | Typical bottleneck | What removes it |
|---|---|---|
| On-host DataLoader | Too few reads in flight; head-of-line blocking; CPU-bound decode | Concurrency inside each worker (`__getitems__` with threads), a prefetch budget sized for jitter, `in_order=False`, and enough cores for decode |
| Path to blob storage | First-byte latency, per-flow caps, oversubscribed north-south hops, a shared multi-tenant service, every epoch | Move the data inside the cluster: read blob storage once, then serve from NVMe one hop or zero hops from the GPU |
| Where the in-cluster tier lives | A second storage fleet that scales separately from the GPUs | A distributed cache on the GPU nodes' own NVMe, so capacity and bandwidth grow with the fleet |
| Cache read path | Metadata lookups per open, uneven placement, stop-and-wait transfers, per-process connections, copies, double-read misses | Larger files and cached metadata, striped and sampler-aware placement, larger chunks and more streams, node-level connection pools, zero-copy hand-off, single-flight fills and prefetch |

The order matters as much as the fixes. Measure the data-stall fraction on the slowest rank first. Then find the layer whose resource is saturated, and fix that layer before touching the next one.

## Open questions

A data-loading system has room for many deeper optimizations than one post can cover. This post gives a high-level map: the scope of the system design, the layers of the software stack, and the common optimization techniques at each layer. For curious readers, here are some open questions to explore further:

- **Should the cache hold decoded data?** When decode dominates CPU, caching preprocessed tensors trades CPU for NVMe and network bandwidth, 10–100× more bytes per sample. Where is the crossover for your sample sizes, and how would you rerun the [worked example](#worked-example-a-cache-that-makes-training-slower) to find it?
- **Should decode move to the GPU?** Hardware decoders (NVDEC, nvJPEG) free host cores, but take GPU time and memory from training. At what ratio of CPU cores to GPU FLOPs does that trade pay off?
- **Can storage traffic share the RDMA fabric with collectives?** RDMA removes per-flow caps and CPU cost, but storage bursts on the same NICs can stretch all-reduce time. How would you schedule or rate-limit reads so they never land on the step's critical path?
- **Does a cache-aware sampler change what the model learns?** Stratified sampling over hash partitions is statistically close to a uniform shuffle. What experiment would convince you it doesn't affect convergence for your model?
- **Does the design hold at 10,000+ GPUs?** A flat cache across every node meets oversubscribed spines and a larger blast radius. Is the answer cells per rack, a regional tier in front of blob storage, or something else?
- **How far does a known access order go?** The sampler already determines every read of the epoch. Could that schedule replace the metadata service, the eviction policy, and the prefetcher with one plan computed at job start?

# References

1. PyTorch. `torch/utils/data/dataloader.py`. <https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py>
2. J. D. C. Little. "A Proof for the Queuing Formula: $L = \lambda W$." *Operations Research*, 9(3):383–387, 1961.
3. J. Dean and L. A. Barroso. "The Tail at Scale." *Communications of the ACM*, 56(2):74–80, 2013.
4. Amazon Web Services. "Best practices design patterns: optimizing Amazon S3 performance." *Amazon S3 User Guide*. <https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html>
5. A. Audibert, Y. Chen, D. Graur, A. Klimovic, J. Šimša, and C. A. Thekkath. "tf.data service: A Case for Disaggregating ML Input Data Processing." In *Proceedings of the ACM Symposium on Cloud Computing (SoCC '23)*, 2023.
6. J. Zhao, Q. Lu, W. Jia, B. Wan, L. Zuo, J. Feng, J. Jiang, Y. Chen, S. Cao, J. He, K. Jiang, Y. Hu, S. Nong, Y. Peng, H. Lin, and C. Wu. "MegaScale-Data: Scaling Dataloader for Multisource Large Foundation Model Training." In *Proceedings of the European Conference on Computer Systems (EuroSys '26)*, 2026. <https://arxiv.org/abs/2504.09844>
7. Amazon Web Services. "What is Amazon FSx for Lustre?" *Amazon FSx for Lustre User Guide*. <https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html>
8. Curvine. <https://github.com/CurvineIO/curvine>
9. K. Shvachko, H. Kuang, S. Radia, and R. Chansler. "The Hadoop Distributed File System." In *IEEE 26th Symposium on Mass Storage Systems and Technologies (MSST)*, 2010.
10. S. Pan et al. "Facebook's Tectonic Filesystem: Efficiency from Exascale." In *19th USENIX Conference on File and Storage Technologies (FAST '21)*, 2021.
11. J. Mohan, A. Phanishayee, A. Raniwala, and V. Chidambaram. "Analyzing and Mitigating Data Stalls in DNN Training." *Proceedings of the VLDB Endowment*, 14(5):771–784, 2021.
12. N. Dryden, R. Böhringer, T. Ben-Nun, and T. Hoefler. "Clairvoyant Prefetching for Distributed Machine Learning I/O." In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC '21)*, 2021. <https://spcl.inf.ethz.ch/Publications/.pdf/dryden-nopfs.pdf>
13. L. A. Belady. "A Study of Replacement Algorithms for a Virtual-Storage Computer." *IBM Systems Journal*, 5(2):78–101, 1966.

<!-- TODO: the original notes listed "Dataloading pipeline performance modeling — https://arxiv.org/pdf/2609." with an incomplete arXiv ID. Add the full citation here once the ID is known. -->
