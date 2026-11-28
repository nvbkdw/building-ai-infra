# An analytical model for training data loading

*From blob storage to distributed GPU execution*

Research synthesis · 17 full-text papers · 31 October 2026

## Overview

### The model to use

Model the input pipeline as a resource-constrained dataflow graph with finite buffers. Use resource demand per useful training example to predict the throughput ceiling, then use a schedule model to predict exposed stalls and distributed step time. A single sum of stage latencies cannot describe a pipelined loader; a minimum of independently measured stage rates misses contention between stages.

| **Layer**               | **What it answers**                                                  | **Main output**                                        |
|-------------------------|----------------------------------------------------------------------|--------------------------------------------------------|
| Resource capacity       | Which shared resource prevents the pipeline from meeting GPU demand? | Samples or batches per second; bottleneck and headroom |
| Execution and buffering | How much latency is hidden by concurrent work and prefetching?       | Batch readiness, exposed GPU wait, live memory         |
| Distributed schedule    | Which rank or microbatch delays synchronization?                     | Step time, useful token throughput and tail risk       |

### What the research contributes

Plumber supplies the operational-analysis foundation; NoPFS and Lobster connect access order, storage tiers and worker allocation; Seneca makes cache representation explicit. DynaPipe, MegaScale-Data and DistTrain connect batch construction to GPU work and synchronization. SPDL and the remaining systems expose execution, memory, placement and data-layout choices. References \[1–17\] map each paper to the model and its limits.

### How to use this report

The model begins with [system boundaries and units](#system-boundaries-and-units) and continues through [LLM and multimodal workload costs](#llm-and-multimodal-workload-costs). The optimization catalogs cover [storage and caches](#optimization-catalog-for-storage-and-caches), [CPU and DataLoader](#optimization-catalog-for-cpu-and-dataloader), and [transfers and training](#optimization-catalog-for-transfers-and-training). Then follow [measurement and validation](#measurements-calibration-and-validation), a [worked example](#worked-example-with-a-bottleneck-shift), and [configuration selection](#selecting-a-configuration-with-the-model). The [paper reviews](#paper-review-for-analytical-foundations) include links to the research and implementation references.

This is a proposed synthesis, not a model validated on your cluster. Numerical examples are hypothetical. Hardware capacities, cache behavior, operator costs and latency distributions must be measured for the actual training workload. Reported speedups from different papers are not multiplied or treated as portable constants.

## System boundaries and units

**Symbols**

| **Symbol** | **Meaning** | **Units** |
|---|---|---|
| $X$ | Useful training examples delivered per second at one node | examples/s |
| $B$ | Distinct examples consumed by the node in one microstep | examples |
| $k$ | Sample class: source/modality × size bucket | index |
| $p_k$ | Fraction of delivered examples in class $k$ | — |

For a fixed workload and batching policy, let $X$ be useful training examples delivered per second at one training node. $B$ is the total number of distinct examples consumed by that node in one microstep. Every resource capacity and demand below must use that same scope. A cluster-wide storage service gets a cluster-wide constraint; each node, NUMA domain, NIC and GPU also keeps its own constraint.

The pipeline has five stages. Each arrow is a transfer that consumes some resource; dashed arrows are cache fills and buffer releases, which are work even though they deliver nothing downstream.

```mermaid
flowchart TD
  subgraph ST["1 · Blob storage"]
    BLOB[("Object store<br/>range requests · retries<br/>n_req, a_k")]
  end
  subgraph CA["2 · Cache tiers"]
    RAM[("RAM / page cache<br/>hit h1")]
    NVME[("Local NVMe<br/>hit h2 after RAM miss")]
  end
  subgraph PP["3 · Preprocessing · DataLoader workers (W slots)"]
    DEC["decompress · decode · tokenize<br/>augment · collate"]
  end
  subgraph RT["4 · DataLoader runtime · main process"]
    DISP["sampler · index dispatch"]
    PIN[("reorder · pin memory<br/>ready queue Q")]
  end
  subgraph GPU["5 · GPU device + training main worker"]
    H2D["H2D copy H_k<br/>K device buffers"]
    EXE["forward · backward G_k"]
    SYNC["collectives · step end S_k"]
  end
  DISP -- "indices" --> DEC
  RAM -- "q_RAM" --> DEC
  NVME -- "q_NVMe" --> DEC
  BLOB -- "q_blob" --> DEC
  BLOB -. "fill" .-> NVME
  NVME -. "fill" .-> RAM
  DEC -- "IPC · shared memory" --> PIN
  PIN -- "batch ready A_k" --> H2D
  H2D -- "C_k" --> EXE
  EXE --> SYNC
  EXE -. "release buffer k−K" .-> H2D
```

Stages 3 and 4 are drawn separately because they consume different resources, but in PyTorch they are nested: preprocessing runs inside the DataLoader's worker processes (see below).

| **Component**       | **Work included**                                                                 | **Primary resources**                                          |
|---------------------|-----------------------------------------------------------------------------------|----------------------------------------------------------------|
| Blob and layout     | Manifest lookup, range requests, retries, compressed bytes and read amplification | Request slots, service request rate, storage bandwidth, NIC    |
| Cache               | RAM, page cache, NVMe or remote cache; reads, fills, eviction and lookup          | Capacity, DRAM, storage read/write bandwidth, NIC, CPU         |
| Preprocessing       | Decompression, decode, tokenization, sampling, augmentation, collation            | CPU core-seconds, DRAM traffic, scratch memory; optionally GPU |
| DataLoader runtime  | Sampling, dispatch, process or thread scheduling, IPC, ordering and pinning       | Serial CPU work, worker slots, shared memory, pinned memory    |
| Device and training | H2D copies, GPU augmentation, model execution and collectives                     | Copy engines, PCIe/NVLink, SMs, HBM, communication network     |

### The actual PyTorch boundary

With multiprocessing, Dataset I/O, transforms and collation normally execute inside DataLoader workers. The main process dispatches indices; workers return results; an optional pinning thread prepares host tensors. The training application schedules H2D and GPU work. These are nested execution responsibilities, so preprocessing must not be charged a second time as an independent DataLoader stage. \[18, 21\]

### Normalize the workload before comparing rates

Class $k$ identifies a source/modality and a size bucket: for example short text, long text, low-resolution image or long video. Record its sample fraction $p_k$, compressed bytes, decoded bytes, final tensor bytes, valid tokens, image patches and selected frames. Keep sample-size and cache-hit correlations by profiling classes jointly.

Count accepted examples and useful, unpadded tokens. Rejected samples, repeated views, resampling and unused shard bytes still consume resources. Charge that work through visit ratios. For changing packing or mixtures, recompute demands per delivered batch or optimizer step and report total useful tokens divided by elapsed time.

Data-parallel consumers usually need different samples. TP, CP and PP ranks may share, partition or selectively consume a batch. Count actual external reads and broadcasts; total GPU count is not automatically the number of independent blob readers. Gradient accumulation changes examples per optimizer step and must be accounted for explicitly. \[6, 8, 10\]

## Cache paths and resource demand

**Symbols**

| **Symbol** | **Meaning** | **Units** |
|---|---|---|
| $j$ | Mutually exclusive serving route (cache location + representation) | index |
| $r$ | Resource: CPU, DRAM, storage, NIC, serial runtime, device transfer | index |
| $h_1$ | RAM hit probability | — |
| $h_2$ | NVMe hit probability, conditional on a RAM miss | — |
| $q_j$, $q_{j\mid k}$ | Probability an example is served by route $j$ (for class $k$) | — |
| $D_r$ | Demand on resource $r$ per delivered example | units of $r$/example |
| $d_{rjk}$ | Demand on $r$ for one class-$k$ example served by route $j$ | units of $r$ |
| $d_{r,\mathrm{batch}}$ | Batch-level demand on $r$ (collation, dispatch) | units of $r$/batch |
| $D_{\mathrm{blob}}$ | Blob bytes fetched per delivered example | bytes/example |
| $s_{\mathrm{raw},k}$ | Useful compressed payload for one class-$k$ example | bytes |
| $a_k$ | Read amplification on a miss: bytes fetched ÷ useful payload | — |

Represent each mutually exclusive serving route $j$ as a cache location plus a representation: raw encoded bytes, decoded data, or a deterministic processed result. A route specifies which upstream work is skipped and which transfers remain. A remote decoded hit may save CPU while increasing network demand.

$$
\begin{aligned}
q_{\mathrm{RAM}} &= h_1, \\
q_{\mathrm{NVMe}} &= (1-h_1)h_2, \\
q_{\mathrm{blob}} &= (1-h_1)(1-h_2).
\end{aligned}
$$

Here $h_1$ is the RAM hit probability and $h_2$ is the NVMe hit probability conditional on a RAM miss. The three routes sum to one. Extend this tree for remote caches and processed representations; do not add overlapping hit rates. Estimate hit probabilities by sample class and access trace, not only cache size divided by dataset size.

$$
D_r = \sum_k p_k \sum_j q_{j\mid k}\,d_{rjk} + \frac{d_{r,\mathrm{batch}}}{B}
$$

$D_r$ is resource $r$ consumed per delivered example. $d_{rjk}$ is the conditional demand for class $k$ on route $j$, including all reads, decoding, amplification, cache fills and copies caused by that route. The last term amortizes batch-level work such as collation or dispatch. Avoid adding that term if it is already included in the conditional measurements.

| **Resource demand** | **Units per useful example** | **Include**                                                                    |
|---------------------|------------------------------|--------------------------------------------------------------------------------|
| CPU                 | Core-seconds                 | Decode, augmentation, metadata, serialization, network handling and pinning    |
| DRAM                | Bytes transferred            | Reads and writes from intermediate tensors, copies, cache accesses and staging |
| Storage and network | Bytes; operations            | Cache read plus fill traffic, remote requests, retries and redundant fetches   |
| Serial runtime      | Seconds                      | A single dispatcher, GIL-held section, pinning path or planner bottleneck      |
| Device transfer     | Bytes; copy calls            | H2D payload and per-copy overhead, including auxiliary masks and labels        |

### Derive traffic from useful work

$$
D_{\mathrm{blob}} = \sum_k p_k\,q_{\mathrm{blob}\mid k}\,a_k\,s_{\mathrm{raw},k}
$$

$s_{\mathrm{raw},k}$ is the compressed payload needed for one example; $a_k$ is actual blob bytes fetched divided by that useful payload on a miss. It captures full-shard downloads, coarse row groups, codec dependencies and retries. Request count must be measured separately: coalescing can reduce requests while increasing bytes.

Cache fills are writes even when the fetched data flows directly into preprocessing. If a miss is written to NVMe and then reread, count both. For host copies, count read and write traffic; tensor size alone is not DRAM demand. Cached decoded data can bypass decode, but stochastic augmentation ordinarily remains downstream. \[2, 9, 11, 14, 17\]

## Throughput capacity and concurrency

**Symbols**

| **Symbol** | **Meaning** | **Units** |
|---|---|---|
| $C_r$ | Sustainable capacity of resource $r$ | units of $r$/s |
| $X_{\mathrm{cap}}$ | Optimistic steady-state throughput ceiling | examples/s |
| $\rho_r(X)$ | Utilization of resource $r$ at throughput $X$ | — |
| $i$ | Operator (CPU-side processing step) | index |
| $v_i$ | Invocations of operator $i$ per delivered example (visit ratio) | — |
| $c_i$ | CPU cores assigned to operator $i$ | cores |
| $\mu_i(c_i)$ | Measured throughput of operator $i$ with $c_i$ cores | invocations/s |
| $C_{\mathrm{CPU}}$ | Per-node CPU core budget | cores |
| $n_{\mathrm{req}}$ | Storage requests per delivered example | requests/example |
| $R_{\mathrm{svc}}$ | Sustainable storage service request rate | requests/s |
| $K_{\mathrm{req}}$ | Concurrent in-flight request limit | requests |
| $L_{\mathrm{req}}$ | Request residence time at the operating load | s |
| $B_{\mathrm{blob}}$, $B_{\mathrm{NIC}}$ | Storage and NIC bandwidth | bytes/s |

$$
\begin{aligned}
X_{\mathrm{cap}} &= \min_{r:D_r>0}\frac{C_r}{D_r}, \\
\rho_r(X) &= \frac{XD_r}{C_r}.
\end{aligned}
$$

$C_r$ is sustainable capacity in resource units per second. The minimum gives an optimistic steady-state ceiling, not a guarantee. At target throughput $X$, utilization $\rho_r$ close to one identifies an active constraint. Measure effective capacities under realistic concurrency and competing training traffic rather than substituting advertised peak bandwidth.

Use separate constraints for per-node CPU, each storage device, shared storage service, NIC directions, memory channels, copy engines and serial software stages. Combine demands only when they use the same physical resource. Training communication on a separate fabric gets its own constraint; communication sharing a NIC or PCIe root complex competes with input traffic.

$$
\begin{aligned}
Xv_i &\leq \mu_i(c_i), \\
\sum_{i\in\mathrm{CPU}} c_i &\leq C_{\mathrm{CPU}}, \\
c_i &\leq 1 \qquad \text{if the operator is serial}.
\end{aligned}
$$

Operator $i$ requires $v_i$ invocations per delivered example and receives $c_i$ CPU cores. Its throughput $\mu_i(c_i)$ is a measured capacity curve. With ideal scaling it is $c_i$ divided by core-seconds per invocation; in practice fit a piecewise curve and include saturation. A serial operator cannot use arbitrary cores. Worker processes and their nested native thread pools share the same core budget. \[1, 3, 4\]

### Blob storage has both byte and request limits

$$
\begin{aligned}
Xn_{\mathrm{req}} &\leq R_{\mathrm{svc}}, \\
Xn_{\mathrm{req}}\,\mathbb{E}[L_{\mathrm{req}}] &\leq K_{\mathrm{req}}.
\end{aligned}
$$

$n_{\mathrm{req}}$ is requests per delivered example, $R_{\mathrm{svc}}$ is sustainable service request rate, $K_{\mathrm{req}}$ is concurrent in-flight requests, and $L_{\mathrm{req}}$ is mean request residence time at that load. Also enforce $X D_{\mathrm{blob}}\leq B_{\mathrm{blob}}$ and $X D_{\mathrm{NIC}}\leq B_{\mathrm{NIC}}$. The latency includes queueing, connection setup when applicable, service time and retries. Because latency changes with concurrency, solve or measure the operating point rather than assuming it is constant.

Little’s law suggests concurrency near request rate × latency. Extra concurrency may cover variance until CPU, service throttling or bandwidth becomes limiting. Read amplification and object granularity determine whether to increase concurrency, coalesce reads or reduce bytes. \[20\]

### Do not average path throughputs

Seneca’s Equation 9 averages path-specific throughputs to guide its cache partitioner. That is not a general conservation model for a mixed workload. For example, a shared serial worker handling equal numbers of 2,000/s hits and 100/s misses has:

$$
X = \left(\frac{0.5}{2000}+\frac{0.5}{100}\right)^{-1} \approx 190.5\;\text{samples/s}
$$

Its rate is not 1,050/s. If paths execute concurrently on different resources, even this harmonic expression is insufficient: aggregate their demands against each shared capacity as above. This distinction is part of the proposed synthesis, not a claim that all paper-specific models are interchangeable.

## Workers buffers and memory pressure

**Symbols**

| **Symbol** | **Meaning** | **Units** |
|---|---|---|
| $M_{\mathrm{live}}$, $M_{\mathrm{budget}}$ | Live host memory and its allowed budget | bytes |
| $M_{\mathrm{cache}}$, $M_{\mathrm{meta}}$, $M_{\mathrm{workers}}$, $M_{\mathrm{scratch}}$ | Cache, metadata, worker-private and scratch memory | bytes |
| $Q_i$, $s_{i,\max}$ | Capacity of queue $i$ and its largest allowed item | items; bytes |
| $W$ | Worker slots in one pool | slots |
| $T_{\mathrm{task}}$ | Occupied service time per task, including blocking I/O | s |
| $v_{\mathrm{task}}$, $v_{\mathrm{serial}}$ | Visits to the worker pool / serial component per example | — |
| $t_{\mathrm{serial}}$ | Service time per visit to a serial component | s |
| $\lambda$ | Arrival rate into a queue | items/s |
| $Q$, $\mathbb{E}[W]$ | Items in a queueing system and mean residence time (Little's law; this $W$ is not worker slots) | items; s |
| $Q_{\mathrm{cover}}$, $L_{\mathrm{jitter}}$ | Buffer depth needed to cover a latency disturbance of length $L_{\mathrm{jitter}}$ | items; s |
| $\rho$, $W_q$, $S$ | Utilization, queueing delay and service time at a single station | —; s; s |
| $c_a^2$, $c_s^2$ | Squared coefficients of variation of interarrival and service times | — |

$$
\begin{aligned}
M_{\mathrm{live}}
&= M_{\mathrm{cache}}+M_{\mathrm{meta}}+M_{\mathrm{workers}}
   +\sum_i Q_i s_{i,\max}+M_{\mathrm{scratch}} \\
&\leq M_{\mathrm{budget}}.
\end{aligned}
$$

For a conservative memory budget, $Q_i$ is queue capacity and $s_{i,\max}$ is the largest allowed item. Include encoded, decoded, shared and pinned buffers plus worker-private state and scratch space. Do not count the same shared allocation once per process RSS. GPU buffers need a separate device-memory constraint. Reserve headroom for training, checkpointing and the operating system.

$$
\begin{aligned}
X &\leq \frac{W}{v_{\mathrm{task}}\,\mathbb{E}[T_{\mathrm{task}}]}, \\
X &\leq \frac{1}{v_{\mathrm{serial}}t_{\mathrm{serial}}}.
\end{aligned}
$$

$W$ is worker slots in one pool; $T_{\mathrm{task}}$ is occupied service time per task, including blocking I/O. $v_{\mathrm{task}}$ and $v_{\mathrm{serial}}$ count visits to that pool or serial component per node-level delivered example. Thus a worker’s batch size is not confused with the total node batch. I/O waits occupy slots without consuming cores. Model downstream backpressure separately and apply a separate visit ratio to each serial dispatcher or pinning path.

### A prefetch setting is not a readiness guarantee

For batched multiprocessing DataLoader, $W\times\texttt{prefetch\_factor}$ describes a prefetch task budget. Some tasks may still be fetching or decoding, and completed tasks may wait for an earlier task. Measure the ready queue, in-flight tasks and blocked producers separately. Increasing the budget can increase memory pressure without increasing ready data. \[18, 21\]

$$
\begin{aligned}
\mathbb{E}[Q] &= \lambda\,\mathbb{E}[W], \\
Q_{\mathrm{cover}} &\approx \lambda L_{\mathrm{jitter}}.
\end{aligned}
$$

For a stable queue, mean items in the system equal arrival rate $\lambda$ times mean residence time. \[23\] The second expression is only a sizing heuristic: buffer enough batches to cover a chosen latency disturbance. It cannot compensate indefinitely when average producer capacity is below consumer demand. A buffer depleted during a burst needs surplus production capacity to refill.

### Why mean rates do not predict tails

$$
\mathbb{E}[W_q] \approx \frac{\rho}{1-\rho}\,\frac{c_a^2+c_s^2}{2}\,\mathbb{E}[S]
$$

For a single effective FCFS station, the GI/$G$/1 approximation relates queueing delay to utilization and the squared coefficients of variation of interarrival and service times. \[24\] It explains why operation near saturation amplifies variability. A multiprocess loader with finite queues and synchronous consumers does not satisfy this model directly; use measured service-time traces and event replay for prediction.

Preserve FIFO eligibility when modeling an ordered loader. Removing order can reduce head-of-line blocking, but it also changes the training sequence and can bias early delivery toward cheaper samples. Memory pressure, allocator churn, page faults and oversubscribed decoder threads are additional feedback effects: they change service times, not merely queue lengths. \[7, 18\]

## Overlap and distributed step time

**Symbols**

| **Symbol** | **Meaning** | **Units** |
|---|---|---|
| $i$, $k$ | Pipeline stage and task/batch index (here $k$ is not a sample class) | index |
| $A_{i,k}$, $R_{i,k}$, $V_{i,k}$ | Data-ready, resource-free and buffer-slot-free times of task $k$ at stage $i$ | time |
| $S_{i,k}$, $F_{i,k}$ | Service time and finish time of task $k$ at stage $i$ | s; time |
| $A_k$ | Pinned host batch $k$ ready | time |
| $H_k$, $C_k$ | H2D copy duration and completion time of batch $k$ | s; time |
| $G_k$, $F_k$ | GPU execution time and completion time of batch $k$ | s; time |
| $K$ | Reusable device input buffers | buffers |
| $W_k^{\mathrm{input}}$ | Exposed GPU wait for input before batch $k$ | s |
| $X_{\mathrm{input}}$, $G$ | Steady-state input throughput and per-step GPU time | examples/s; s |
| $T_{\mathrm{step,ideal}}$, $X_{\mathrm{train,ideal}}$ | Fully overlapped step time and training throughput | s; examples/s |
| $S_k$ | End time of distributed step $k$ | time |
| $r$, $N$ | Rank index and number of synchronizing ranks (here $r$ is not a resource) | index; — |
| $C_{r,k}$, $G_{r,k}$ | Device-ready time and compute time of rank $r$ in step $k$ | time; s |
| $C_k^{\mathrm{exposed}}$ | Exposed (non-overlapped) communication time in step $k$ | s |
| $W_r$, $F_W$ | Input wait on rank $r$ and its CDF | s; — |
| $Q_p(\cdot)$ | $p$-quantile | s |

$$
F_{i,k}=\max\left(A_{i,k},R_{i,k},V_{i,k}\right)+S_{i,k}
$$

For task $k$ at stage $i$, $A$ is completion of its data dependencies, $R$ is availability of its assigned execution resource, $V$ is availability of the required buffer slot, and $S$ is measured service time. Use the actual scheduling discipline and blocking behavior. Shared bandwidth requires a rate-sharing model or service times calibrated at the same contention; this recurrence alone does not model bandwidth sharing.

### A minimal GPU consumption recurrence

$$
C_k=\max\left(A_k,C_{k-1},F_{k-K}\right)+H_k
$$

$$
\begin{aligned}
F_k &= \max(F_{k-1},C_k)+G_k, \\
W_k^{\mathrm{input}} &= [C_k-F_{k-1}]_+.
\end{aligned}
$$

$A_k$ is pinned host-batch readiness; $H_k$ is H2D duration; $C_k$ is H2D completion; $G_k$ is GPU execution time; $F_k$ is GPU completion. $K$ is the number of reusable device input buffers, so batch $k$ waits for buffer $k-K$ to be released. For initial buffers, take the release term as zero. This version assumes one effective copy engine and one compute stream.

H2D and computation can overlap only when dependencies, stream usage, hardware and source memory permit it. Use events to make compute wait for its own copy, and protect source and destination lifetimes. GPU augmentation on the compute stream belongs in $G_k$; otherwise add its own resource and dependencies. \[19\]

$$
\begin{aligned}
T_{\mathrm{step,ideal}} &= \max\left(\frac{B}{X_{\mathrm{input}}},G\right), \\
X_{\mathrm{train,ideal}} &= \frac{B}{T_{\mathrm{step,ideal}}}.
\end{aligned}
$$

The familiar max expression is a balanced, fully overlapped, steady-state approximation with constant batch work. It excludes startup, finite-buffer effects and unmodeled contention. The recurrence predicts exposed input wait instead of assuming all loading latency is paid or hidden.

### Synchronization changes the critical path

$$
S_k=\max_r\left\{\max(S_{k-1},C_{r,k})+G_{r,k}\right\}+C_k^{\mathrm{exposed}}
$$

$S_k$ is the end of distributed step $k$. For this coarse model, all ranks start from $S_{k-1}$; $C_{r,k}$ is each rank’s device-ready time; $G_{r,k}$ excludes the separate exposed communication term. It assumes an end-of-step synchronization. With FSDP, TP or PP, collectives occur inside execution: represent them as explicit schedule dependencies and do not add their time again if already included in $G$.

$$
\begin{aligned}
\Pr\left(\max_r W_r\leq t\right) &= F_W(t)^N, \\
Q_p\left(\max_r W_r\right) &= F_W^{-1}\left(p^{1/N}\right).
\end{aligned}
$$

The tail formula assumes $N$ independent, identically distributed waits. It shows how a tolerable per-rank tail becomes frequent at scale. Shared storage, network congestion and common retries create correlated waits; use joint rank traces when that assumption fails. Optimize the critical rank and critical microbatch, not just average loader throughput.

## LLM and multimodal workload costs

### A batch is a vector of work

For each batch retain compressed bytes, request count, decoding effort, valid text tokens, individual sequence lengths, image patch counts, selected video frames, tensor bytes and expected GPU memory. Source mixture and resolution policies change this vector. Equal sample counts or equal total token counts do not necessarily imply equal CPU or GPU work.

$$
G_{\mathrm{pred}}(b)=\alpha\sum_{s\in b}\ell_s+\beta\sum_{s\in b}\ell_s^2+\gamma V(b)+\delta
$$

This is a candidate regression for a fixed architecture and attention implementation, not a universal transformer law. The first term approximates token-linear work; the second approximates attention over separate variable-length sequences; $V(b)$ is a measured feature for the vision/audio encoder. Fit coefficients or use a profile lookup table, including backward and memory costs. \[5, 6, 8\]

The sum of squared lengths applies when the kernel actually avoids attention across packed sequence boundaries. A dense packed kernel can instead perform work proportional to the square of the packed length. Masks, padding, kernel choice, expert routing and parallelism alter cost. Validate the shape-to-cost mapping on the kernels used in training.

### Balance input and GPU costs together

Construct global batches and microbatches using both preprocessing cost and model cost. A long compressed video can be expensive to decode despite producing few sampled frames. Conversely, cached long text can load cheaply and compute slowly. Length bucketing and packing must preserve source-mixture targets, loss weighting, sample coverage and optimizer-step semantics.

Reordering within an existing global batch can improve balance without changing which examples contribute to that update, but exact replay also requires controlling augmentation RNG and acknowledging floating-point summation order. Pipeline-parallel microbatch ordering needs a schedule model because bubble placement depends on order. \[5, 6, 8\]

### Place transformations by total resource cost

Compare local CPU, remote CPU, storage-side compute and GPU implementations by recomputing the full demand vector. Remote preprocessing adds request, serialization and network costs; decoded payload expansion can erase the CPU benefit. Apply valid sampling, crop or size reduction before a costly transfer when semantics allow. Storage-side transformation in \[11\] uses programmable storage servers; a managed blob API alone does not supply that execution environment.

GPU decode or augmentation can reduce host work and sometimes H2D bytes, but it consumes decode engines, SM/HBM capacity, device memory and scheduling time. If training already saturates those resources, the input optimization can reduce total training throughput. Measure it concurrently with the model.

$$
T_{\mathrm{wall}}=T_{\mathrm{init}}+T_{\mathrm{fill}}+\sum_k T_{\mathrm{step},k}+T_{\mathrm{restart}}+T_{\mathrm{recovery}}+T_{\mathrm{drain}}
$$

Separate initialization and index construction, pipeline fill, steady training, epoch or worker restarts, fault recovery and drain. Cache warmup and metadata storms are not accurately represented by a single warm-state throughput number. Amortize offline conversion or tokenization over the runs that will reuse it.

## Optimization catalog for storage and caches

Evaluate each change against the resource model and the measured training critical path. These are optimization families, not settings that should all be enabled simultaneously.

| **Optimization family**            | **Model effect and when it helps**                                                                                                                   | **Tradeoff or required check**                                                                                                             |
|------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| Blob request concurrency           | Overlap request latency with bounded async reads, connection reuse and enough independent objects or ranges. Raises the request-slot ceiling. \[20\] | Stop when service, NIC or CPU saturates; measure retries and throttling at cluster scale.                                                  |
| Object and shard layout            | Use indexed shards, contiguous sample ranges, range coalescing and appropriate compression blocks. Reduces requests and metadata work.               | Larger reads can increase amplification. Huge shards reduce scheduling flexibility; tiny objects raise request overhead.                   |
| Column and page access             | Project needed columns; read indexed pages or relevant row groups rather than materializing whole datasets. \[9, 10\]                                | Fine-grained reads suit low-latency storage; on blob storage request cost may favor larger coalesced ranges.                               |
| Offline preparation                | Pretokenize or materialize a reusable deterministic prefix; precompute embeddings only for a fixed encoder and valid training policy.                | Amortize conversion and storage over reuse. Version the tokenizer, encoder weights and transforms; avoid freezing stochastic augmentation. |
| Placement and data routing         | Keep training near storage; route to a measured faster local or peer tier; avoid repeated fetches by TP/PP consumers. \[3, 6, 20\]                   | Account for peer egress, network contention and redistribution cost.                                                                       |
| Raw RAM or NVMe caching            | Remove repeated remote bytes; coordinate cache ownership and coalesce concurrent identical misses. \[3, 12\]                                         | Single-pass, no-reuse pretraining gains little from retention alone. A staging buffer can still hide latency.                              |
| Decoded or processed caching       | Skip expensive deterministic transforms when saved CPU work exceeds extra cache traffic and capacity. \[2, 14\]                                      | Include size expansion, fill cost, reads/writes, invalidation and changed hit rate. Preserve fresh augmentation.                           |
| Access-aware prefetch and eviction | Use sampler plans or seeds to fetch upcoming samples; prioritize nearest use and retain useful future data. \[3, 4\]                                 | Mixture changes and elastic resharding invalidate forecasts. Bound speculation and wasted downloads.                                       |
| Memory and multi-job sharing       | Share compact metadata and reusable deterministic intermediates; use short-lived shared batches where valid. \[6, 12, 13\]                           | Charge DRAM traffic and lifetime. Different jobs may require different random transforms or sample ordering.                               |

Cache identity should include dataset/object version, transformation graph, tokenizer and relevant parameters. Caching random outputs requires an explicit policy for the random realization and reuse; it is not a transparent performance-only change. Use checksums and immutable identifiers to prevent serving stale content.

## Optimization catalog for CPU and DataLoader

| **Optimization family**       | **Model effect and when it helps**                                                                                                                                | **Tradeoff or required check**                                                                                                   |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| Decode only useful data       | Select frames, regions and channels; avoid repeated decompression; reuse decoder setup when safe. \[7, 11\]                                                       | Codec dependencies may require extra frames or blocks. Measure actual decoded work, not selected frame count alone.              |
| Native and batched processing | Use vectorized tokenization and transforms, native decoders, batched fetch and fused collation; reduce Python objects and intermediate copies. \[7, 17\]          | Check exact output semantics and measure both core-seconds and DRAM bytes.                                                       |
| Transformation ordering       | Move valid filtering, cropping or downsampling ahead of expensive size-dependent operators; defer expansion. \[16, 17\]                                           | Order can change augmentation distributions. Preserve declared dependencies and validate model quality for semantic changes.     |
| Process or thread execution   | Use processes for Python-bound CPU work; native functions that release the GIL can use a staged thread pool. Tune I/O and decode concurrency independently. \[7\] | A thread substitution alone does not remove the GIL. Functions must also be thread-safe.                                         |
| CPU and NUMA placement        | Budget workers across all local ranks; bound decoder/OpenMP thread pools; place workers and buffers near the relevant device.                                     | Reserve CPU for training launches and networking. More workers can reduce throughput through contention.                         |
| DataLoader parallelism        | Sweep `num_workers` and `prefetch_factor` while recording ready batches, slot occupancy and exposed GPU wait. \[18\]                                              | Tune until the active constraint moves. There is no universal workers-per-GPU value.                                             |
| Metadata and IPC              | Keep dataset metadata compact; use tensor/shared-memory paths, coarse batches and batch-aware `__getitems__` when applicable. \[18, 21, 22\]                      | Tensor IPC can transfer shared-storage handles; it is not necessarily a full tensor pickle. Python metadata still adds overhead. |
| Worker lifetime and order     | Persistent workers avoid repeated startup. Correctly shard iterable input by worker and rank; maintain sampler state. \[18\]                                      | Reset epoch-dependent state and RNG deliberately. Out-of-order return changes delivery semantics and needs explicit validation.  |
| Runtime serial sections       | Profile sampler, dispatcher, collate, pinning and training-thread Python work; batch small operations and remove unnecessary serialization.                       | If one serial path is limiting, increasing worker count cannot fix it.                                                           |

The catalog treats preprocessing inside DataLoader workers as the same work, not two additive pipeline stages. CPU, worker-slot and serial-runtime constraints can all be active; distinguish them before changing a library or process model.

## Optimization catalog for transfers and training

| **Optimization family**         | **Model effect and when it helps**                                                                                                                      | **Tradeoff or required check**                                                                                        |
|---------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| Pinned staging                  | Prepare reusable pinned batches and avoid late synchronous pinning on the training thread. \[19\]                                                       | Pinned memory is a separate budget; excessive allocation can hurt the rest of the host.                               |
| Asynchronous H2D                | Use a copy stream, events and double or triple buffering so the next transfer overlaps current compute. \[19\]                                          | `non_blocking=True` alone does not establish overlap. Protect buffer lifetimes and respect copy-engine limits.        |
| Transfer granularity and format | Coalesce many small tensors; avoid redundant casts and copies; send a compact representation when downstream processing is worthwhile.                  | Include masks, offsets and labels. Compression or casts move work to CPU/GPU and may affect accuracy.                 |
| Direct storage paths            | Evaluate GPUDirect Storage on supported storage and GPU stacks to bypass host bounce buffers. \[25\]                                                    | This changes the route in the model. Verify actual direct-path use; CPU preprocessing can still require host data.    |
| GPU preprocessing               | Use supported GPU decode/augmentation and fuse compatible transforms; integrate with the actual compute schedule.                                       | Account for SM/HBM, decode engines, scratch memory and longer model service time under contention.                    |
| Packing and bucketing           | Reduce padding and balance measured text/vision work across ranks and microbatches. \[5, 6, 8\]                                                         | Keep valid-token loss normalization and global batch composition consistent. CPU planning must stay ahead.            |
| Hybrid parallel data sharing    | Read/preprocess once where ranks share data; broadcast or scatter only required tensors and metadata. \[6\]                                             | Broadcasts are real work. Respect CP partitions, PP stage requirements and rank-local augmentation semantics.         |
| Pipeline scheduling             | Order variable-cost microbatches and coordinate sends/receives to reduce exposed bubbles. \[5, 8\]                                                      | Requires memory and communication-aware scheduling; mean sample length alone is insufficient.                         |
| Shared infrastructure control   | Scale local/remote workers using ready-queue occupancy, step time and critical-rank stalls; provision for mixture changes. \[6, 14–17\]                 | Adding remote workers consumes more network and serialization. Use measured hysteresis to avoid oscillation.          |
| Startup and recovery            | Persist indices; stagger expensive initialization; checkpoint sampler, mixture, worker and RNG state; bound retries and speculative work. \[6, 10, 11\] | Check resumed sample coverage and duplicates. Extra standby workers consume resources even outside the critical path. |

Faster model kernels or additional GPUs raise input demand. Recalibrate the required input rate after such changes. GPU utilization is not a reliable stand-alone measure of useful progress: communication, preprocessing or wasted padded computation can keep a device busy.

## Measurements calibration and validation

### Collect costs and causality together

| **Measurement**                   | **Use in the model**                                                                                                  |
|-----------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| Per-sample and per-batch identity | Join source, shape, cache route, RNG identity and rank to all timing events.                                          |
| Storage requests and bytes        | Measure payload, amplification, request latency, retry counts, cache hits, fill writes and tier occupancy.            |
| Operator CPU time and wall time   | Separate core-seconds from worker occupancy; record native thread count and concurrency.                              |
| Runtime and host memory           | Trace dispatch, worker completion, IPC, pinning, queue depths, PSS/shared memory, page faults and pinned allocations. |
| Device timeline                   | Use CUDA events and a profiler to measure H2D, compute, GPU augmentation, collectives and exposed idle gaps.          |
| Every rank and shared service     | Collect joint tails, readiness skew, NIC/device utilization and checkpoint or multi-job interference.                 |

### Calibrate with controlled substitutions

1. Establish the training ceiling using already resident GPU inputs with the real shape, mask and modality distribution. Preserve forward/backward, optimizer and collective behavior. For graph capture or compiler-sensitive shapes, use the same execution mode as the real run.

2. Supply equivalent pinned host batches to measure transfer overhead and overlap. Then introduce decoded cached input, local encoded input and finally cold remote input. Keep examples and packing fixed so each comparison changes a known part of the pipeline.

3. Sweep concurrency and resource allocation only for candidate bottlenecks. Fit operator service-time distributions by class and sustainable storage/network curves by request size and concurrency. Measure warm and cold cache behavior separately, including startup and fill writes.

4. Run the complete pipeline while training. Update capacities or demands when the integrated run reveals interference. Record the residual between predicted and observed rates instead of hiding it inside an unexplained efficiency constant.

### Validate predictions on held-out conditions

Hold out combinations of worker count, cache size, node count, mixture and sequence/video lengths. Compare predicted versus observed useful throughput, step-time distribution, GPU input wait, memory peak and the identity of the bottleneck. Report relative errors and tail errors with repeated runs or confidence intervals.

A model should predict a bottleneck shift after an intervention, not just fit the original run. Use joint rank traces to validate stragglers. Time spent in `next(dataloader)` is host-side waiting; it can overlap previously launched GPU work and must not automatically be counted as GPU idle time.

No target-cluster measurements were supplied. This report validates the arithmetic of its illustrative cases, but does not claim empirical prediction accuracy. The papers’ own validation results apply to their measured systems and workloads.

## Worked example with a bottleneck shift

Hypothetical node: eight data-parallel GPUs consume 256 examples per microstep. Ready-input GPU execution takes 80 ms, so the training ceiling is 3,200 examples/s. Use decimal MB and GB. Assume balanced ranks, full overlap, no exposed communication and enough request concurrency; these assumptions deliberately isolate capacity effects.

Each example uses 0.5 MB encoded input, a 4 MB final tensor and 12 ms of CPU core time. The raw-cache hit rate is 60%; a blob miss fetches 1.6 times the useful encoded bytes. Misses stream directly into preprocessing while filling NVMe, without an immediate NVMe reread. Mixed read/write NVMe capacity is measured as 4 GB/s.

| **Resource**        | **Demand per example**     | **Capacity**         | **Example rate** |
|---------------------|----------------------------|----------------------|------------------|
| Blob/NIC path       | 0.4 × 1.6 × 0.5 = 0.32 MB  | 1.25 GB/s            | 3,906/s          |
| NVMe read plus fill | 0.6 × 0.5 + 0.32 = 0.62 MB | 4 GB/s               | 6,452/s          |
| CPU                 | 0.012 core-seconds         | 24 effective cores   | 2,000/s          |
| Host DRAM           | 12 MB total traffic        | 50 GB/s              | 4,167/s          |
| H2D                 | 4 MB                       | 40 GB/s              | 10,000/s         |
| GPU execution       | 256 examples / 80 ms       | Fixed model schedule | 3,200/s          |

The capacity model predicts 2,000 examples/s, limited by CPU. The ideal step interval is 256/2,000 = 128 ms. The 80 ms of GPU execution occupies 62.5% of that interval, with 48 ms exposed waiting. This active-time fraction is not model FLOP utilization.

### Two changes with different outcomes

Doubling effective CPU capacity to 48 cores raises the CPU limit to 4,000/s. The input ceiling becomes 3,906/s at the NIC, which exceeds GPU demand. Training reaches its ideal 3,200/s ceiling: a 1.6× gain under these assumptions. A perfect raw-cache hit rate alone leaves the original CPU ceiling unchanged at 2,000/s.

Now instead give 50% of examples a hit in a warm processed NVMe cache, whose 4 MB representation skips all modeled CPU work. Remaining examples retain the original conditional raw-cache behavior. Ignore new processed-cache fills, which would only add traffic:

$$
D_{\mathrm{NVMe,new}}=0.5(4)+0.5(0.62)=2.31\;\text{MB/sample}
$$

CPU demand falls to 0.006 core-seconds, allowing 4,000/s, but NVMe allows only 4,000/2.31 ≈ 1,732/s. The new ideal step interval is about 148 ms, slower than the original 128 ms. Other capacities are assumed unchanged and nonbinding. This is why cache representation must be chosen against all resources, not CPU savings alone.

## Selecting a configuration with the model

$$
\begin{aligned}
\max_{\theta,X}\quad &X \\
\text{subject to}\quad
& XD_r(\theta)\leq C_r(\theta), \\
& M(\theta)\leq M_{\max}, \\
& \theta\in\Theta_{\mathrm{valid}}.
\end{aligned}
$$

$\theta$ contains shard/range policy, cache placement and representation, worker allocation, thread/process engine, preprocessing placement, queue capacities and batch construction. $\Theta_{\mathrm{valid}}$ enforces sample coverage, mixture, RNG, loss weighting, memory and execution dependencies. Workload quality targets are constraints; an optimizer must not improve throughput by silently dropping expensive samples.

### A practical search procedure

1. Build the baseline demand matrix and compare required throughput against every resource and software constraint. Use predicted utilizations to shortlist interventions on active constraints. Include model execution and communication if they share resources with input processing.

2. For each candidate, recompute the entire demand vector, hit rates and live-memory footprint. A cache or remote placement changes several resources at once. Reprofile capacity curves when the execution engine, thread count or memory locality changes.

3. Solve a continuous allocation problem for a fixed topology, then test nearby integer worker counts. Enumerate a small set of discrete layouts, cache representations and offload boundaries. Cache hit functions and placement choices make the full problem nonlinear or mixed-integer; the simple capacity expression is not a universal closed-form optimizer.

4. Replay measured service times through the finite-buffer schedule. Compare throughput and high-percentile step time, not just mean stage rates. Reserve headroom according to observed variance and refill behavior rather than imposing an arbitrary universal percentage.

5. Benchmark the promising configurations end to end. Accept an optimization only when its predicted mechanism appears in the measurements. Stop increasing input resources once training ceases to be input-bound unless the objective also includes tail resilience or future workload growth.

$$
\text{Cost per useful token}=\frac{\text{Total provisioned cost per second}}{\text{Useful tokens per second}}
$$

For cost optimization, include GPU time, local and remote CPU, cache devices, requests, network transfer and standby capacity. Keep price inputs explicit and current; this report makes no price assumptions. Compare amortized offline preprocessing against online work over the actual expected reuse horizon.

### Assumptions that require particular care

The basic bound assumes stable workload fractions and sustainable measured capacities. It does not by itself predict transient cache warmup, scheduler interference, severe memory pressure, storage congestion or correlated failures. Fine-grained GPU overlap and collectives need schedule-level modeling. Changed source mixtures, kernels, topology or sample distributions require recalibration.

Prioritize by workload: pretokenized LLM runs often warrant layout, shuffle, metadata and batch-cost analysis; video-heavy multimodal runs warrant decode, payload expansion and tail analysis. These are starting hypotheses from the reviewed systems, not substitutes for measurement.

## Paper review for analytical foundations

**\[1\] Plumber: Diagnosing and Removing Performance Bottlenecks in Machine Learning Data Pipelines**

MLSys 2022 · §4.3–4.4 and evaluation [Full paper](https://proceedings.mlsys.org/paper_files/paper/2022/file/d0e90e9a9310570dfa643aa3b2da6e89-Paper.pdf)

Use: visit ratios, resource-accounted rates, CPU allocation and materialization constraints. Scope: tf.data pipelines with CPU/disk/memory modeling; network, device transfer and large-scale rank synchronization require extensions here.

**\[2\] Preparation Meets Opportunity: Enhancing Data Preprocessing for ML Training With Seneca**

FAST 2026 · §5.1 and model validation [Full paper](https://www.usenix.org/system/files/fast26-desai.pdf)

Use: encoded, decoded and augmented cache representations, with CPU, network, PCIe and GPU demand. Scope: primarily concurrent vision jobs. This report replaces its path-rate mixture approximation with shared-resource demand accounting and does not assume augmented reuse preserves every training policy.

**\[3\] Clairvoyant Prefetching for Distributed Machine Learning I/O**

NoPFS · SC 2021 · §4–5 [Full paper](https://spcl.inf.ethz.ch/Publications/.pdf/dryden-nopfs.pdf)

Use: seed-predicted access streams, tier-specific bandwidth curves, staging-buffer availability and cache placement. Scope: its model assumes no network congestion; modern shared fabrics require explicit contention and rank-level timing.

**\[4\] Lobster: Load Balance-Aware I/O for Distributed DNN Training**

ICPP 2022 · §4.1–4.4 [Full paper](https://pasalabs.org/papers/2022/Lobster_ICPP22.pdf)

Use: preprocessing thread-response curves, per-GPU fetch queues, load-aware allocation and reuse-distance eviction. Scope: its simplified training stage is constant; variable-length LLM and multimodal work require a batch-dependent GPU model.

**\[5\] DynaPipe: Optimizing Multi-task Training through Dynamic Pipelines**

EuroSys 2024 · cost models, §4–6 and §8.6 [Full paper](https://cdn.amazon.science/33/e5/023653cb46d9abb4baa576c571b3/dynapipe-optimizing-multi-task-training-through-dynamic-pipelines.pdf)

Use: profiled shape-to-time/memory costs, microbatch construction and communication-aware pipeline scheduling. Scope: it models training schedules, not blob ingestion. Reported iteration prediction errors were 4.28% for T5 and 11.23% for GPT; omitted data-parallel all-reduce contributed to GPT outliers.

The proposed model combines these ideas with additional resource-conservation constraints and PyTorch execution details. No reviewed paper independently validates the complete blob-to-GPU model presented here.

### Additional mathematical foundations

[\[23\] Little — A Proof for the Queuing Formula L = λW, Operations Research 1961](https://doi.org/10.1287/opre.9.3.383)

[\[24\] Kingman — The single server queue in heavy traffic, Cambridge Philosophical Society 1961](https://doi.org/10.1017/S0305004100036094)

## Paper review for modern training workloads

**\[6\] MegaScale-Data: Scaling Dataloader for Multisource Large Foundation Model Training**

EuroSys 2026 · arXiv v4 · §3–7 [Full paper](https://arxiv.org/abs/2504.09844v4)

Use: source loaders versus batch constructors, compact scheduling metadata, hybrid-parallel reuse, source partitioning and mixture-driven scaling. Scope: its gains combine memory efficiency and workload orchestration, not simply faster storage reads. Its evaluated redundancy and CPU-resource conditions must be checked locally.

**\[7\] Scalable and Performant Data Loading**

SPDL · 2025 preprint, revised March 2026 · §5 and evaluation [Full paper](https://arxiv.org/abs/2504.20067v2)

Use: asynchronous acquisition, native operations that release the GIL, separate stage concurrency, bounded queues and fewer copies. Scope: the paper’s main benchmarks are ImageNet/ViT; it provides an execution mechanism rather than a validated large-LLM cluster model.

**\[8\] DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models**

SIGCOMM 2025 · §4–7 [Full paper](https://arxiv.org/abs/2408.04275)

Use: separate preprocessing, model-module placement, within-batch rank balancing and pipeline microbatch ordering. Scope: end-to-end gains include model orchestration and communication, so they cannot be attributed entirely to the loader.

**\[9\] YOUMU: Efficient Columnar Data Pipeline for LLM Training**

MLSys 2025 · §5–7 [Full paper](https://proceedings.mlsys.org/paper_files/paper/2025/file/136b9a13861308c8948cd308ccd02658-Paper-Conference.pdf)

Use: global page indices, direct column/page access and bounded shuffle buffers to reduce amplification and memory. Scope: its large ingestion experiments use loader processes simulating consumption; fine-grained storage results are not automatically blob-store or full-cluster training results.

**\[10\] Mixtera: A Data Plane for Foundation Model Training**

SIGMOD 2026 · §4–6 [Full paper](https://arxiv.org/abs/2502.19790)

Use: central metadata queries and mixture-aware chunk pointers, with payload reads at clients; deterministic iterator state and deferred I/O. Scope: it prioritizes flexible mixtures without creating a bottleneck; that is different from proving universal throughput superiority.

**\[11\] Teaching The Old Dog New Tricks: Building Efficient Data Pipelines for Large-Scale LLM Pre-training**

OSDI 2026 · operational systems · input path in §5 [Full paper](https://www.usenix.org/system/files/osdi26-chen-luofan.pdf)

Use: deterministic indexed access, transformation-tail diagnosis and storage-side preprocessing with fallback. Scope: programmable HDFS storage and available storage-node CPU are deployment assumptions. This report uses its input-loading mechanisms; checkpoint and evaluation optimizations are outside the steady input path.

## Paper review for pipeline optimization

**\[12\] Analyzing and Mitigating Data Stalls in DNN Training**

CoorDL · PVLDB 2021 · §4–7 [Full paper](https://arxiv.org/abs/2007.06775)

Use: fetch-versus-preparation stalls, partitioned raw caches and transient sharing across concurrent jobs. Scope: multi-epoch and shared-job reuse underpin these benefits; they need not exist in single-pass foundation-model pretraining.

**\[13\] tf.data service: A Case for Disaggregating ML Input Data Processing**

SoCC 2023 · §3–4 [Full paper](https://arxiv.org/abs/2210.14826)

Use: independently scalable CPU workers, ephemeral sharing and coordinated variable-length reads. Scope: some operating modes relax visitation guarantees; adopting the architecture does not justify silently changing sample coverage.

**\[14\] Cachew: Machine Learning Input Data Processing as a Service**

USENIX ATC 2022 · §4.3–4.4 [Full paper](https://www.usenix.org/system/files/atc22-graur.pdf)

Use: throughput/queue-driven autoscaling and comparison of recomputation versus deterministic materialization. Scope: caching is valuable only when reuse and storage economics support it; the cache service itself must sustain the requested rate.

**\[15\] FastFlow: Accelerating Deep Learning Model Training with Smart Offloading of Input Data Pipeline**

PVLDB 2023 · §4–5 [Full paper](https://www.vldb.org/pvldb/vol16/p1086-um.pdf)

Use: measure GPU demand, local preparation and remote offload overhead before choosing the cut and fraction offloaded. Scope: the described implementation covers single-node multi-GPU training; cluster-wide contention needs additional modeling.

**\[16\] Pecan: Cost-Efficient ML Data Preprocessing with Automatic Transformation Ordering and Hybrid Placement**

USENIX ATC 2024 · §3–5 [Full paper](https://www.usenix.org/system/files/atc24-graur.pdf)

Use: combine local and remote CPU resources and move valid volume-reducing operations earlier. Scope: some reorderings intentionally relax equivalence and are empirically evaluated for accuracy; they are not universally semantics-preserving.

**\[17\] cedar: Optimized and Unified Machine Learning Input Data Pipelines**

PVLDB 18(2), 2024 · §4–6 [Full paper](https://arxiv.org/abs/2401.08895v4)

Use: query-optimizer-style search over reordering, caching, fusion, placement and prefetching, followed by runtime scaling. Scope: operator cost scaling uses profiled assumptions and heuristics; arbitrary UDFs and new hardware need recalibration.

### Implementation references

[\[18\] PyTorch DataLoader documentation](https://docs.pytorch.org/docs/stable/data.html)

[\[19\] PyTorch guide to non_blocking and pin_memory](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)

[\[20\] Amazon S3 performance guidelines](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-guidelines.html)

[\[21\] PyTorch DataLoader implementation](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py)

[\[22\] PyTorch multiprocessing best practices](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)

[\[25\] NVIDIA GPUDirect Storage overview](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)
