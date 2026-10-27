---
title: "GPU Architecture and Roofline Model"
date: 2026-08-26
tags: ["GPU Architecture", "NVIDIA GPU", "Roofline Model"]
author: "Ryan H."
description: "This blog post covers GPU Architecture and Roofline Model."
summary: "This blog post covers GPU Architecture and Roofline Model."
---

# GPU architecture

Comparison between GPU and CPU architecture

CPU: large silicon area to high latency on single thread, 
    * branch prediction
    * instruction level parallelism, out-of-order issues
    * SMT: simutanious multi-threading
    * cache coherence
    * with L1/L2/L3 caching to bring data closer


GPU: massive parallel thread, optimized for throughput, not latency

thread registers, low cost HW-level context swith, warp occupancy is key.
GPU use large parallelism to high mem latency, increase overall throughput.

Hardware characteristics
(from https://tridao.me/publications/flash2/flash2.pdf)

GPU performance characteristics. The GPU consists of compute elements (e.g., floating point arithmetic
units) and a memory hierarchy. Most modern GPUs contain specialized units to accelerate matrix multiply in
low-precision (e.g., Tensor Cores on Nvidia GPUs for FP16/BF16 matrix multiply). The memory hierarchy
comprise of high bandwidth memory (HBM), and on-chip SRAM (aka shared memory). As an example, the
A100 GPU has 40-80GB of high bandwidth memory (HBM) with bandwidth 1.5-2.0TB/s and 192KB of
on-chip SRAM per each of 108 streaming multiprocessors with bandwidth estimated around 19TB/s [6, 7].
As the L2 cache is not directly controllable by the programmer, we focus on the HBM and SRAM for the
purpose of this discussion.

Execution Model. GPUs have a massive number of threads to execute an operation (called a kernel).
Threads are organized into thread blocks, which are scheduled to run on streaming multiprocessors (SMs).
Within each thread blocks, threads are grouped into warps (a group of 32 threads). Threads within a warp
can communicate by fast shuffle instructions or cooperate to perform matrix multiply. Warps within a thread
block can communicate by reading from / writing to shared memory. Each kernel loads inputs from HBM to
registers and SRAM, computes, then writes outputs to HBM.



# Roofline Modeling
Why?
GPU relies on high warp occupancy, HW level context switching to high system latency, deliver on high throughput on overall system. the latency of memory access (throw mem hierarchy) is overshadowed by computation from massive parallel thread/warp. So GPU kernel usually operate at two mode: compute bound, or memory bounded. 


From a single thread, mem access and computation happens sequentially, and the throughput is bound by `mem access latency` + `computation latency`. 

```
a = memA[i] # mem load A
b = memB[i] # mem load B
c = a * b   # computation
memC[i] = c # mem store C
```

However, with massive parralel warps/threads, when one thread waiting on memory access, other thread can run computation. From a whole system perspective, memory access and computation overlapese.


# Reference
Yi Wang blog
zartbot: https://zartbot.github.io/blog/arch/jalapeno/index.html
