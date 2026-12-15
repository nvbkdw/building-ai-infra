---
title: "x-trainer"
description: "A hackable, minimalist PyTorch training framework that implements Generalized Tensor Parallelism (GTP) and trains Qwen3 dense and MoE models on one 8×H100 node. About 2.4K lines of plain PyTorch with no Megatron, DeepSpeed, or FSDP dependency, reaching 57.5% MFU on Qwen3-8B in BF16."
summary: "Minimalist PyTorch training framework implementing Generalized Tensor Parallelism"
tags: ["pytorch", "distributed-training", "llm", "moe"]
externalUrl: "https://github.com/DumbAI/x-trainer"
weight: 8
hidemeta: true
---

A small, readable PyTorch training framework that implements **Generalized Tensor Parallelism (GTP)** from [*Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s*](https://arxiv.org/abs/2611.32057), and uses it to train Qwen3 dense and Qwen3-MoE models on FineWeb-Edu on a single 8×H100 node. The framework is about 2.4K lines of plain PyTorch (`torch.distributed`, `F.grouped_mm`, `torch.compile` for element-wise fusion, and three small Triton kernels), with no Megatron, DeepSpeed, or FSDP dependency.

```sh
torchrun --nproc-per-node 8 -m xtrainer.train configs/qwen3_0p6b_fineweb.toml \
    --parallel.dense_r=4 --train.micro_batch=8
```

## How GTP Works

Every large weight is row-sharded across a weight group of *r* GPUs and all-gathered right before the GEMM that consumes it. Its gradient is reduce-scattered back into the shard right after the weight-gradient GEMM. Activations are never sharded, so there is no tensor- or sequence-parallel activation communication and no layer-boundary bookkeeping.

## Key Features

- **The paper's techniques, each ablatable** — per-GEMM weight all-gather and gradient reduce-scatter, prefetch chains recorded once and replayed, consumers that wait only on their own all-gather, coalesced expert all-gathers, alignment padding, and selective replication of small weights, each behind a `parallel.*` switch, plus an FSDP-style block-granularity baseline to compare against
- **MoE with expert parallelism** — all-to-all token exchange with tokens deduplicated per destination GPU, sharded expert weights consumed by grouped GEMMs, and a gather-sum Triton combine kernel (no atomics, fp32 accumulation)
- **Independent parallel degrees** — the dense weight-group size, expert-parallel degree, and expert weight-group size are set separately, with replica groups on top
- **Copy-engine all-gather** — weights are gathered from symmetric memory over NVLink by the GPU copy engines, leaving the SMs free for compute
- **FP8 linears** — E4M3 weight shards formed once per step and all-gathered in FP8, Transformer Engine GEMMs, and activation quantization fused into the RMSNorm and SwiGLU kernels
- **Optimizers** — Muon with duplicated or layer-sharded Newton–Schulz, and fused or bf16-moment AdamW
- **Resharding checkpoints** — resume under any weight-group, expert-parallel, or expert weight-group layout; the global batch is identical for every layout
- **Parity tests** — Hugging Face parity tests and an 8-GPU suite that checks every layout and ablation

## Results

Measured on 8× H100 80GB at sequence length 4096. MFU counts model FLOPs (6 × active parameters plus causal attention, no recompute) against the 989 TFLOP/s BF16 dense peak, for every row including FP8.

| Model | Layout | Throughput | MFU | Memory |
|---|---|---|---|---|
| Qwen3-0.6B dense | GTP8 | 83K tok/s/GPU | 42% | 47 GB |
| Qwen3-8B dense, BF16 | GTP8, copy-engine all-gather | 11.6K tok/s/GPU | 57.5% | 76 GB |
| Qwen3-8B dense, FP8 linears | GTP8, copy-engine all-gather | 14.5K tok/s/GPU | 72.1% | 76 GB |
| Qwen3-30B-A3B MoE | GTP8 + EP8 | 8.56K tok/s/GPU | 20.0% | 67 GB |

**Tech stack**: Python, PyTorch, Triton, Transformer Engine

[Read the paper](https://arxiv.org/abs/2611.32057) · [Full results](https://github.com/DumbAI/x-trainer/blob/main/docs/RESULTS.md) · [View on GitHub](https://github.com/DumbAI/x-trainer)
