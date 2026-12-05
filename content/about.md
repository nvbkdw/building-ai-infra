---
title: "About"
hidemeta: true
---

I'm an AI infrastructure engineer and tech lead with 10+ years of industry experience. I build the systems that train and serve models — large-scale distributed systems, end-to-end MLOps platforms, and high-performance GPU training and inference.

I've worked at both ends of the scale. At **AWS**, I built Amazon Transcribe, a real-time speech recognition cloud service, from scratch; at **Uber**, I built the core control plane for Michelangelo, its company-wide ML platform; and At Noetik, I built distributed training and batch inference infrastructure for multimodal research using PyTorch, Ray, and Kubernetes. My work focuses on keeping GPUs fed, improving training throughput, and making experiments easier for researchers to run.

## Current Role

**Tech Lead, AI Infrastructure** at Noetik — a biotech AI research startup.

* **Built the ML platform from zero.** Designed and built the company's central ML platform — the foundation for both its AI research and applied AI work.
* **Raised GPU utilization 4-10×** by leading the optimization effort across the training and inference stack.

Across the stack:

* **Platform** — a unified MLOps platform covering data processing, training, evaluation, serving, observability, and developer tooling.
* **Data loading** — a distributed cache that speeds up data pipelines for multimodal model training.
* **Distributed training** — a training framework on PyTorch FSDP2 with FP8 training and context parallelism.
* **Inference serving** — a large-scale inference service running on a heterogeneous GPU fleet across multiple clouds.
* **Inference engine** — SGLang tuned with dynamic batching, a KV cache store, and quantization.
* **Kernels** — custom CuTe DSL and CUTLASS kernels that accelerate both training and inference.
* **Agentic tooling** — agent workflows that automate optimization of the ML infrastructure stack.

## Previous Experience

At **AWS**, I led the development of Amazon Transcribe — a real-time speech recognition service — from scratch, building multi-tenant cloud services, real-time bidirectional streaming (HTTP/2, gRPC), and full MLOps training and evaluation pipelines. I led a team to develop applications for specialized domains including medical and call center analytics.

At **Uber** (Michelangelo team), I engineered a Kubernetes-based control plane for the internal ML platform, designed workflow systems to streamline model lifecycles (training, evaluation, monitoring), and built orchestration frameworks to improve reliability of training pipelines on Spark and Ray.

## Background

I started my career in CPU physical design at **Broadcom**, working on ARM v16 cores — timing closure, place & route, and CAD tooling. This hardware-level understanding of compute architecture informs my systems work today.

I hold a Master's in Electrical & Computer Engineering from the University of Florida and a Bachelor's in Micro-electronics from UESTC.

[📄 My Resume (PDF)](/cv.pdf)


