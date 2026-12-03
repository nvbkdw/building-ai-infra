# GPU lab: serve Qwen3-8B at several precisions with vLLM

Companion code for [Quantization for LLM Serving: A Practical Guide and Research Survey](https://www.ryhuang.blog/blogs/llm-serving-quantization/), Section 5.

Requirements: Linux, one NVIDIA GPU with at least 24 GB of memory, a CUDA 13 driver, and
[uv](https://docs.astral.sh/uv/). The `w4a4` and `kv-nvfp4` configurations need a Blackwell GPU.
Tested on a DGX Spark (GB10, sm_121) with vLLM 0.34.0 and PyTorch 2.14.0+cu130.

| File | What it does |
|---|---|
| `fetch_models.py` | Downloads the BF16, AWQ, FP8, and NVFP4 checkpoints, pinned to a commit in `revisions/` |
| `probe.py` | Measures bandwidth and GEMM throughput, and predicts decode and prefill ceilings per checkpoint |
| `lab.py` | Runs each configuration (fresh `vllm serve`, four `vllm bench serve` load shapes, two quality tasks), reports each series against its baseline, and profiles decode kernels |
| `quality.py` | GSM8K and a synthetic 12K-token retrieval task, plus a paired bootstrap comparison |
| `calibrate.py` | Builds your own GPTQ W4A16 checkpoint with LLM Compressor (separate environment) |
| `results-gb10.md` | Complete `report` and `profile` output from the run on a DGX Spark |

```bash
uv venv --python 3.12 --seed .venv && source .venv/bin/activate
uv pip install "vllm==0.34.0" --torch-backend=auto
python fetch_models.py bf16 w4a16 w8a8 w4a4
python probe.py
python lab.py run all          # one server per configuration; results/<config>/
python lab.py report           # per series: speed table, quality table with paired deltas
python lab.py profile w8a8     # GPU kernels ranked by time per decode step
```

To add your own GPTQ checkpoint, run `calibrate.py` in its own environment (see its docstring),
then `python lab.py run w4a16-gptq`.

`lab.py` gives every server a fixed 3 GiB KV-cache budget (`--kv-cache-memory-bytes`), so KV
capacity depends only on the KV dtype. Change `KV_BUDGET_BYTES` and the workloads in `WORKLOADS`
to match your GPU and traffic. On GPUs without FP4 support, run the configurations except
`w4a4` and `kv-nvfp4`.
