# PyTorch internals lab

Companion code for [PyTorch Internals: What Happens When You Run F.silu(g) * v](https://www.ryhuang.blog/blogs/pytorch-internals/).
Each task prints the evidence for one section of the post.

| File | Needs | Tasks |
|---|---|---|
| `lab.py` | Any CPU, PyTorch 2.15, NumPy, a C++ compiler for Inductor (`check --backend inductor`, `compile`) | `tensor`, `dispatch`, `graphs`, `trace`, `hooks`, `saved`, `compile`, `breaks`, `mistakes`, `check --backend {eager,aot_eager,inductor}` |
| `cpp_lab.py` | `lab.py`, a C++ compiler, `ninja` | `check`, `code` |
| `triton_lab.py` | `lab.py`, an NVIDIA GPU, the CUDA wheel of PyTorch (ships Triton) | `check`, `code`, `kernels` |

```bash
python -m pip install torch==2.15.0 numpy ninja
python lab.py hooks
python lab.py check --backend inductor
python cpp_lab.py check
python triton_lab.py kernels     # on a CUDA machine
```

## Tested on (December 3, 2026)

| Platform | Software | Result |
|---|---|---|
| macOS 26, Apple silicon | PyTorch 2.15.0, Python 3.13.7, NumPy 2.5.5, Apple clang | All `lab.py` and `cpp_lab.py` tasks pass |
| Linux arm64, Docker `python:3.13` | PyTorch 2.15.0+cpu, NumPy 2.5.5, g++ 14.2 | All `lab.py` and `cpp_lab.py` tasks pass |
| NVIDIA GB10 (DGX Spark), driver 580.126.09 | PyTorch 2.15.0+cu132, Triton 3.9.0, Python 3.12 | All `triton_lab.py` tasks pass |

Triton 3.9 prints a one-time warning about `TRITON_DEFAULT_FP_FUSION`. Set `TRITON_DEFAULT_FP_FUSION=1` to silence it.
Kernel names, generated node names and timings can change between PyTorch releases and GPUs.
