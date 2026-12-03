"""Predict decode and prefill ceilings before running a server.

Decode streams every weight once per step, so its ceiling is bandwidth / bytes.
Prefill reuses each weight across thousands of tokens, so its ceiling is
FLOP/s / (2 x parameters). This script measures both rates on the local GPU
and reads the byte count of each downloaded checkpoint from its safetensors
headers (no weights are loaded).

Usage:  python probe.py            # after fetch_models.py
"""
import json
import struct
from pathlib import Path

import torch

def checkpoint_bytes(model_dir):
    """Sum stored tensor bytes by role, reading only the safetensors headers."""
    roles = {"embedding": 0, "lm_head": 0, "decoder layers": 0}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with shard.open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            role = ("embedding" if "embed_tokens" in name
                    else "lm_head" if name.startswith("lm_head") else "decoder layers")
            roles[role] += size
    return roles

def timed(fn, iters):
    for _ in range(3):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1e3 / iters          # seconds per call

def read_bandwidth_gbs(gib=4):
    x = torch.empty(gib * 2**30 // 2, dtype=torch.bfloat16, device="cuda").uniform_()
    return x.numel() * 2 / timed(lambda: x.sum(), iters=20) / 1e9

def gemm_tflops(fp8, n=8192):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    if fp8:
        a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn).t()   # b column-major
        one = torch.ones((), device="cuda")
        fn = lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    else:
        fn = lambda: a @ b
    return 2 * n**3 / timed(fn, iters=20) / 1e12

def main():
    print(f"GPU: {torch.cuda.get_device_name()}  (sm_{''.join(map(str, torch.cuda.get_device_capability()))})")
    bw = read_bandwidth_gbs()
    bf16_tflops, fp8_tflops = gemm_tflops(fp8=False), gemm_tflops(fp8=True)
    print(f"Measured read bandwidth: {bw:6.0f} GB/s")
    print(f"Measured dense GEMM:     {bf16_tflops:6.1f} TFLOP/s BF16, {fp8_tflops:6.1f} TFLOP/s FP8\n")

    print(f"{'checkpoint':10s} {'stored GB':>9s} {'read/token GB':>13s} {'decode ceiling':>15s}")
    for model_dir in sorted(Path("models").iterdir()):
        roles = checkpoint_bytes(model_dir)
        stored = sum(roles.values()) / 1e9
        # A decode step gathers one embedding row but streams the rest of the weights.
        per_token = (roles["decoder layers"] + roles["lm_head"]) / 1e9
        print(f"{model_dir.name:10s} {stored:9.2f} {per_token:13.2f} "
              f"{bw / per_token:8.1f} tok/s  ({1e3 * per_token / bw:5.1f} ms/token)")

    params = checkpoint_bytes("models/bf16")["decoder layers"] / 2     # BF16: 2 bytes each
    print(f"\nPrefill ceiling (decoder GEMMs only, {params / 1e9:.2f}B params): "
          f"{bf16_tflops * 1e12 / (2 * params):,.0f} tok/s at BF16, "
          f"{fp8_tflops * 1e12 / (2 * params):,.0f} tok/s at FP8")

if __name__ == "__main__":
    main()
