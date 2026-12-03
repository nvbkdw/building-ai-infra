"""Serve Qwen3-8B at several precisions and measure speed, capacity, and quality.

Each configuration gets a fresh `vllm serve` process with the same tokenizer,
context limit, and KV-cache byte budget, so the only thing that changes is the
precision under test. Results land in results/<config>/.

Usage:
  python lab.py run bf16 w4a16       # selected configurations, in order
  python lab.py run all
  python lab.py report               # markdown tables from results/
  python lab.py profile w8a8         # GPU kernels ranked by time per decode step
"""
import argparse
import gzip
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import quality

KV_BUDGET_BYTES = 3 * 2**30      # identical KV-cache bytes for every configuration
BASE_URL = "http://127.0.0.1:8000"

@dataclass(frozen=True)
class Config:
    checkpoint: str               # directory under models/ (see fetch_models.py)
    kv: str = "auto"              # --kv-cache-dtype; "auto" = model dtype (BF16)
    backend: str | None = None    # --attention-backend; None = engine's choice

CONFIGS = {
    # Series 1 - weight precision. KV stays BF16; the engine picks every kernel.
    "bf16": Config("bf16"),
    "w4a16": Config("w4a16"),
    "w8a8": Config("w8a8"),
    "w4a4": Config("w4a4"),
    # Series 2 - KV precision. Weights stay BF16; one attention kernel for all three.
    "kv-bf16": Config("bf16", "bfloat16", "TRITON_ATTN"),
    "kv-fp8": Config("bf16", "fp8_per_token_head", "TRITON_ATTN"),
    "kv-int4": Config("bf16", "int4_per_token_head", "TRITON_ATTN"),
    # Series 3 - 4-bit KV presets that bring their own attention kernels.
    "kv-nvfp4": Config("bf16", "nvfp4", "FLASHINFER"),
    # TurboQuant keeps the first and last two layers' KV in BF16, and those layers need a
    # different backend, so let vLLM choose per layer (TURBOQUANT for the other 32).
    "kv-tq4": Config("bf16", "turboquant_4bit_nc"),
    # Series 4 - do weight and KV savings compose? Same attention kernel as Series 2.
    "w4a16+kv-bf16": Config("w4a16", "bfloat16", "TRITON_ATTN"),
    "w4a16+kv-fp8": Config("w4a16", "fp8_per_token_head", "TRITON_ATTN"),
    # Series 5 - your own checkpoint from calibrate.py (run that first).
    "w4a16-gptq": Config("w4a16-gptq"),
}

# The report compares every member of a series with that series' baseline, case by case.
SERIES = [  # (title, baseline, members, speed columns)
    ("Weight precision", "bf16", ("bf16", "w4a16", "w8a8", "w4a4", "w4a16-gptq"), "weights"),
    ("KV-cache precision", "kv-bf16", ("kv-bf16", "kv-fp8", "kv-int4", "kv-nvfp4", "kv-tq4"), "kv"),
    ("Weights and KV combined", "w4a16+kv-bf16", ("w4a16+kv-bf16", "w4a16+kv-fp8"), "kv"),
]
NOISE_FLOOR = ("kv-bf16", "bf16")   # same precision, different attention kernel

# Four load shapes: (input tokens, output tokens, concurrency, requests).
WORKLOADS = {
    "decode-c1": (256, 128, 1, 8),        # one user: weight-bandwidth bound
    "decode-c32": (256, 128, 32, 96),     # many short chats: weights shared by the batch
    "prefill-8k": (8192, 1, 1, 6),        # one long prompt: GEMM-compute bound
    "long-c16": (8192, 128, 16, 32),      # long prompts in parallel: KV-capacity bound
}

def serve_cmd(cfg):
    cmd = ["vllm", "serve", f"models/{cfg.checkpoint}", "--served-model-name", "study",
           "--tokenizer", "models/bf16", "--host", "127.0.0.1", "--port", "8000",
           "--dtype", "bfloat16", "--max-model-len", "16384", "--seed", "0",
           "--kv-cache-memory-bytes", str(KV_BUDGET_BYTES), "--kv-cache-dtype", cfg.kv,
           "--no-enable-prefix-caching", "--generation-config", "vllm"]
    return cmd + (["--attention-backend", cfg.backend] if cfg.backend else [])

class Server:
    """Start `vllm serve` in its own process group; stop the whole group on exit."""

    def __init__(self, cfg, log_path, extra_args=()):
        self.cmd, self.log_path = serve_cmd(cfg) + list(extra_args), log_path

    def __enter__(self):
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 1200
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited ({self.proc.returncode}); see {self.log_path}")
            try:
                urllib.request.urlopen(f"{BASE_URL}/health", timeout=5)
                return self
            except OSError:
                time.sleep(5)
        raise TimeoutError(f"server not healthy after 20 min; see {self.log_path}")

    def __exit__(self, *exc):
        os.killpg(self.proc.pid, signal.SIGINT)
        try:
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.log.close()

def bench(name, shape, out_dir):
    n_in, n_out, concurrency, prompts = shape
    subprocess.run(
        ["vllm", "bench", "serve", "--backend", "openai", "--base-url", BASE_URL,
         "--model", "models/bf16", "--served-model-name", "study",
         "--dataset-name", "random", "--random-input-len", str(n_in),
         "--random-output-len", str(n_out), "--random-range-ratio", "0", "--ignore-eos",
         "--max-concurrency", str(concurrency), "--num-prompts", str(prompts),
         "--num-warmups", "2", "--seed", "0", "--disable-tqdm",
         "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
         "--save-result", "--save-detailed", "--result-dir", str(out_dir),
         "--result-filename", f"{name}.json"],
        check=True, stdout=subprocess.DEVNULL)
    result = json.loads((out_dir / f"{name}.json").read_text())
    keys = ("completed", "failed", "duration", "output_throughput", "max_concurrent_requests",
            "median_ttft_ms", "p90_ttft_ms", "median_tpot_ms", "median_itl_ms", "p90_itl_ms")
    return {k: result.get(k) for k in keys}

def server_facts(log):
    def first(pattern):
        m = re.search(pattern, log)
        return m.group(1).replace(",", "") if m else None
    kernels = sorted({m.strip() for m in re.findall(r"(?:Using|Selected) ([^\n]*?(?:[Kk]ernel|Marlin|CUTLASS|Cutlass)[^\n]*)", log)})
    # "Using FLASH_ATTN attention backend ..." (engine's choice) or
    # "Using AttentionBackendEnum.TRITON_ATTN backend." (forced); some KV dtypes use two.
    backends = re.findall(r"Using (?:AttentionBackendEnum\.)?([A-Z_0-9]+) (?:attention )?backend", log)
    return {"weights_gib": first(r"Model loading took ([\d.]+) GiB"),
            "kv_tokens": first(r"GPU KV cache size: ([\d,]+) tokens"),
            "attention_backend": "+".join(dict.fromkeys(backends)) or None,
            "kernel_lines": [k[:200] for k in kernels]}

def run(name):
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    summary = {"config": name, **asdict(CONFIGS[name]), "kv_budget_bytes": KV_BUDGET_BYTES}
    try:
        with Server(CONFIGS[name], out / "server.log"):
            summary["bench"] = {w: bench(w, shape, out) for w, shape in WORKLOADS.items()}
            summary["quality"] = {
                "gsm8k": quality.run_task("gsm8k", quality.gsm8k_cases(500), out / "gsm8k.jsonl", 32),
                "retrieval": quality.run_task("retrieval", quality.retrieval_cases(60),
                                              out / "retrieval.jsonl", 4)}
    except Exception as err:                       # record the failure, keep the matrix going
        summary["error"] = f"{type(err).__name__}: {err}"
    summary["server"] = server_facts((out / "server.log").read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: {'FAILED - ' + summary['error'] if 'error' in summary else 'done'}", flush=True)

# ---------------------------------------------------------------- profile
def post(path, body=None):
    request = urllib.request.Request(f"{BASE_URL}{path}", data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()

def profile(name, tokens=64):
    """Trace one single-user request and rank the GPU kernels by time per generated token.

    The prompt is a few tokens long, so nearly every traced forward pass is a decode step.
    """
    out = (Path("results") / name / "profile").resolve()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json*"):
        old.unlink()
    tracer = ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(out)})]
    request = {"model": "study", "prompt": "Count from one to one hundred:", "max_tokens": tokens,
               "temperature": 0, "ignore_eos": True}
    with Server(CONFIGS[name], out / "server.log", tracer):
        post("/v1/completions", request)                       # warm-up, not traced
        post("/start_profile")
        start = time.perf_counter()
        post("/v1/completions", request)
        wall_ms = (time.perf_counter() - start) * 1e3 / tokens
        post("/stop_profile")
        deadline = time.time() + 600                           # the worker writes the trace
        while not list(out.glob("*.json*")) and time.time() < deadline:
            time.sleep(5)
        time.sleep(10)
    trace = max(out.glob("*.json*"), key=lambda p: p.stat().st_mtime)
    opener = gzip.open if trace.suffix == ".gz" else open
    with opener(trace, "rt") as f:
        events = json.load(f)["traceEvents"]
    per_kernel = {}
    for e in events:
        if e.get("cat") == "kernel":
            per_kernel[e["name"]] = per_kernel.get(e["name"], 0) + e["dur"] / 1e3 / tokens
    gpu_ms = sum(per_kernel.values())
    lines = [f"{name}: {wall_ms:.1f} ms per token end to end, "
             f"{gpu_ms:.1f} ms of GPU kernels ({gpu_ms / wall_ms:.0%})",
             "  ms/token  share  kernel"]
    for kernel, ms in sorted(per_kernel.items(), key=lambda kv: -kv[1])[:12]:
        lines.append(f"  {ms:8.2f}  {ms / gpu_ms:5.0%}  {kernel[:110]}")
    (out / "kernels.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

def record_environment():
    import torch, vllm
    revisions = {p.stem: p.read_text().strip() for p in Path("revisions").glob("*.txt")}
    env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "vllm": vllm.__version__, "revisions": revisions}
    Path("results").mkdir(exist_ok=True)
    Path("results/env.json").write_text(json.dumps(env, indent=2))

# ---------------------------------------------------------------- report
def load(name):
    path = Path("results") / name / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text())
    summary["server"] = server_facts((path.parent / "server.log").read_text())  # re-parse the log
    return summary

def accuracy(name, task):
    scores = quality.score_file(task, f"results/{name}/{task}.jsonl")
    return f"{100 * sum(scores.values()) / len(scores):.1f}"

def delta(name, base, task):
    if name == base:
        return "baseline"
    d = quality.paired_delta(task, f"results/{base}/{task}.jsonl", f"results/{name}/{task}.jsonl")
    return f"{d['delta_pp']:+.1f} [{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}] (+{d['gained']}/-{d['lost']})"

def weight_speed(s):
    b = s["bench"]
    ttft = b["prefill-8k"]["median_ttft_ms"]
    return [s["server"]["weights_gib"], f"{b['decode-c1']['median_tpot_ms']:.1f}",
            f"{b['decode-c32']['output_throughput']:.0f}", f"{ttft:,.0f}", f"{8192 / ttft * 1e3:,.0f}"]

def kv_speed(s):
    b, srv = s["bench"], s["server"]
    n_in, n_out = WORKLOADS["long-c16"][:2]
    return [s["kv"], srv["attention_backend"], f"{int(srv['kv_tokens']):,}",
            int(srv["kv_tokens"]) // (n_in + n_out), f"{b['long-c16']['output_throughput']:.1f}",
            f"{b['long-c16']['median_ttft_ms'] / 1e3:.1f}", f"{b['prefill-8k']['median_ttft_ms']:,.0f}",
            f"{b['decode-c1']['median_tpot_ms']:.1f}"]

SPEED_COLUMNS = {
    "weights": (["weights GiB", "c1 TPOT ms", "c32 out tok/s", "8K TTFT ms", "prefill tok/s"],
                weight_speed),
    "kv": (["KV dtype", "attention", "KV tokens", "8.3K requests that fit", "long-c16 out tok/s",
            "long-c16 median TTFT s", "8K TTFT ms", "c1 TPOT ms"], kv_speed),
}

def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

def report():
    print(json.dumps(json.loads(Path("results/env.json").read_text()), indent=2), "\n")
    results = {name: load(name) for name in CONFIGS}
    for name, s in results.items():
        if s and "error" in s:
            print(f"{name} FAILED: {s['error']}")
    ok = {name for name, s in results.items() if s and "error" not in s}
    for title, base, members, kind in SERIES:
        if base not in ok:
            continue
        headers, speed = SPEED_COLUMNS[kind]
        rows = [n for n in members if n in ok]
        print(f"\n## {title} (baseline: {base})\n")
        print(table(["config"] + headers, [[n] + speed(results[n]) for n in rows]), "\n")
        print(table(["config", "GSM8K %", "GSM8K Δ pp [95% CI] (+won/-lost)",
                     "retrieval %", "retrieval Δ pp [95% CI] (+won/-lost)"],
                    [[n, accuracy(n, "gsm8k"), delta(n, base, "gsm8k"),
                      accuracy(n, "retrieval"), delta(n, base, "retrieval")] for n in rows]))
    cand, base = NOISE_FLOOR
    if {cand, base} <= ok:
        print(f"\nNoise floor, {cand} vs {base} (same precision, different attention kernel): "
              f"GSM8K {delta(cand, base, 'gsm8k')}, retrieval {delta(cand, base, 'retrieval')}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report", "profile"])
    parser.add_argument("configs", nargs="*")
    args = parser.parse_args()
    if args.command == "report":
        return report()
    names = list(CONFIGS) if args.configs in ([], ["all"]) else args.configs
    unknown = set(names) - CONFIGS.keys()
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}; choose from {list(CONFIGS)}")
    missing = [n for n in names if not Path("models", CONFIGS[n].checkpoint).is_dir()]
    if missing:
        print(f"skipping {missing}: checkpoint not downloaded or calibrated yet")
        names = [n for n in names if n not in missing]
    if args.command == "profile":
        for name in names:
            profile(name)
        return
    record_environment()
    for name in names:
        run(name)

if __name__ == "__main__":
    main()
