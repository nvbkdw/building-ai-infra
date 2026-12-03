"""Download the Qwen3-8B checkpoints used by the GPU lab, pinned to a revision.

Usage:  python fetch_models.py bf16 w4a16 w8a8 w4a4

The first run writes the current commit hash of each repo to revisions/<name>.txt.
Later runs (and other machines that copy revisions/) download exactly that commit.
"""
import sys
from pathlib import Path

from huggingface_hub import model_info, snapshot_download

REPOS = {
    "bf16": "Qwen/Qwen3-8B",                # 16-bit reference
    "w4a16": "Qwen/Qwen3-8B-AWQ",           # AWQ INT4 weights, group 128, zero point
    "w8a8": "Qwen/Qwen3-8B-FP8",            # FP8 E4M3 weights (128x128 blocks) + dynamic FP8 activations
    "w4a4": "RedHatAI/Qwen3-8B-NVFP4",      # NVFP4 weights and activations (Blackwell only)
}

def main(names):
    unknown = set(names) - REPOS.keys()
    if not names or unknown:
        sys.exit(f"usage: python fetch_models.py {' '.join(REPOS)}  (unknown: {sorted(unknown)})")
    locks = Path("revisions")
    locks.mkdir(exist_ok=True)
    for name in names:
        lock = locks / f"{name}.txt"
        if not lock.exists():
            lock.write_text(model_info(REPOS[name]).sha + "\n")
        revision = lock.read_text().strip()
        snapshot_download(REPOS[name], revision=revision, local_dir=f"models/{name}")
        print(f"{name:6s} {REPOS[name]:28s} {revision}")

if __name__ == "__main__":
    main(sys.argv[1:])
