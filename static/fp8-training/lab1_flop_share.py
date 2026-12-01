# lab1_flop_share.py: where do the FLOPs go? Llama-3-8B-like config.
L, d, n_heads, n_kv, hd, ffn, vocab = 32, 4096, 32, 8, 128, 14336, 128256

def flops_per_token(seq):
    qkv = 2 * d * (n_heads + 2 * n_kv) * hd       # Q, K, V projections
    out = 2 * n_heads * hd * d                     # attention output projection
    mlp = 2 * 3 * d * ffn                          # gate, up, down (SwiGLU)
    attn = 2 * 2 * (seq / 2) * n_heads * hd        # QK^T and PV, causal: seq/2 keys on average
    head = 2 * d * vocab                           # LM head (once, not per layer)
    return {"block linears": L * (qkv + out + mlp), "attention core": L * attn,
            "LM head": head}

print(f"{'seq len':>8s} {'block linears':>14s} {'attention core':>15s} {'LM head':>8s}")
for seq in (2048, 8192, 32768, 131072):
    f = flops_per_token(seq)
    total = sum(f.values())
    print(f"{seq:8d} " + " ".join(f"{v / total:>{w}.0%}" for v, w in zip(f.values(), (14, 15, 8))))
