#!/usr/bin/env python3
"""Exact parameter/memory estimate for the currently implemented GLR model."""
import argparse


def count(vocab: int, dim: int, hidden: int, layers: int) -> int:
    if min(vocab, dim, hidden, layers) <= 0:
        raise ValueError("all dimensions and layer count must be positive")
    # Current Osmium GLR: embedding + lm head + final norm; each block has
    # 5 D-by-D projections, 3 D-by-H FFN matrices, decay D and 2 norm vectors.
    return 2 * vocab * dim + dim + layers * (5 * dim * dim + 3 * dim * hidden + 3 * dim)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--dim", type=int, default=1536)
    p.add_argument("--hidden", type=int, default=6144)
    p.add_argument("--layers", type=int, default=22)
    a = p.parse_args()
    n = count(a.vocab, a.dim, a.hidden, a.layers)
    print("Osmium GLR parameter sizing (formula; no tensors allocated or training performed)")
    print(f"architecture=GLR vocab={a.vocab} dim={a.dim} hidden={a.hidden} layers={a.layers}")
    print(f"parameters={n:,} ({n/1e9:.6f}B)")
    print(f"weights_fp32_GB={n*4/1e9:.3f}")
    print(f"weights_bf16_GB={n*2/1e9:.3f}")
    print(f"adam_fp32_weights_grad_moments_GB={n*16/1e9:.3f} (excludes activations/workspaces)")
    print("This is an exact count for current GLR parameter shapes only; no CUDA, training-speed, or quality claim.")


if __name__ == "__main__":
    main()
