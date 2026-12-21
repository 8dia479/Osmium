#!/usr/bin/env python3
"""Allocation-free TransformerLite parameter and memory lower-bound estimator."""
import argparse


def count_params(vocab: int, dim: int, hidden: int, layers: int, seq_len: int, heads: int) -> int:
    if min(vocab, dim, hidden, layers, seq_len, heads) <= 0:
        raise ValueError("all dimensions and counts must be positive")
    if dim % heads:
        raise ValueError("dim must be divisible by heads")
    # Untied token embedding and LM head, learned absolute positions, final RMSNorm;
    # each block: Q/K/V/O, SwiGLU up/gate/down, and two RMSNorm vectors.
    return (2 * vocab * dim + seq_len * dim + dim
            + layers * (4 * dim * dim + 3 * dim * hidden + 2 * dim))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--layers", type=int, default=13)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()
    if args.block_size <= 0:
        parser.error("--block-size must be positive")

    n = count_params(args.vocab, args.dim, args.hidden, args.layers, args.seq_len, args.heads)
    blocks = (n + args.block_size - 1) // args.block_size
    q8_state = 2 * n + 8 * blocks  # int8 m + uint8 v + two float32 scales per block
    attention_prob_per_layer = args.heads * args.seq_len * args.seq_len * 4
    attention_probs = args.layers * attention_prob_per_layer
    gib = 1024 ** 3
    print("TransformerLite parameter/memory sizing (formula only; no allocation or training)")
    print(f"architecture=vocab{args.vocab}_dim{args.dim}_hidden{args.hidden}_layers{args.layers}_seq{args.seq_len}_heads{args.heads}")
    print(f"parameters={n:,} ({n/1e9:.6f}B)")
    print(f"weights_fp32_GB={n*4/1e9:.3f}; weights_bf16_GB={n*2/1e9:.3f}")
    print(f"fp32_weights+grads+adam_moments_GB={n*16/1e9:.3f} (excludes activations/workspaces)")
    print(f"adamw8bit_moment_payload_GB={q8_state/1e9:.3f} (F32 master weights/gradients not included)")
    print(f"f32_weights+f32_grads+adamw8bit_state_GB={(8*n+q8_state)/1e9:.3f} (excludes activations/workspaces)")
    print(f"eager_saved_attention_probabilities_GiB={attention_probs/gib:.3f} (all layer/head probability arrays; excludes other activations)")
    print(f"block_recompute_probability_peak_GiB={attention_prob_per_layer/gib:.3f} (one layer's probability array; excludes block-boundary and other activations)")
    print("These lower bounds omit allocator overhead, temporary tensors, optimizer metadata and checkpoint buffers.")
    print("The CPU implementation is single-sequence reference code; these estimates are not VRAM measurements or a 1B training claim.")


if __name__ == "__main__":
    main()
