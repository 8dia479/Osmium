#!/usr/bin/env python3
"""Transparent dense-training lower-bound estimator; does not benchmark hardware."""
import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--params", type=float, default=1e9, help="trainable parameter count")
    p.add_argument("--tokens", type=float, default=20e9, help="training token count")
    p.add_argument("--hours", type=float, default=6.0, help="target wall-clock hours")
    a = p.parse_args()
    if a.params <= 0 or a.tokens <= 0 or a.hours <= 0:
        p.error("params, tokens, and hours must be positive")

    seconds = a.hours * 3600
    # Common dense decoder training estimate: ~6 FLOPs/parameter/token for
    # forward+backward; excludes optimizer, attention overhead, communication,
    # input pipeline, checkpoint I/O, warmup, and inefficiency.
    flops = 6.0 * a.params * a.tokens
    print("Osmium dense-training feasibility lower-bound (not a device benchmark)")
    print(f"parameters={a.params:.6g}")
    print(f"tokens={a.tokens:.6g}")
    print(f"target_hours={a.hours:.6g}")
    print(f"required_tokens_per_second={a.tokens / seconds:.6f}")
    print(f"approx_training_flops_6NT={flops:.6g}")
    print(f"required_sustained_flops_per_second={flops / seconds:.6g}")
    print("optimizer_state_memory_examples (decimal GB, excludes activations/workspaces):")
    print(f"  fp32_weights+fp32_grads+fp32_Adam_moments={a.params * 16 / 1e9:.3f} GB")
    print(f"  bf16_weights+bf16_grads+fp32_Adam_moments={a.params * 12 / 1e9:.3f} GB")
    print("These are arithmetic lower bounds only; actual model/runtime/hardware performance must be measured.")


if __name__ == "__main__":
    main()
