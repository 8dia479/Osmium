#!/usr/bin/env python3
"""Estimate dense-training time from an explicitly measured sustained FLOP/s value."""
import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--params", type=float, required=True)
    p.add_argument("--tokens", type=float, required=True)
    p.add_argument("--sustained-tflops", type=float, required=True,
                   help="measured sustained throughput on the target training workload, not peak spec")
    p.add_argument("--flops-per-param-token", type=float, default=6.0)
    a = p.parse_args()
    if min(a.params, a.tokens, a.sustained_tflops, a.flops_per_param_token) <= 0:
        p.error("all numeric inputs must be positive")
    total_flops = a.params * a.tokens * a.flops_per_param_token
    sustained = a.sustained_tflops * 1e12
    sec = total_flops / sustained
    print("Dense training time estimate (derived from supplied sustained benchmark; not a training run)")
    print(f"parameters={a.params:.8g}")
    print(f"tokens={a.tokens:.8g}")
    print(f"flops_per_parameter_token={a.flops_per_param_token:.6g}")
    print(f"assumed_sustained_tflops={a.sustained_tflops:.6g}")
    print(f"estimated_compute_flops={total_flops:.8g}")
    print(f"idealized_compute_hours={sec/3600:.6g}")
    print("Excludes optimizer, data movement, evaluation, checkpointing, communication, warmup and idle time; use a representative end-to-end benchmark for a credible estimate.")


if __name__ == "__main__":
    main()
