# Osmium Architecture (Phase 1)

## 1. Goal

Design a model architecture suitable for Osmium's long-term targets:
- Low memory/bandwidth pressure
- Good parameter-efficiency
- Stable training on small hardware
- Long-context capability
- Fast inference (especially token generation)
- Mobile GPU/NPU-friendly deployment path

This is a research/design decision for Phase 1. No SOTA claim is made.

## 2. Constraints From Phase 0

- **Flip6 (Adreno 750 / 12 GB shared LPDDR5X / 76.8 GB/s)**: memory-bandwidth and thermals dominate. Quadratic attention and large activation footprints are expensive.
- **RTX 3060 (12 GB GDDR6 / 360 GB/s)**: much better for training, but still memory-limited.
- **Mobile runtime reality**: Vulkan/QNN/CPU fallback fragmentation; kernels must be simple and predictable.

Implication: prefer architectures with **O(T)** sequence scaling, simple kernels, and cache-friendly inference state.

## 3. Candidate Architectures (minimum 3)

### Candidate A — Transformer (decoder-only, baseline)

**Structure:** token embedding + RoPE + multi-head self-attention + SwiGLU MLP + residuals.

| Criterion | Assessment |
|---|---|
| Params vs compute | Good, but attention compute grows O(T^2 * D) |
| Memory usage | KV cache grows linearly with context; attention activations can be heavy during training |
| Training stability | Very well understood |
| Long context | Expensive (quadratic); needs FlashAttention/KV tricks |
| Inference speed | Prefill heavy; decode memory-bandwidth bound via KV cache |
| Mobile compatibility | Possible, but attention kernels/latency are harder on mobile GPUs |

**Verdict:** strong baseline, but not the best fit for Osmium's mobile/efficiency-first goal.

### Candidate B — Mamba/Selective SSM-style

**Structure:** selective state-space blocks with data-dependent parameters and scan-based recurrence.

| Criterion | Assessment |
|---|---|
| Params vs compute | Strong; linear-time sequence mixing |
| Memory usage | Small inference state (no KV cache) |
| Training stability | Good in published designs, but implementation details matter |
| Long context | Very good (linear scaling) |
| Inference speed | Fast constant-state decode |
| Mobile compatibility | Kernel complexity (selective scan) is non-trivial on Vulkan/mobile |

**Verdict:** promising, but scan kernel implementation is too risky/complex for Phase 1 CPU/Vulkan-first foundation.

### Candidate C — RWKV/RetNet-style Linear Recurrent (Gated Linear Recurrence)

**Structure:** linear attention/recurrence with gated decay, channel mixing (SwiGLU), no softmax attention.

| Criterion | Assessment |
|---|---|
| Params vs compute | Good; O(T * D^2) projections but O(T * D) recurrent state update |
| Memory usage | Constant inference state per layer (no KV cache) |
| Training stability | Generally stable for small models; needs decay/gate init care |
| Long context | Better than Transformer for memory (linear) |
| Inference speed | O(1) per token state update (good for mobile/edge) |
| Mobile compatibility | Simple ops (matmul/elementwise/sigmoid) map well to CPU/Vulkan |

**Verdict:** best balance of simplicity, mobile-friendliness, and long-context potential for Osmium Phase 1.

### Candidate D — Hybrid Local-Conv + Gated FFN (honorable mention)

Simple and mobile-friendly, but weaker long-range modeling without a recurrent/attention global path. Useful later as a component.

## 4. Selected Architecture: Osmium GLR (Gated Linear Recurrent)

Osmium Phase 1 selects a **simplified GLR block** (RWKV/RetNet-inspired linear recurrent family, not a Transformer clone).

### 4.1 Block structure

For input sequence `x_t ∈ R^D`:

1. **Pre-norm** (RMSNorm)
2. **Gated linear recurrence mixer**
   - `r_t = x_t W_r`
   - `k_t = x_t W_k`
   - `v_t = x_t W_v`
   - `g_t = σ(x_t W_g)` (gate)
   - `a = σ(decay)` (learnable per-channel decay)
   - `s_t = a ⊙ s_{t-1} + k_t ⊙ v_t` (diagonal recurrent state)
   - `y_t = g_t ⊙ (r_t ⊙ tanh(s_t))`
   - output projection `o_t = y_t W_o`
3. **Residual add**
4. **Pre-norm + SwiGLU FFN**
   - `ffn(x)= ( (xW_up ⊙ SiLU(xW_gate)) W_down )`
5. **Residual add**

### 4.2 Why this choice

- **No quadratic attention matrix**: removes `T x T` attention score storage.
- **Constant inference state**: per layer state is `D` (or `D*H` for richer variants), not `T * D`.
- **Simple ops**: matmul, elementwise mul/add, sigmoid/tanh/silu — easy to port to CPU/Vulkan.
- **Trainable with ordinary autograd**: Phase 1 uses explicit step-unrolled recurrence (correct reference).
- **Mobile-friendly**: predictable memory and low kernel diversity.

### 4.3 Known limitations (honest)

- Current implementation is a **small reference form**, not an optimized parallel-scan kernel.
- Diagonal recurrence is simpler than full SSM/selective scan; quality may be lower than mature architectures.
- No RoPE/attention hybrid yet.
- No long-context benchmark performed in Phase 1.

## 5. Implemented Model Components (Phase 1)

- `Linear` (dense layer)
- `Embedding` (row gather)
- `RMSNorm`
- `GLRBlock` (selected architecture)
- `OsmiumTinyGLRModel` (embedding + GLR blocks + LM head)
- `TinyMLP` (smoke-test/training correctness baseline)

## 6. Architecture Roadmap

1. Add parallel associative-scan training form for GLR.
2. Add hybrid local-conv + GLR block.
3. Add quantization-friendly kernels (int8/int4 weights).
4. Add KV-free long-context evaluation harness.
5. Compare GLR vs Transformer baseline on same parameter budget (desktop first).
