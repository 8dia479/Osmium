# Test Report (Phase 1)

## Date
2026-12-13

## Environment
- Arch: x86_64
- CPU cores: 2
- RAM: 3.8 GiB
- Compiler: g++ (Debian 12.2.0-14+deb12u1) 12.2.0
- Build: `make -j2 all`

## Build Result
**PASS** (all targets compiled)

Built binaries:
- `build/bin/osmium_train_tiny`
- `build/bin/test_autograd`
- `build/bin/test_checkpoint`
- `build/bin/test_glr`
- `build/bin/test_ops`
- `build/bin/test_tensor`
- `build/bin/test_training`

## Test Command
```bash
make test
```

## Test Summary
**PASS** — 6/6 suites passed, 31 tests passed, 306 checks passed (0 failed)

## Actual Test Output

```text
=== RUN build/bin/test_autograd ===
=== test_autograd (6 tests) ===
[OK]   autograd_matmul_grad
[OK]   autograd_numerical_grad_matmul
[OK]   autograd_relu_grad
[OK]   autograd_chain_rule
[OK]   autograd_cross_entropy_numerical
[OK]   autograd_mlp_backward
=== test_autograd result: 6/6 passed, 0 failed, 37 checks ===
=== PASS build/bin/test_autograd ===
=== RUN build/bin/test_checkpoint ===
=== test_checkpoint (3 tests) ===
[OK]   checkpoint_save_load_roundtrip
[OK]   checkpoint_restore_preserves_inference
[OK]   runtime_predict_classes
=== test_checkpoint result: 3/3 passed, 0 failed, 50 checks ===
=== PASS build/bin/test_checkpoint ===
=== RUN build/bin/test_glr ===
=== test_glr (3 tests) ===
[OK]   glr_block_forward_shape
[OK]   glr_block_backward_has_grads
  GLR tiny LM initial_loss=3.70457 final_loss=0.00235
[OK]   glr_tiny_lm_forward_and_train_step
=== test_glr result: 3/3 passed, 0 failed, 146 checks ===
=== PASS build/bin/test_glr ===
=== RUN build/bin/test_ops ===
=== test_ops (10 tests) ===
[OK]   add_basic
[OK]   mul_basic
[OK]   matmul_basic
[OK]   matmul_rectangular
[OK]   relu_basic
[OK]   softmax_rows_sum_to_one
[OK]   cross_entropy_basic
[OK]   cross_entropy_wrong_target
[OK]   transpose_basic
[OK]   gather_rows_basic
=== test_ops result: 10/10 passed, 0 failed, 35 checks ===
=== PASS build/bin/test_ops ===
=== RUN build/bin/test_tensor ===
=== test_tensor (6 tests) ===
[OK]   tensor_zeros_shape
[OK]   tensor_ones_fill
[OK]   tensor_from_vector
[OK]   tensor_randn_stats
[OK]   tensor_reshape
[OK]   tensor_contiguous_strides
=== test_tensor result: 6/6 passed, 0 failed, 27 checks ===
=== PASS build/bin/test_tensor ===
=== RUN build/bin/test_training ===
=== test_training (3 tests) ===
[OK]   sgd_updates_parameters
  initial_loss=0.724366 final_loss=0.000962711
[OK]   training_loss_decreases_mlp
[OK]   training_all_parameters_updated
=== test_training result: 3/3 passed, 0 failed, 11 checks ===
=== PASS build/bin/test_training ===

Test summary: 6/6 passed, 0 failed
```

## End-to-End Demo (Actual)

Command:
```bash
./build/bin/osmium_train_tiny
```

Output:
```text
=== Osmium Phase 1: tiny training + inference demo ===
Backends:
  - cpu available=yes f32=1 f16=0 notes=Reference CPU backend (f32). Phase 1 baseline.
  - vulkan available=no f32=1 f16=1 notes=Skeleton only. NOT IMPLEMENTED in this environment (no Vulkan SDK/driver).

Training TinyMLP on XOR (4 samples, 2 classes)...
  step=0 loss=0.724366
  step=50 loss=0.05328
  step=100 loss=0.0082037
  step=150 loss=0.00437691
  step=200 loss=0.0028224
  step=250 loss=0.0020056
  step=300 loss=0.00150837
  step=350 loss=0.00118369
  step=399 loss=0.000962711
Training done. initial_loss=0.724366 final_loss=0.000962711 time_ms=3.23206
Predictions (expect 0,0,1,1): 0,0,1,1
Checkpoint saved: yes path=build/tiny_mlp_checkpoint.bin
Checkpoint loaded: yes step=400 loss=0.000962711
Predictions after restore (expect 0,0,1,1): 0,0,1,1

RESULT: PASS
```

## What Was Verified

- Tensor creation/shape/stride/reshape
- Core ops: add/mul/matmul/relu/softmax/transpose/gather/cross-entropy
- Autograd: matmul analytical gradient, numerical gradient checks, ReLU gradient, chain rule, cross-entropy numerical gradient, MLP backward nonzero grads
- Training: SGD parameter update, AdamW training loop, loss decreases, parameters change
- Checkpoint: save/load roundtrip, restore preserves inference
- Runtime: class prediction after checkpoint restore
- Architecture (GLR): forward shape, backward grads, tiny GLR LM training loss decreases (3.70457 -> 0.00235)

## Not Verified / Not Run

- No GPU benchmark (no GPU/Vulkan/CUDA device used)
- No performance comparison vs PyTorch/other baseline (not measured in this phase)
- No large-model training
- No Android/Flip6 on-device execution in this phase
- No f16/int8 kernels

## Known Issues / Limitations

- CPU f32 only for actual compute.
- No gradient clipping/NaN guard.
- GLR is reference unrolled form (not optimized scan kernel).
- Memory allocator is tracking-only; no pool/mmap/offload.
- Vulkan/CUDA/ROCm/Intel/NPU backends are not implemented (Vulkan is a skeleton).

## Phase 2 Update (same day, CPU only)

### Additional build
- `build/bin/test_training_utils` — PASS
- `build/bin/bench_matmul` — built and run

### Additional tests
- `test_training_utils`: 3/3 passed, 208 checks
  - gradient clip norm scaling
  - NaN/Inf detection
  - training step with clip + finite guard

### Full suite after Phase 2 changes
- **7/7 suites passed, 0 failed** (includes previous 6 + training_utils)

### CPU Matmul Benchmark (real measurement, this sandbox)
Command: `./build/bin/bench_matmul`
Environment: x86_64, 2 CPU cores

| Size | Threads | Time (ms) | GFLOP/s |
|---:|---:|---:|---:|
| 128x128 | 1 | 1.102 | 3.805 |
| 128x128 | 2 | 0.710 | 5.908 |
| 256x256 | 1 | 8.947 | 3.750 |
| 256x256 | 2 | 5.574 | 6.020 |
| 512x512 | 1 | 78.262 | 3.430 |
| 512x512 | 2 | 43.613 | 6.155 |

Notes:
- This is a CPU-only microbenchmark (blocked matmul + std::thread).
- Not comparable to GPU claims. No CUDA/Vulkan hardware benchmark was run.

## Phase 4/6 Groundwork Update (same day)

### Additional tests
- `test_safetensors`: 1/1 passed, 48 checks (safetensors F32 roundtrip)
- `test_data`: 2/2 passed, 8 checks (char tokenizer roundtrip, dataloader batching)

### New modules (built)
- `runtime/safetensors.cpp` — minimal F32 safetensors writer/reader
- `data/tokenizer.cpp` — char tokenizer + text dataloader

### Total (this session)
- All tests built and passing in this environment (CPU-only).
