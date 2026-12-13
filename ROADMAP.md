# Osmium Roadmap

## Phase 1 (Completed Foundation)

- [x] Project structure and build system (Makefile, C++17)
- [x] Core tensor (f32 CPU)
- [x] Autograd (reverse-mode dynamic graph)
- [x] CPU backend + backend registry
- [x] Vulkan backend skeleton (explicitly unavailable/not implemented)
- [x] Basic ops (matmul, activations, softmax, cross-entropy, reductions, norms)
- [x] GLR block (selected architecture) + TinyMLP baseline
- [x] Optimizers (SGD, AdamW)
- [x] Checkpoint save/load
- [x] End-to-end train+infer demo
- [x] Tests passing (6 suites / 31 tests / 306 checks)

## Phase 2 (Correctness + Runtime Basics)

- [ ] Gradient clipping, NaN/Inf detection
- [ ] Better tensor broadcasting
- [ ] Memory pool / allocation tracking integration
- [ ] Model serialization format (weights + config)
- [ ] Tokenizer and text dataset loader
- [ ] Benchmark harness (latency, memory, throughput)
- [ ] CPU kernel optimization (blocked matmul, threading)

## Phase 3 (Portable GPU)

- [ ] Vulkan device/buffer/pipeline initialization
- [ ] SPIR-V kernels for matmul/elementwise/softmax/rmsnorm
- [ ] Vulkan backend capability probing and fallback
- [ ] Golden-test parity vs CPU
- [ ] Android build target (NDK)

## Phase 4 (NVIDIA / Desktop Training)

- [ ] CUDA backend (matmul + training ops)
- [ ] Mixed precision (FP16/BF16/FP32 accumulation)
- [ ] Optimizer state memory optimization
- [ ] 50M-200M model training experiments on RTX 3060
- [ ] Profiling and kernel fusion

## Phase 5 (Mobile/Edge)

- [ ] QNN delegate integration (Snapdragon/Hexagon)
- [ ] Thermal-aware scheduler (ADPF signals)
- [ ] Checkpointed burst training mode
- [ ] Android foreground training demo (small model)
- [ ] Quantized inference path (int8/int4)

## Phase 6 (Scale)

- [ ] Layer streaming / mmap for large models
- [ ] 1B parameter training experiment plan on RTX 3060
- [ ] AMD ROCm backend
- [ ] Intel SYCL backend
- [ ] Multi-backend graph partitioning

## Success Criteria for Next Milestone

- Vulkan matmul matches CPU within tolerance.
- GLR model trains on a real text dataset (small corpus).
- Memory usage measured and reported per training step.
- Android ARM64 CPU build runs the same tiny training demo.
