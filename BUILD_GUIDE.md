# Build Guide (Phase 1)

## Environment Used for This Report

- OS: Debian Linux (sandbox)
- Arch: x86_64
- CPU cores: 2
- RAM: 3.8 GiB
- Compiler: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`
- Python: 3.11.2 (used only for small tooling/patching during development)
- Make: GNU make
- CMake: not installed in this environment
- Vulkan SDK/headers: not installed in this environment

## Build

```bash
cd /home/user/Osmium
make clean
make -j2 all
```

## Run Tests

```bash
make test
```

## Run End-to-End Demo

```bash
./build/bin/osmium_train_tiny
```

## Outputs

- Binaries: `build/bin/`
- Objects: `build/obj/`
- Demo checkpoint: `build/tiny_mlp_checkpoint.bin`

## Notes

- Phase 1 build uses plain `Makefile` (no external C++ dependencies).
- Vulkan backend is a compile-time skeleton only; it reports unavailable at runtime in this environment.
- No network/device access is required to build/run the Phase 1 CPU tests.
