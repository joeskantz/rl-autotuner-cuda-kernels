# Reproducing the Experiments

Run all commands from the repo root.

## Tested environment

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti (`sm_120`) |
| NVIDIA driver (Windows) | 616.92 |
| OS | Windows with WSL2, Ubuntu 24.04.3 |
| CUDA toolkit | 13.0 (`nvcc` 13.0.88) |
| Nsight Compute | 2025.3.1 |
| g++ | 13.3.0 |
| GNU Make | 4.3 |

Timing results depend on the GPU, driver, and toolkit versions.

## 1. Set up the GPU environment

Follow [setup-wsl-windows.md](setup-wsl-windows.md), including its GPU and profiler checks.

## 2. Build and test the kernels

```bash
make test
```

This compiles `bench/test_sgemm.cu` into `build/test_sgemm`, then checks each kernel against cuBLAS on four matrix shapes. A kernel passes if its maximum relative error is below `1e-3`.

The run takes a few seconds and should end with:

```text
ALL PASSED (0 failures)
```

Timings vary between runs. On 4096 x 4096 x 4096, the naive kernel should reach about 9% of cuBLAS throughput. Notice the `%cuBLAS` value for 127 x 257 x 129: this shape is too small to time meaningfully and can show the naive kernel beating cuBLAS. This is expected and can be ignored.