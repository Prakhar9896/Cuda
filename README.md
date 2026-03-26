# CUDA Medical Image Denoising

Modular CUDA C++ project for grayscale medical image denoising with CPU vs GPU benchmarking.

## Features
- Grayscale image loading/saving via OpenCV
- Noise models:
  - Gaussian
  - Salt & Pepper
  - Rician
- CPU denoisers:
  - Median filter
  - Non-Local Means (NLM)
- CUDA denoisers:
  - Median filter kernel
  - NLM kernel
- CUDA optimizations:
  - Shared-memory tiled kernels
  - Coalesced global reads for tile loading
  - Runtime block-size tuning (`--block-x`, `--block-y`)
- Metrics:
  - PSNR
  - SSIM
- Benchmarking:
  - Average runtime over warmup + repeated runs
  - CPU/GPU speedup reporting

## Build
Prerequisites:
- CUDA Toolkit
- OpenCV
- CMake 3.20+
- C++17 compiler

```bash
cmake -S . -B build
cmake --build build --config Release
```

## Run
```bash
build\Release\med_denoise.exe <input_image> <output_dir> [options]
```

Example:
```bash
build\Release\med_denoise.exe data\brain_mri.png outputs --median-k 3 --search-r 7 --patch-r 1 --h 0.10 --block-x 16 --block-y 16 --runs 10
```

## CLI Options
- `--median-k <odd int>` median kernel size (default `3`)
- `--search-r <int>` NLM search radius (default `7`)
- `--patch-r <int>` NLM patch radius (default `1`)
- `--h <float>` NLM filtering strength (default `0.10`)
- `--block-x <int>` CUDA block width (default `16`)
- `--block-y <int>` CUDA block height (default `16`)
- `--warmup <int>` warmup iterations (default `2`)
- `--runs <int>` benchmark runs (default `10`)
- `--gauss-sigma <float>` Gaussian sigma (default `0.05`)
- `--sp-prob <float>` Salt & Pepper probability (default `0.02`)
- `--rician-sigma <float>` Rician sigma (default `0.05`)

## Outputs
For each noise type, saves:
- `<noise>_noisy.png`
- `<noise>_cpu_median.png`
- `<noise>_gpu_median.png`
- `<noise>_cpu_nlm.png`
- `<noise>_gpu_nlm.png`

Also saves:
- `clean.png`

Console output includes PSNR/SSIM and CPU vs GPU timing speedups for Median and NLM.
