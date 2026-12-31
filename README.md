<div align="center">

<picture>
  <source media="(prefers-color-scheme: light)" srcset="/docs/logo_slopml_light.svg">
  <img alt="slopml logo" src="/docs/logo_slopml_dark.svg" width="50%" height="50%">
</picture>

slopml is a forward-only, CUDA-focused fork of [tinygrad](https://github.com/tinygrad/tinygrad).

</div>

## Run on CUDA

Use Python 3.11 or newer on Linux with an NVIDIA GPU, a compatible CUDA driver, the CUDA Toolkit, and Clang.
The Python package still uses the `tinygrad` namespace.

```sh
python -m pip install -e .
python -c 'from tinygrad import Tensor; print((Tensor([1, 2, 3]) * 2).tolist())'
```

CUDA is the only supported accelerator backend. Clang builds host dispatch code and CPU reference kernels.
Disk and NumPy devices provide storage. There is no Metal runtime or autograd.

| `DEV` | Code generation |
| --- | --- |
| `CUDA` | Prefer CUDA C++ compiled by NVRTC |
| `CUDA:CUDA` | Require CUDA C++ compiled by NVRTC |
| `CUDA:PTX` | Generate PTX directly |
| `CUDA:NVCC` | Compile generated CUDA C++ with `nvcc` |

## Export a matmul kernel

Pass the dimensions `M N K` for `A[M,K] @ B[K,N]`. Both inputs use row-major storage.
The exporter lowers explicit `MATMUL` operations with the same compiler as the CUDA runtime.

```sh
python -m tinygrad.codegen.export_matmul 4096 4096 4096 --arch sm_120 > matmul.ptx
python -m tinygrad.codegen.export_matmul 256 4096 6656 --arch sm_120 --dtype bfloat16 --emit cuda > matmul.cu
```

PTX export does not need a GPU, driver, or toolkit, including on Apple Silicon. CUDA C++ export needs NVRTC and the CUDA headers.
The default input type is FP16. Floating-point kernels accumulate into FP32. INT8 kernels accumulate into INT32.
The current CUDA tensor-core path emits warp-level `mma.sync` instructions for supported floating-point tiles. INT8 uses the generic path.

## Run Muse Glimmer

Use a local Muse Glimmer 1.5 MLX affine 4-bit model directory. Install the optional model dependencies first.

```sh
python -m pip install -e '.[muse]'
python -m tinygrad.models.muse_glimmer_generate /path/to/model 'Say hello.'
python -m tinygrad.models.muse_glimmer_server /path/to/model
```

The server listens on `127.0.0.1:8000` by default. Both chat endpoints report decode tokens, seconds, and tokens per second.

## Verify

```sh
python -m pip install numpy
python -m unittest discover -s test/device/cuda -v
```

Without a CUDA driver, the runtime tests skip. The PTX codegen and host storage tests still run with Clang installed.
