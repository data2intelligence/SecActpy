# GPU Acceleration

SecActPy supports GPU acceleration via CuPy for large-scale analysis.

## Setup

```python
from secactpy import secact_activity_inference, CUPY_AVAILABLE

print(f"GPU available: {CUPY_AVAILABLE}")

# Auto-detect GPU
result = secact_activity_inference(expression, backend='auto')

# Force GPU
result = secact_activity_inference(expression, backend='cupy')
```

## Performance Benchmarks

| Dataset | R (Mac M1) | R (Linux) | Py (CPU) | Py (GPU) | Speedup |
|---------|------------|-----------|----------|----------|---------|
| Bulk (1,170 sp × 1,000 samples) | 74.4s | 141.6s | 128.8s | 6.7s | 11–19x |
| scRNA-seq (1,170 sp × 788 cells) | 54.9s | 117.4s | 104.8s | 6.8s | 8–15x |
| Visium (1,170 sp × 3,404 spots) | 141.7s | 379.8s | 381.4s | 11.2s | 13–34x |
| CosMx (151 sp × 443,515 cells) | 936.9s | 976.1s | 1226.7s | 99.9s | 9–12x |

<details>
<summary>Benchmark Environment</summary>

- **Mac CPU**: M1 Pro with VECLIB (8 cores)
- **Linux CPU**: AMD EPYC 7543P (4 cores)
- **Linux GPU**: NVIDIA A100-SXM4-80GB

</details>

## CUDA Version Notes

```bash
# CUDA 12.x (and newer drivers): installs cupy-cuda12x
pip install "secactpy[gpu]"

# CUDA 11.x: installs cupy-cuda11x (cupy backend only)
pip install "secactpy[gpu-cuda11]"
```

> **Changed in 0.4.0**: `[gpu]` now installs `cupy-cuda12x` (it was `cupy-cuda11x`). flashregpy's
> `cuda_native` kernel links CUDA 12 libraries, so CUDA 12 CuPy is the one that works with every
> GPU backend. Install only one CuPy wheel: if upgrading an environment that has `cupy-cuda11x`,
> run `pip uninstall cupy-cuda11x` first.
