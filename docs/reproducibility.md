# Reproducibility

SecActPy supports three RNG backends via the `rng_method` parameter. They share
SecAct's Fisher–Yates shuffle and differ only in the source of random numbers:

| `rng_method` | Description | Use case |
|---|---|---|
| `'mt19937'` (default; alias `'gsl'`) | GSL-compatible Mersenne Twister | **Matches SecAct R's default** (`rng_method="mt19937"`, any R backend), on every platform |
| `'srand'` | C stdlib `srand()`/`rand()` via ctypes | Matches SecAct R run with `rng_method="srand"` (RidgeFast/RidgeCuda only), **on the same platform**; the SecActpy 0.2.x–0.3.x default |
| `'numpy'` | Native NumPy RNG (~70x faster) | Fast analysis when reproducibility with R is not needed |

## Matching SecAct R (default)

SecAct R's `SecAct.activity.inference(..., rng_method = "mt19937")` is the R
default, and `mt19937` is the only generator its pure-R path (`backend = "cpu-pure"`)
supports. SecActPy's default draws the same permutation table, so with the same
inputs, `lambda`, `nrand` and `seed`, beta / se / zscore agree to ~1e-12 and the
permutation p-values are identical. `tests/test_secact_r_parity.py` checks this
against goldens generated once from SecAct R (`scripts/generate_secact_r_goldens.R`).

```python
result = secact_activity_inference(
    expression,
    is_differential=True,
    sig_matrix="secact",
    lambda_=5e5,
    n_rand=1000,
    seed=0,            # rng_method="mt19937" is the default
)
```

## SecActPy ≤ 0.3.x results and the `srand` path

Before 0.4.0 the default was `rng_method='srand'` (C `rand()`), which matches
SecAct R only when R is run with `rng_method = "srand"` through its RidgeFast /
RidgeCuda accelerators, and only on the same platform (C `rand()` is
libc-specific). With the old default, z-scores differ from SecAct R's default by up
to ~8 on real data. To reproduce a result produced by SecActPy ≤ 0.3.x, pass
`rng_method="srand"` explicitly:

```python
result = secact_activity_inference(expression, rng_method="srand")
```

## Fastest analysis

For maximum throughput when reproducibility is not required:

```python
result = secact_activity_inference(
    expression,
    rng_method="numpy",  # ~70x faster permutation generation
)
```
