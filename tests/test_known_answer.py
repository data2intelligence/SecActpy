"""Known-answer tests: inputs whose correct output is known without a reference run.

1. Pure noise: Y independent of X, so permutation and t-test p-values are ~Uniform(0, 1) and
   the fraction below 0.05 must be near 0.05 (seeded, so the bounds are deterministic).
2. Planted effect: Y = X[:, j] * effect + noise must give the planted feature the right sign,
   the largest |z| and a small p, for both inference methods.
3. Garbage input (NaN, inf, no gene overlap, misaligned rows) must be refused, not computed.
"""

import numpy as np
import pandas as pd
import pytest

from secactpy import ridge, secact_activity_inference

N_GENES, N_FEAT = 400, 12


def _signature(seed=0):
    rs = np.random.RandomState(seed)
    genes = [f"G{i}" for i in range(N_GENES)]
    return pd.DataFrame(rs.randn(N_GENES, N_FEAT), index=genes,
                        columns=[f"F{j}" for j in range(N_FEAT)])


def _noise(n_samples, seed):
    rs = np.random.RandomState(seed)
    return pd.DataFrame(rs.randn(N_GENES, n_samples), index=_signature().index,
                        columns=[f"S{k}" for k in range(n_samples)])


def _infer(Y, n_rand, **kw):
    return secact_activity_inference(Y, sig_matrix=_signature(), is_differential=True,
                                     is_group_sig=False, lambda_=1.0, n_rand=n_rand,
                                     verbose=False, **kw)


# --- 1. Pure noise: calibrated false-positive rate --------------------------------------

@pytest.mark.parametrize("n_rand", [200, 0], ids=["permutation", "ttest"])
def test_pure_noise_false_positive_rate(n_rand):
    res = _infer(_noise(60, seed=11), n_rand)       # 12 x 60 = 720 null tests
    p = res["pvalue"].to_numpy()
    assert np.isfinite(p).all() and ((p > 0) & (p <= 1)).all()
    fpr = float((p < 0.05).mean())
    # Binomial(720, 0.05) has sd 0.008; the tests share Y so allow a wider band. A test
    # that is anti-conservative (e.g. se too small) or dead (p ~ 1) falls outside.
    assert 0.02 <= fpr <= 0.09, f"false-positive rate {fpr:.3f} not near 0.05"
    # The null p-values should also not pile up at 1 (a dead test passes the upper bound).
    assert 0.35 <= float(np.median(p)) <= 0.65


# --- 2. Planted effect is recovered -------------------------------------------------------

@pytest.mark.parametrize("n_rand", [200, 0], ids=["permutation", "ttest"])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["positive", "negative"])
def test_planted_effect_recovered(n_rand, sign):
    sig = _signature()
    Y = _noise(4, seed=5)
    j = 3
    Y = Y.add(sign * 0.5 * sig.iloc[:, j], axis=0)
    res = _infer(Y, n_rand)
    z, p = res["zscore"], res["pvalue"]
    feat = sig.columns[j]
    assert (np.sign(z.loc[feat]) == sign).all(), z.loc[feat]
    assert (p.loc[feat] <= 0.01).all(), p.loc[feat]
    # It is the strongest signal in every sample.
    assert (z.abs().idxmax(axis=0) == feat).all()


# --- 3. Garbage in is refused ---------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("where", ["expression", "signature"])
def test_non_finite_input_refused(bad, where):
    Y, sig = _noise(3, seed=1), _signature()
    target = Y if where == "expression" else sig
    target.iloc[7, 1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        secact_activity_inference(Y, sig_matrix=sig, is_differential=True,
                                  is_group_sig=False, n_rand=10, verbose=False)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("arg", ["X", "Y"])
def test_ridge_refuses_non_finite(bad, arg):
    # copies: under pandas 3 copy-on-write, .to_numpy() is a read-only view
    X, Y = _signature().to_numpy().copy(), _noise(3, seed=1).to_numpy().copy()
    (X if arg == "X" else Y)[7, 1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        ridge(X, Y, n_rand=10)


def test_no_gene_overlap_refused():
    Y = _noise(3, seed=1)
    Y.index = [f"other{i}" for i in range(N_GENES)]
    with pytest.raises(ValueError, match="overlapping genes"):
        _infer(Y, 10)


def test_ridge_misaligned_rows_refused():
    with pytest.raises(ValueError, match="same number of rows"):
        ridge(_signature().to_numpy(), _noise(3, seed=1).to_numpy()[:-1], n_rand=10)
