"""SecAct R parity without R at test time.

The goldens in tests/data/secact_r_parity/ were generated once from SecAct R's pure-R path
(backend="cpu-pure", rng_method="mt19937" -- SecAct R's default) by
scripts/generate_secact_r_goldens.R; PROVENANCE.txt records the SecAct and R versions.
secactpy's *default* call must reproduce them: beta/se/zscore to rounding, permutation
p-values exactly. ``test_old_srand_default_does_not_match`` keeps the comparison honest: the
pre-0.4.0 default (rng_method="srand") must fail the same check.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from secactpy import secact_activity_inference

DATA = Path(__file__).parent / "data" / "secact_r_parity"
LAMBDA = 5e5          # PROVENANCE.txt: the R call's lambda
NRAND = 100
# Measured on the committed fixture: beta 9e-19, se 8e-20, zscore 1e-14, pvalue 0.
ATOL = {"beta": 1e-12, "se": 1e-12, "zscore": 1e-10, "pvalue": 0.0}


def _read(name):
    path = DATA / name
    if not path.exists():
        pytest.fail(f"missing golden {path}; regenerate with scripts/generate_secact_r_goldens.R")
    return pd.read_csv(path, sep="\t", index_col=0, float_precision="round_trip")


@pytest.fixture(scope="module")
def fixture_inputs():
    return _read("expression.tsv.gz"), _read("signature.tsv.gz")


def _mismatches(result, prefix, keys):
    """Per-output max |python - R|; returns {key: diff} for those beyond tolerance."""
    bad = {}
    for k in keys:
        gold = _read(f"{prefix}_{k}.tsv.gz")
        got = result[k]
        assert set(got.index) == set(gold.index), f"{k}: row labels differ from R"
        assert list(got.columns) == list(gold.columns), f"{k}: columns differ from R"
        diff = np.abs(got.loc[gold.index, gold.columns].to_numpy() - gold.to_numpy())
        assert np.isfinite(gold.to_numpy()).all(), f"{k}: golden has non-finite values"
        if not (diff <= ATOL[k]).all():
            bad[k] = float(np.nanmax(diff))
    return bad


def test_default_matches_secact_r_permutation(fixture_inputs):
    expr, sig = fixture_inputs
    res = secact_activity_inference(expr, sig_matrix=sig, lambda_=LAMBDA, n_rand=NRAND,
                                    verbose=False)
    bad = _mismatches(res, f"nrand{NRAND}", ["beta", "se", "zscore", "pvalue"])
    assert not bad, f"secactpy default differs from SecAct R (max |diff|): {bad}"


def test_beta_matches_secact_r_nrand0(fixture_inputs):
    # SecAct R's pure-R kernel leaves se/zscore/pvalue undefined at nrand=0 (it divides by
    # nrand); secactpy runs an analytic t-test there, so only beta is comparable.
    expr, sig = fixture_inputs
    res = secact_activity_inference(expr, sig_matrix=sig, lambda_=LAMBDA, n_rand=0,
                                    verbose=False)
    assert not _mismatches(res, "nrand0", ["beta"])


def test_old_srand_default_does_not_match(fixture_inputs):
    # The check must be able to fail: the generator SecActpy <= 0.3.x used by default
    # draws a different permutation null, so se/zscore/pvalue cannot match R's default.
    expr, sig = fixture_inputs
    res = secact_activity_inference(expr, sig_matrix=sig, lambda_=LAMBDA, n_rand=NRAND,
                                    rng_method="srand", verbose=False)
    bad = _mismatches(res, f"nrand{NRAND}", ["beta", "se", "zscore", "pvalue"])
    assert "beta" not in bad            # beta does not depend on the permutations
    assert {"se", "zscore", "pvalue"} <= set(bad), bad
