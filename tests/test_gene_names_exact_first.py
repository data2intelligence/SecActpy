"""A gene the signature and the data both name the same way keeps its own row.

SecAct's table reads CIR1 as UBE2V1, MPP6 as MPHOSPH6 and TTC30A/TTC30B as IFT70A, so mapping
every data name dropped CytoSig genes or gave UBE2V1 the counts of CIR1."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps

from secactpy.gene_symbols import map_to_panel, rm_duplicates
from secactpy.inference import secact_activity_inference_scrnaseq, secact_activity_inference_st

ad = pytest.importorskip("anndata")
PAIRS = ["UBE2V1", "CIR1", "MPHOSPH6", "MPP6"]


def test_names_the_signature_uses_are_kept():
    mapped, displaced = map_to_panel(["CIR1", "MPP6", "TTC30A", "IL8"], ["CIR1", "MPP6", "TTC30A", "CXCL8"])
    assert mapped.tolist() == ["CIR1", "MPP6", "TTC30A", "CXCL8"] and not displaced.any()


def test_a_renamed_row_never_displaces_the_row_that_had_the_name():
    names, sums = ["CIR1", "UBE2V1", "UEV1A"], np.array([9., 1., 5.])
    mapped, displaced = map_to_panel(names, ["UBE2V1"])
    assert displaced.tolist() == [True, False, True]
    assert rm_duplicates(mapped, row_sums=np.where(displaced, -np.inf, sums)).tolist() == [1]
    mapped, displaced = map_to_panel(["CIR1", "UEV1A"], ["UBE2V1"])     # no exact row: the larger
    assert not displaced.any() and rm_duplicates(mapped, row_sums=np.array([1., 5.])).tolist() == [1]


@pytest.fixture(scope="module")
def data():
    """The signature names all four genes; the data has them under the same names, the
    wrongly mapped ones larger."""
    rng = np.random.default_rng(0)
    genes = [f"XGENE{i}" for i in range(80)] + PAIRS
    sig = pd.DataFrame(rng.normal(size=(84, 5)), index=genes, columns=[f"P{i}" for i in range(5)])
    counts = rng.poisson(3.0, (60, 84)).astype(float) + 1
    counts[:, [81, 83]] += 20
    return sig, genes, counts


def _neutral(genes):
    """The same table with names the alias table does not know: what no mapping gives."""
    return [f"N{g}" if g in PAIRS else g for g in genes]


def _same(a, b):
    for k in ("beta", "se", "zscore", "pvalue"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)


@pytest.mark.parametrize("mode", ["bulk", "cell", "stream"])
def test_scrnaseq(data, mode, tmp_path):
    sig, genes, counts = data
    out = []
    for names in (genes, _neutral(genes)):
        a = ad.AnnData(sps.csr_matrix(counts), obs=pd.DataFrame({"ct": ["a", "b"] * 30},
                       index=[f"c{i}" for i in range(60)]), var=pd.DataFrame(index=names))
        kw = {}
        if mode == "stream":
            p = tmp_path / f"{len(out)}.h5ad"
            a.write_h5ad(p)
            a, kw = str(p), {"streaming": True}
        out.append(secact_activity_inference_scrnaseq(
            a, cell_type_col="ct", sig_matrix=sig.set_axis(names), is_group_sig=False, n_rand=20,
            is_single_cell_level=mode != "bulk", backend="numpy", **kw))
    _same(*out)


@pytest.mark.parametrize("control", [False, True])
def test_st(data, control):
    sig, genes, counts = data
    out = []
    for names in (genes, _neutral(genes)):
        f = pd.DataFrame(counts.T, index=names, columns=[f"s{i}" for i in range(60)])
        out.append(secact_activity_inference_st(
            f, input_control=f.iloc[:, ::-1] + 1 if control else None, sig_matrix=sig.set_axis(names),
            is_group_sig=False, n_rand=20, backend="numpy"))
    _same(*out)
