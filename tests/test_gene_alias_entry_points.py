"""Old and current gene symbols give the same activity through every entry point that takes cells."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps

from secactpy.gene_symbols import _alias_map
from secactpy.inference import secact_activity_inference_scrnaseq, secact_activity_inference_st
from secactpy.signature import load_signature

ad = pytest.importorskip("anndata")


@pytest.fixture(scope="module")
def data():
    """400 signature genes, 60 of them given an older name that maps back to them; one duplicate pair."""
    sig = load_signature("secact").iloc[:, :12]
    amap = _alias_map()
    old = {}
    for a, s in amap.items():
        if a != s and a not in sig.index:
            old.setdefault(s, a)
    renamed = [g for g in sig.index if g in old][:60]
    mixed_case = [g for g in sig.index if g != g.upper() and g not in renamed][:5]
    genes = renamed + mixed_case + [g for g in sig.index if g not in set(renamed + mixed_case)][:335]
    assert len(renamed) == 60 and len(mixed_case) == 5
    counts = np.random.default_rng(0).poisson(3.0, (90, 400)).astype(float) + 1
    return sig, genes, [old.get(g, g) if g in set(renamed) else g for g in genes], counts


def _adata(counts, genes):
    obs = pd.DataFrame({"ct": np.repeat(["a", "b", "c"], 30)}, index=[f"c{i}" for i in range(90)])
    return ad.AnnData(counts.copy(), obs=obs, var=pd.DataFrame(index=list(genes)))


def _same(a, b):
    for k in ("beta", "se", "zscore", "pvalue"):
        assert a[k].shape == b[k].shape
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)


@pytest.mark.parametrize("single", [False, True])
def test_scrnaseq(data, single):
    sig, new, old, counts = data
    kw = dict(cell_type_col="ct", sig_matrix=sig, is_group_sig=False, is_single_cell_level=single, n_rand=20,
              backend="numpy")
    _same(secact_activity_inference_scrnaseq(_adata(counts, old), **kw),
          secact_activity_inference_scrnaseq(_adata(counts, new), **kw))


def test_scrnaseq_streaming(data, tmp_path):
    sig, new, old, counts = data
    out = []
    for name, genes in (("old", old), ("new", new)):
        p = tmp_path / f"{name}.h5ad"
        a = _adata(counts, genes)
        a.X = sps.csr_matrix(a.X)                    # streaming reads sparse files only
        a.write_h5ad(p)
        out.append(secact_activity_inference_scrnaseq(str(p), cell_type_col="ct", sig_matrix=sig, streaming=True,
                                                      is_group_sig=False, is_single_cell_level=True, n_rand=20,
                                                      backend="numpy"))
    _same(*out)


def test_st_with_a_control_that_has_a_duplicate(data):
    """The control's low duplicate row must be dropped before it is normalized (SecAct's rm_duplicates)."""
    sig, new, old, counts = data
    kw = dict(sig_matrix=sig, is_group_sig=False, n_rand=20, backend="numpy")

    def frame(g, c):
        return pd.DataFrame(c.T, index=g, columns=[f"s{i}" for i in range(c.shape[0])])
    ctrl = np.random.default_rng(1).poisson(3.0, (30, 400)).astype(float) + 1
    low = np.full((1, 30), .1)
    amap, taken = _alias_map(), set(old) | set(new) | set(sig.index)
    other = next(a for a, s in amap.items() if s in new[:60] and a not in taken)      # a second older name
    dup = pd.concat([frame(old, ctrl), pd.DataFrame(low, index=[other], columns=[f"s{i}" for i in range(30)])])
    _same(secact_activity_inference_st(frame(old, counts), input_control=dup, **kw),
          secact_activity_inference_st(frame(new, counts), input_control=frame(new, ctrl), **kw))


def test_ccc(data):
    """Expression and activity steps of the cell-cell communication both see the same genes."""
    from secactpy.ccc import secact_ccc_scrnaseq
    sig, new, old, counts = data
    kw = dict(cell_type_col="ct", sig_matrix=sig, is_group_sig=False, n_rand=20, min_cells=10, backend="numpy",
              act_diff_cutoff=0., padj_cutoff=1.1, exp_logfc_cutoff=0., exp_mean_all_cutoff=0.)
    a, b = (secact_ccc_scrnaseq(_adata(counts, g), **kw) for g in (old, new))
    _same(a["secreted_protein_activity"], b["secreted_protein_activity"])
    assert a["secreted_protein_expression"].keys() == b["secreted_protein_expression"].keys()
    for k, v in b["secreted_protein_expression"].items():
        pd.testing.assert_frame_equal(a["secreted_protein_expression"][k], v)
    pd.testing.assert_frame_equal(a["secreted_protein_ccc"], b["secreted_protein_ccc"])
