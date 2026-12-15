#!/usr/bin/env bash
# Install smoke test: build the wheel, install it into a fresh venv and use it from outside
# the source tree. Catches packaging bugs an editable install hides (a subpackage or a data
# file missing from the wheel).
#
# Usage: bash scripts/install_smoke.sh [PYTHON]        (default: python3)
# Env:   SMOKE_DIR          work directory (default: a new mktemp -d, removed on success)
#        SECACTPY_DATA_DIR  where LinCytoSig is cached/downloaded (default: $SMOKE_DIR/signatures)
set -euo pipefail

PYTHON=${1:-python3}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${SMOKE_DIR:-$(mktemp -d)}
mkdir -p "$WORK"
export SECACTPY_DATA_DIR=${SECACTPY_DATA_DIR:-$WORK/signatures}
echo "== work dir: $WORK"

echo "== fresh venv"
"$PYTHON" -m venv "$WORK/venv"
VPY="$WORK/venv/bin/python"
"$VPY" -m pip install -q --upgrade pip build

echo "== build wheel"
rm -rf "$WORK/dist"
"$VPY" -m build --wheel --outdir "$WORK/dist" "$REPO" >"$WORK/build.log" 2>&1 || { tail -30 "$WORK/build.log"; exit 1; }
WHEEL=$(ls "$WORK"/dist/secactpy-*.whl)
echo "   $(basename "$WHEEL") ($(du -h "$WHEEL" | cut -f1))"

echo "== wheel contents"
"$VPY" - "$WHEEL" "$REPO" <<'EOF'
import pathlib, sys, zipfile
wheel, repo = sys.argv[1], pathlib.Path(sys.argv[2])
names = set(zipfile.ZipFile(wheel).namelist())
# Every .py module of the source package must be in the wheel.
want = {str(p.relative_to(repo)) for p in (repo / "secactpy").rglob("*.py")
        if "__pycache__" not in p.parts}
want |= {"secactpy/data/SecAct.tsv.gz", "secactpy/data/CytoSig.tsv.gz"}
missing = sorted(want - names)
for n in sorted(x for x in names if x.startswith(("secactpy/data/", "secactpy/app/"))):
    print("  ", n)
if missing:
    sys.exit(f"FAIL: missing from wheel: {missing}")
print(f"   ok: all {len(want)} expected files present")
EOF

echo "== install wheel[app] into the fresh venv"
"$VPY" -m pip install -q "${WHEEL}[app]"

cd "$WORK"   # never import the source tree
echo "== use the installed package"
"$WORK/venv/bin/secactpy" --version
test -x "$WORK/venv/bin/secactpy-app" || { echo "FAIL: secactpy-app entry point not installed"; exit 1; }
"$VPY" - <<'EOF'
import importlib.metadata as md
import os, sys
import numpy as np, pandas as pd
import secactpy
from secactpy.signature import AVAILABLE_SIGNATURES, load_signature

site = os.path.dirname(os.path.dirname(secactpy.__file__))
assert "site-packages" in site, f"imported from {secactpy.__file__}, not the installed wheel"
assert secactpy.__version__ == md.version("secactpy"), (secactpy.__version__, md.version("secactpy"))
print("   secactpy", secactpy.__version__, "from", secactpy.__file__)

# The secactpy-app entry point's target, and the Dash app it builds (layouts + callbacks).
ep = [e for e in md.entry_points(group="console_scripts") if e.name == "secactpy-app"]
assert ep, "secactpy-app entry point not registered"
assert callable(ep[0].load())
from secactpy.app.main import create_app
create_app()
print("   secactpy-app target", ep[0].value, "loads; create_app() ok")

n_loaded = 0
for name in AVAILABLE_SIGNATURES:
    sig = load_signature(name)
    assert sig.shape[0] > 1000 and sig.shape[1] > 10 and np.isfinite(sig.to_numpy()).all(), name
    print(f"   load_signature({name!r}): {sig.shape}")
    n_loaded += 1
assert n_loaded == len(AVAILABLE_SIGNATURES) >= 3, n_loaded

sig = load_signature("secact")
genes = sig.index[:500]
rs = np.random.RandomState(0)
expr = pd.DataFrame(rs.randn(len(genes), 3), index=genes, columns=["a", "b", "c"])
res = secactpy.secact_activity_inference(expr, is_differential=True, n_rand=20, verbose=False)
for k in ("beta", "se", "zscore", "pvalue"):
    assert res[k].shape == (sig.shape[1], 3) and np.isfinite(res[k].to_numpy()).all(), k
print(f"   tiny inference: beta/se/zscore/pvalue {res['zscore'].shape}, all finite")
EOF

echo "PASS: install smoke"
if [ -z "${SMOKE_DIR:-}" ]; then rm -rf "$WORK"; fi
