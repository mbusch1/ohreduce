# tests/test_regression_agbt19a484.py
"""Acceptance gate: ohreduce must regenerate AGBT19A_484 pre/postbaseline
products numerically identical to the current pipeline's outputs.

Needs the local data tree (marked ``localdata``): the frozen session cache
and the reference products under ~/AGBT19A_484_outergalaxy/Reduced, and
the ``agbt19a484_cfg`` fixture from conftest.py.  Comparisons are exact
(np.array_equal), column by column, CSV by CSV.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.localdata

# Reference project tree and its frozen products.
BASE = Path("/home/mpbusch/AGBT19A_484_outergalaxy")
REF_PRE = BASE / "Reduced" / "prebaseline"
REF_POST = BASE / "Reduced" / "postbaseline"


@pytest.fixture(scope="module")
def rebuilt(agbt19a484_cfg):
    """Copy the frozen session cache, then combine + baseline via ohreduce."""
    # Start from a clean reduced_dir holding only a copy of the cache.
    cfg = agbt19a484_cfg
    # Remove products left by an earlier run so nothing stale is compared.
    if cfg.reduced_dir.exists():
        shutil.rmtree(cfg.reduced_dir)
    cfg.cache_dir.mkdir(parents=True)
    # Seed the cache with the frozen per-session payloads (stage 1 output).
    for p in (BASE / "Reduced" / "cache").glob("*.pkl"):
        shutil.copy(p, cfg.cache_dir / p.name)

    # Stages 2-3: combine every position x window, then baseline all.
    from ohreduce import combine, products

    # Every position ...
    for name in cfg.positions:
        # ... times every IF window: combine, then write the prebaseline CSVs.
        for window in cfg.windows:
            res = combine.combine_position(cfg, name, window, verbose=False)
            products.save_prebaseline(cfg, res)
    products.postbaseline_all(cfg)

    # Replicate the project's post-hoc 1720 sky-frequency RFI mask
    # (AGBT19A_484 reduction/mask_1720_rfi.py: same constants and the same
    # pandas read->write round-trip) so the comparison sees the reference
    # products' final state.
    F1720, C_KMS, RFI_HZ = 1.72052990e9, 299792.458, (1721.18e6, 1721.24e6)
    # Patch each 1720 postbaseline CSV the way the project script did.
    for f in cfg.post_dir.glob("*_OH1720_*.csv"):
        df = pd.read_csv(f)
        fsky = F1720 * (1.0 - df["velocity_kms"].values / C_KMS)
        hit = (fsky >= RFI_HZ[0]) & (fsky <= RFI_HZ[1])
        # No channel falls in the RFI band: leave the file (and its bytes)
        # alone.
        if not hit.any():
            continue
        # Blank the cleaned spectrum in the RFI band.
        if "Ta_K_clean" in df:
            df.loc[hit, "Ta_K_clean"] = np.nan
        # Mark the same channels in the RFI mask column, if the file has one.
        if "rfi_mask" in df:
            df.loc[hit, "rfi_mask"] = 1
        df.to_csv(f, index=False)
    return cfg


def _assert_identical(new_csv, ref_csv):
    """Same columns in the same order, and every column exactly equal
    (float columns NaN-aware); the failure message names file:column."""
    new, ref = pd.read_csv(new_csv), pd.read_csv(ref_csv)
    assert list(new.columns) == list(ref.columns), ref_csv.name
    # Compare column by column so a failure names the column.
    for col in ref.columns:
        a, b = new[col].to_numpy(), ref[col].to_numpy()
        # Float columns: exact equality, NaN in the same places counts as
        # equal.
        if a.dtype.kind == "f":
            assert np.array_equal(
                a, b, equal_nan=True
            ), f"{ref_csv.name}:{col}"
        else:
            assert (a == b).all(), f"{ref_csv.name}:{col}"


def test_prebaseline_identical(rebuilt):
    """Every reference prebaseline CSV is reproduced exactly."""
    refs = sorted(REF_PRE.glob("*.csv"))
    assert refs, "no reference prebaseline products found"
    # Each reference file must have a byte-for-byte equal rebuilt twin.
    for ref in refs:
        _assert_identical(rebuilt.pre_dir / ref.name, ref)


def test_postbaseline_identical(rebuilt):
    """Every reference postbaseline CSV (incl. QA table) is reproduced."""
    refs = sorted(REF_POST.glob("*.csv"))
    assert refs, "no reference postbaseline products found"
    # Same for the postbaseline products, QA table included.
    for ref in refs:
        _assert_identical(rebuilt.post_dir / ref.name, ref)


def test_one_session_calibrates_end_to_end(agbt19a484_cfg, tmp_path_factory):
    """Spot-check stage 1 runs (not part of the identical-products gate)."""
    from dataclasses import replace
    from ohreduce import calibrate

    # Redirect output to a temp tree so the gate's cache is untouched.
    cfg = replace(
        agbt19a484_cfg, reduced_dir=tmp_path_factory.mktemp("stage1")
    )
    calibrate.reduce_session(
        cfg, cfg.raw_dirs[3], verbose=False
    )  # session 04 (smallest, 3 scans)
    assert any(cfg.cache_dir.glob("s04_*_if1_pl0.pkl"))
