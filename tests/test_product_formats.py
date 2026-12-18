"""Stage-3 product formats: cfg.product_format = "pickle", "fits" or "csv".

The same prebaseline input, baselined three times, must give the same
spectra through every reader (read_post, post_table, load_position); pickle
and FITS write one file per position; the default is pickle; readers fall
back to another format when the configured one is absent.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from ohreduce import products
from tests.test_config import make_cfg

# CSV text keeps 16 decimal places (1e-16 K absolute) and drops the
# last bit of large values; pickle and FITS store the binary values and
# must agree exactly.
CSV_TOL = dict(rtol=1e-14, atol=2e-16)


def _same(a, b, fmt, msg=""):
    if fmt == "csv":
        np.testing.assert_allclose(a, b, err_msg=msg, **CSV_TOL)
    else:
        np.testing.assert_array_equal(a, b, err_msg=msg)


WINDOWS = {"IF12": {"ifnums": [1], "lines": ["OH1665", "OH1667"]}}
RESTFREQS = {"OH1665": 1.66540184e9, "OH1667": 1.66735903e9}
NAMES = ("p1", "M31+5")
POLS = ("XX", "YY", "II")


def _cfg(tmp_path, fmt=None):
    """Two-line config whose reduced_dir is private to ``fmt``."""
    sub = tmp_path / (fmt or "default")
    sub.mkdir(exist_ok=True)
    kw = dict(windows=WINDOWS, restfreqs=RESTFREQS)
    if fmt is not None:
        kw["product_format"] = fmt
    cfg = make_cfg(sub, **kw)
    return cfg


def _write_prebaseline(cfg):
    """Prebaseline CSVs: offset + slope + noise, a line, one RFI spike."""
    cfg.pre_dir.mkdir(parents=True, exist_ok=True)
    v = np.arange(cfg.analysis_kms[0], cfg.analysis_kms[1], 0.2)
    for k, (name, line, pol) in enumerate(
        (n, ln, p) for n in NAMES for ln in RESTFREQS for p in POLS
    ):
        rng = np.random.default_rng(k)
        y = 0.05 + 1e-4 * v + rng.normal(0, 0.003, v.size)
        y += 0.02 * np.exp(-0.5 * ((v + 60) / 4.0) ** 2)
        y[np.abs(v - 120.0) < 0.5] += 0.4  # RFI spike outside protect
        pd.DataFrame({"velocity_kms": v[::-1], "Ta_K": y[::-1]}).to_csv(
            cfg.pre_dir / f"{name}_{line}_{pol}.csv", index=False
        )


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    """{fmt: cfg} after postbaseline_all in each format."""
    tmp = tmp_path_factory.mktemp("formats")
    out = {}
    for fmt in ("pickle", "fits", "csv"):
        cfg = _cfg(tmp, fmt)
        _write_prebaseline(cfg)
        products.postbaseline_all(cfg, verbose=False)
        out[fmt] = cfg
    return out


def test_default_format_is_pickle(tmp_path):
    assert _cfg(tmp_path).product_format == "pickle"


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ValueError, match="product_format"):
        _cfg(tmp_path, "hdf5")


def test_one_file_per_position(reduced):
    """pickle/fits: one file per position plus the QA CSV; csv: 2 per
    product plus the QA CSV."""
    for fmt, suffix in (("pickle", ".pkl"), ("fits", ".fits")):
        files = sorted(p.name for p in reduced[fmt].post_dir.iterdir())
        want = sorted(
            [f"{n}{suffix}" for n in NAMES] + ["postbaseline_qa.csv"]
        )
        assert files == want, fmt
    n_csv = len(list(reduced["csv"].post_dir.glob("*.csv")))
    assert n_csv == 2 * len(NAMES) * len(RESTFREQS) * len(POLS) + 1


@pytest.mark.parametrize("kms1", [True, False])
def test_read_post_identical_across_formats(reduced, kms1):
    for name in NAMES:
        for line in RESTFREQS:
            for pol in POLS:
                got = {
                    fmt: products.read_post(cfg, name, line, pol, kms1=kms1)
                    for fmt, cfg in reduced.items()
                }
                v0, y0 = got["pickle"]
                for fmt in ("fits", "csv"):
                    v, y = got[fmt]
                    _same(v, v0, fmt, fmt)
                    _same(y, y0, fmt, fmt)


def test_post_table_columns_identical_across_formats(reduced):
    ref = products.post_table(reduced["pickle"], "p1", "OH1667", "II", False)
    assert list(ref.columns) == [
        "velocity_kms",
        "Ta_K_basesub",
        "Ta_K_clean",
        "baseline_K",
        "rfi_mask",
    ]
    for fmt in ("fits", "csv"):
        t = products.post_table(reduced[fmt], "p1", "OH1667", "II", False)
        assert list(t.columns) == list(ref.columns), fmt
        for col in ref.columns:
            _same(t[col].to_numpy(), ref[col].to_numpy(), fmt, f"{fmt} {col}")
    assert ref.rfi_mask.sum() > 0  # the spike was flagged


def test_qa_csv_identical_across_formats(reduced):
    qas = {
        f: pd.read_csv(c.post_dir / "postbaseline_qa.csv")
        for f, c in reduced.items()
    }
    for fmt in ("pickle", "fits"):
        pd.testing.assert_frame_equal(qas[fmt], qas["csv"])


def test_load_position_same_everywhere(reduced):
    pos = {f: products.load_position(c, "M31+5") for f, c in reduced.items()}
    for fmt, p in pos.items():
        assert sorted(p["spectra"]) == sorted(RESTFREQS), fmt
        assert sorted(p["spectra"]["OH1667"]) == sorted(POLS), fmt
        rec, ref = (
            p["spectra"]["OH1665"]["YY"],
            pos["pickle"]["spectra"]["OH1665"]["YY"],
        )
        for key in ("native", "kms1"):
            for col, arr in ref[key].items():
                _same(rec[key][col], arr, fmt, f"{fmt} {key} {col}")
        assert rec["rms_native_mK"] == pytest.approx(ref["rms_native_mK"])
        assert rec["n_rfi_chan"] == ref["n_rfi_chan"]
        assert p["meta"]["restfreq_hz"]["OH1667"] == RESTFREQS["OH1667"]


def test_pickle_holds_plain_numpy_and_metadata(reduced):
    cfg = reduced["pickle"]
    with open(products.post_path(cfg, "p1"), "rb") as fh:
        d = pickle.load(fh)
    meta = d["meta"]
    assert meta["name"] == "p1" and meta["project"] == cfg.project
    assert meta["format_version"] == products.FORMAT_VERSION
    assert meta["protect_kms"]["OH1667"] == [tuple(cfg.protect_kms)]
    rec = d["spectra"]["OH1667"]["II"]
    for key in ("native", "kms1"):
        for arr in rec[key].values():
            assert type(arr) is np.ndarray
    assert rec["native"]["rfi_mask"].dtype == np.int8


def test_fits_headers(reduced):
    cfg = reduced["fits"]
    with fits.open(products.post_path(cfg, "p1")) as hl:
        assert hl[0].header["OBJECT"] == "p1"
        h = hl["OH1667_II_1KMS"].header
        assert h["LINE"] == "OH1667" and h["POL"] == "II"
        assert h["RESOLUT"] == "1kms"
        assert h["RESTFREQ"] == RESTFREQS["OH1667"]
        assert hl["OH1667_II"].columns["Ta_K_clean"].unit == "K"
        assert len(hl) == 1 + 2 * len(RESTFREQS) * len(POLS)


def test_reader_falls_back_to_csv(reduced, tmp_path):
    """A pickle-configured cfg still reads products written as CSV."""
    import dataclasses

    cfg = dataclasses.replace(reduced["csv"], product_format="pickle")
    v, y = products.read_post(cfg, "p1", "OH1667")
    v0, y0 = products.read_post(reduced["csv"], "p1", "OH1667")
    np.testing.assert_array_equal(y, y0)


def test_missing_product_raises(reduced):
    with pytest.raises(FileNotFoundError, match="no stage-3 product"):
        products.read_post(reduced["pickle"], "nowhere", "OH1667")
