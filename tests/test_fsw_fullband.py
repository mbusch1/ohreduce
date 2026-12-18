"""Whole-band baseline fits that protect both OH main lines and their
frequency-switch fold ghosts (opt-in, per window).

In-band frequency switching with throw D leaves, after the fold, each line
at its position plus two negative images (about half amplitude) at +-D.
For the AGBT19A_484 1666 IF (4 MHz throw) these are six separate regions:
1665, 1667 and four ghosts.  Window keys under test:

  "fsw_throw_hz"     the throw [Hz]
  "protect_ghosts"   protect every line's range at +-throw as well
  "fit_band"         fit the baseline over the whole band minus its edges
  "edge_trim_hz"     edge width dropped on each side (default: the throw)
  "baseline_order"   polynomial order for this window
"""

import numpy as np
import pandas as pd
import pytest

from ohreduce import products
from ohreduce.baseline import finalize, stage2_channel_mask
from ohreduce.calibrate import _line_protect_mask
from tests.test_config import make_cfg
from tests.test_review_baseline_products import _AxisSpec

C_KMS = 299792.458
F1665, F1667 = 1.66540184e9, 1.66735903e9
THROW = 4.0e6
PROTECT = (-130.0, 25.0)
DV1667 = C_KMS * THROW / F1667  # ~719 km/s on the 1667 axis
DV1665 = C_KMS * THROW / F1665


def oh_window(**keys):
    w = {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]}
    w.update(keys)
    return w


def oh_cfg(tmp_path, **keys):
    return make_cfg(
        tmp_path,
        windows={"IF12_OH": oh_window(**keys)},
        restfreqs={"OH1665": F1665, "OH1667": F1667},
    )


def on_1667_axis(v_1665):
    """Velocity on the 1667 axis of gas at radio velocity v on the 1665
    axis."""
    return C_KMS * (1 - F1665 / F1667 * (1 - v_1665 / C_KMS))


# -- config ------------------------------------------------------------------


def test_protect_ranges_add_both_ghosts_of_every_line(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, protect_ghosts=True)
    got = cfg.protect_ranges("IF12_OH", "OH1667")
    lo65, hi65 = on_1667_axis(PROTECT[0]), on_1667_axis(PROTECT[1])
    want = [
        (lo65, hi65),
        PROTECT,
        (lo65 - DV1667, hi65 - DV1667),
        (PROTECT[0] - DV1667, PROTECT[1] - DV1667),
        (lo65 + DV1667, hi65 + DV1667),
        (PROTECT[0] + DV1667, PROTECT[1] + DV1667),
    ]
    assert len(got) == 6
    assert np.allclose(np.array(got), np.array(want), atol=1e-6)


def test_line_protect_list_is_in_each_lines_own_frame(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, protect_ghosts=True)
    rests, ranges = cfg.line_protect_list("IF12_OH")
    assert rests == [F1665, F1667] * 3
    assert np.allclose(ranges[2], (PROTECT[0] - DV1665, PROTECT[1] - DV1665))
    assert np.allclose(ranges[5], (PROTECT[0] + DV1667, PROTECT[1] + DV1667))
    # Without the new keys: one range per line, exactly as before.
    plain = oh_cfg(tmp_path)
    assert plain.line_protect_list("IF12_OH") == (
        [F1665, F1667],
        [PROTECT, PROTECT],
    )
    assert plain.protect_ranges("IF12_OH", "OH1667") == PROTECT


def test_fit_band_edges_in_velocity(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, fit_band=True)
    f = np.linspace(1656.0e6, 1673.0e6, 101)
    lo, hi = cfg.fit_band_kms("IF12_OH", "OH1667", f)
    # Edges trimmed by the throw: sky 1660 .. 1669 MHz on the 1667 axis.
    assert lo == pytest.approx(C_KMS * (1 - 1669.0e6 / F1667))
    assert hi == pytest.approx(C_KMS * (1 - 1660.0e6 / F1667))
    # Explicit, asymmetric trim: (low-frequency edge, high-frequency edge).
    cfg2 = oh_cfg(tmp_path, fit_band=True, edge_trim_hz=(4.0e6, 1.0e6))
    lo, hi = cfg2.fit_band_kms("IF12_OH", "OH1667", f)
    assert lo == pytest.approx(C_KMS * (1 - 1672.0e6 / F1667))
    assert hi == pytest.approx(C_KMS * (1 - 1660.0e6 / F1667))
    # No fit_band: None (fit over analysis_kms as before).
    assert oh_cfg(tmp_path).fit_band_kms("IF12_OH", "OH1667", f) is None


@pytest.mark.parametrize(
    "keys, msg",
    [
        (dict(protect_ghosts=True), "fsw_throw_hz"),
        (dict(fit_band=True), "edge_trim_hz"),
        (dict(fsw_throw_hz=-1.0), "fsw_throw_hz"),
        (dict(fit_band=True, edge_trim_hz=(1e6, -1.0)), "edge_trim_hz"),
        (dict(baseline_order=-1), "baseline_order"),
        (dict(baseline_order=2.5), "baseline_order"),
    ],
)
def test_bad_window_keys_are_rejected(tmp_path, keys, msg):
    with pytest.raises(ValueError, match=msg):
        oh_cfg(tmp_path, **keys)


# -- synthetic folded 1666 band -----------------------------------------------


def _band(seed=0):
    """Folded-band Stokes I on the 1667 axis: a bandpass curve that only a
    whole-band fit can pin down, 1667 and 1665 lines (wide wings), their
    negative ghosts at half amplitude, and garbage in the outer edges."""
    f = np.linspace(1673.0e6, 1656.0e6, 12001)  # descending, Hz
    v = C_KMS * (1 - f / F1667)
    x = (f - 1664.5e6) / 8.5e6
    bp = 0.10 + 0.05 * x - 0.08 * x**2 + 0.03 * x**3 + 0.02 * x**4

    def g(v0, a, s=20.0):
        return a * np.exp(-0.5 * ((v - v0) / s) ** 2)

    lines = g(-40.0, 0.12) + g(on_1667_axis(-40.0), 0.065)
    ghosts = sum(
        g(c, -0.5 * a)
        for c0, a in ((-40.0, 0.12), (on_1667_axis(-40.0), 0.065))
        for c in (c0 - DV1667, c0 + DV1667)
    )
    y = (
        bp
        + lines
        + ghosts
        + np.random.default_rng(seed).normal(0, 0.002, v.size)
    )
    edge = (f < 1660.0e6) | (f > 1669.0e6)
    y[edge] += 5.0 * np.sin(v[edge] / 7.0)  # unusable edges
    return f, v, y, bp, lines


def test_finalize_fits_the_whole_band_and_crops_the_product(tmp_path):
    cfg = oh_cfg(
        tmp_path, fsw_throw_hz=THROW, protect_ghosts=True, fit_band=True
    )
    f, v, y, bp, lines = _band()
    fit = cfg.fit_band_kms("IF12_OH", "OH1667", f)
    res = finalize(
        cfg,
        v,
        y,
        order=4,
        fit_kms=fit,
        protect_kms=cfg.protect_ranges("IF12_OH", "OH1667"),
    )
    # Products keep the analysis span.
    assert (
        res["v"].min() >= cfg.analysis_kms[0]
        and res["v"].max() <= cfg.analysis_kms[1]
    )
    # The baseline is the bandpass: line and ghosts never pulled it.
    srt = np.argsort(v)
    want = np.interp(res["v"], v[srt], bp[srt])
    assert np.max(np.abs(res["baseline"] - want)) < 0.003
    # The 1667 line survives at full strength (no RFI flag on it).
    core = np.abs(res["v"] + 40.0) < 5.0
    assert np.nanmedian(res["yclean"][core]) == pytest.approx(0.12, abs=0.006)
    assert res["rms_native"] == pytest.approx(0.002, rel=0.15)


def test_finalize_rejects_a_fit_span_short_of_the_products(tmp_path):
    cfg = oh_cfg(tmp_path)
    v = np.linspace(-300, 300, 601)
    with pytest.raises(ValueError, match="fit_kms"):
        finalize(cfg, v, np.zeros_like(v), fit_kms=(-200.0, 300.0))


def test_finalize_without_fit_kms_is_unchanged(tmp_path):
    cfg = oh_cfg(tmp_path)
    v = np.linspace(-300, 200, 2001)
    y = 0.01 * (v / 300) ** 2 + np.random.default_rng(1).normal(
        0, 0.01, v.size
    )
    a = finalize(cfg, v, y)
    b = finalize(cfg, v, y, fit_kms=None)
    for k in ("v", "ysub", "baseline", "mask"):
        assert np.array_equal(a[k], b[k])


def test_postbaseline_all_uses_window_fit_band_and_order(tmp_path):
    cfg = oh_cfg(
        tmp_path,
        fsw_throw_hz=THROW,
        protect_ghosts=True,
        fit_band=True,
        baseline_order=4,
    )
    f, v, y, bp, lines = _band(seed=2)
    cfg.pre_dir.mkdir(parents=True)
    pd.DataFrame({"velocity_kms": v, "Ta_K": y, "freq_Hz": f}).to_csv(
        cfg.pre_dir / "p1_OH1667_II.csv", index=False
    )
    seen = {}
    real = products.baseline.finalize

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    import ohreduce.baseline as bl

    try:
        bl.finalize = spy
        products.postbaseline_all(cfg, verbose=False)
    finally:
        bl.finalize = real
    # The window's order and whole-band span reached the fit.
    assert seen["order"] == 4
    assert seen["fit_kms"] == pytest.approx(
        cfg.fit_band_kms("IF12_OH", "OH1667", f)
    )
    out = products.post_table(cfg, "p1", "OH1667", kms1=False)
    srt = np.argsort(v)
    want = np.interp(out.velocity_kms, v[srt], bp[srt])
    assert np.max(np.abs(out.baseline_K - want)) < 0.003


def test_postbaseline_all_fit_band_needs_freq_column(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, fit_band=True)
    cfg.pre_dir.mkdir(parents=True)
    v = np.linspace(-300, 200, 501)
    pd.DataFrame({"velocity_kms": v, "Ta_K": 0 * v}).to_csv(
        cfg.pre_dir / "p1_OH1667_II.csv", index=False
    )
    with pytest.raises(ValueError, match="freq_Hz"):
        products.postbaseline_all(cfg, verbose=False)


# -- stage-2 mask and staged-flagging protection
# --------------------------------


def test_save_prebaseline_protects_the_ghosts(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, protect_ghosts=True)
    v = np.linspace(1000, -1000, 20001)
    spec = _AxisSpec(v, np.random.default_rng(3).normal(0, 0.01, v.size))
    products.save_prebaseline(
        cfg,
        dict(name="p1", window="IF12_OH", per_pol={0: spec}, stokes_i=spec),
    )
    df = pd.read_csv(cfg.pre_dir / "p1_OH1667_II.csv")
    vv, prot = df.velocity_kms.to_numpy(), df.protected.to_numpy().astype(bool)
    for c in (-50.0 - DV1667, -50.0 + DV1667, on_1667_axis(-50.0) - DV1667):
        assert prot[np.abs(vv - c) < 1.0].all(), c
    assert not prot[np.abs(vv - 400.0) < 1.0].any()


def test_staged_line_protect_mask_covers_the_ghosts(tmp_path):
    cfg = oh_cfg(tmp_path, fsw_throw_hz=THROW, protect_ghosts=True)
    f = np.linspace(1656.0e6, 1673.0e6, 17001)
    m = _line_protect_mask(cfg, f, 1)
    v67 = C_KMS * (F1667 - f) / F1667
    assert m[np.abs(v67 - (-50.0 + DV1667)) < 1.0].all()
    assert m[np.abs(v67 - (-50.0 - DV1667)) < 1.0].all()
    plain = _line_protect_mask(oh_cfg(tmp_path), f, 1)
    assert not plain[np.abs(v67 - (-50.0 + DV1667)) < 1.0].any()
