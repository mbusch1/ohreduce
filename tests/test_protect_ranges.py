"""Per-line protect ranges (RRL windows: C, He and H lines in one IF).

A window may carry ``"protect_kms": {line: (lo, hi)}``, each range in that
line's own LSRK radio-velocity frame; lines it does not name use
``cfg.protect_kms``.  On any one line's velocity axis this becomes a LIST of
(lo, hi) ranges (``cfg.protect_ranges``), which every protect-aware function
of baseline.py accepts in place of the single tuple.  Windows without the key
keep the single ``cfg.protect_kms`` tuple, so existing products are unchanged.
"""
import copy
import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import SpectralCoord

from ohreduce import rrl
from ohreduce.baseline import (finalize, flag_rfi_velocity, offline_rms,
                               protect_mask, robust_baseline,
                               stage2_channel_mask, window_channel_index)
from ohreduce.calibrate import _protect_mask_topo
from tests.test_config import make_cfg

C_KMS = 299792.458
RF = rrl.rrl_restfreqs([156])           # H156a, He156a, C156a
LINES = ["H156a", "He156a", "C156a"]     # C last: the velocity reference
RRL_PROTECT = {"C156a": (-130.0, 25.0), "He156a": (-130.0, 25.0),
               "H156a": (-150.0, 40.0)}


def rrl_cfg(tmp_path, protect=RRL_PROTECT, **over):
    """One IF6 RRL window with per-line protect ranges."""
    win = {"ifnums": [6], "lines": list(LINES)}
    if protect is not None:
        win["protect_kms"] = dict(protect)
    kw = dict(windows={"IF6_C156": win}, restfreqs=dict(RF),
              protect_kms=(-130.0, 25.0), analysis_kms=(-400.0, 400.0))
    kw.update(over)
    return make_cfg(tmp_path, **kw)


def gauss(v, amp, v0, fwhm):
    s = fwhm / 2.3548
    return amp * np.exp(-0.5 * ((v - v0) / s) ** 2)


# -- baseline.protect_mask: one tuple or a list of ranges ----------------

def test_protect_mask_single_tuple_is_inclusive_window():
    v = np.array([-131.0, -130.0, 0.0, 25.0, 26.0])
    assert protect_mask(v, (-130.0, 25.0)).tolist() == [False, True, True, True, False]


def test_protect_mask_list_is_union_of_ranges():
    v = np.array([-50.0, 0.0, 50.0, 100.0, 200.0])
    m = protect_mask(v, [(-10.0, 10.0), (90.0, 110.0)])
    assert m.tolist() == [False, True, False, True, False]


def test_window_channel_index_accepts_list():
    v = np.linspace(-200, 200, 401)
    idx = window_channel_index(v, [(-10.0, 10.0), (90.0, 110.0)])
    assert np.array_equal(idx, np.flatnonzero(protect_mask(v, [(-10, 10), (90, 110)])))


def test_offline_rms_excludes_every_range():
    v = np.linspace(-300, 300, 6001)
    y = np.random.default_rng(1).normal(0, 0.01, v.size)
    y += gauss(v, 1.0, 150.0, 25.0)             # bright H-like line
    rms_one = offline_rms(v, y, (-130.0, 25.0))
    rms_two = offline_rms(v, y, [(-130.0, 25.0), (100.0, 200.0)])
    assert rms_one > 1.15 * rms_two             # line leaks into the off-line rms
    assert rms_two == pytest.approx(0.01, rel=0.05)


def test_robust_baseline_ignores_line_in_second_range():
    v = np.linspace(-400, 400, 4001)
    y = 0.05 + 1e-4 * v + gauss(v, 0.5, 150.0, 25.0)
    base = robust_baseline(v, y, 3, [(-130.0, 25.0), (100.0, 200.0)], (-400, 400))
    assert np.max(np.abs(base - (0.05 + 1e-4 * v))) < 1e-3


def test_flag_rfi_velocity_never_flags_inside_second_range():
    v = np.linspace(-400, 400, 4001)
    y = np.random.default_rng(2).normal(0, 0.01, v.size)
    spike = np.abs(v - 150.0) < 0.3
    y[spike] = 0.5                               # narrow spike at +150
    m_one = flag_rfi_velocity(v, y, (-130.0, 25.0), rms=0.01)
    m_two = flag_rfi_velocity(v, y, [(-130.0, 25.0), (100.0, 200.0)], rms=0.01)
    assert m_one[spike].all()
    assert not m_two[protect_mask(v, (100.0, 200.0))].any()


# -- ProjectConfig ---------------------------------------------------------

def test_protect_ranges_without_key_is_the_cfg_tuple(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg.protect_ranges("IF0") is cfg.protect_kms
    assert cfg.protect_ranges("IF0", "OH1667") is cfg.protect_kms
    assert cfg.line_protect_kms("IF0", "OH1667") == cfg.protect_kms


def test_protect_ranges_translates_each_line_onto_the_axis(tmp_path):
    cfg = rrl_cfg(tmp_path)
    rng = cfg.protect_ranges("IF6_C156")              # default: reference line C
    assert len(rng) == 3
    dh = rrl.velocity_offset_kms("H", ref="C")
    dhe = rrl.velocity_offset_kms("He", ref="C")
    dch = rrl.velocity_offset_kms("C", ref="H")
    # Exact mapping v_C = c (1 - f_X (1 - v/c) / f_C), within 0.1 km/s of
    # range + offset for |v| <= 150 km/s.
    got = dict(zip(LINES, rng))
    assert got["C156a"] == pytest.approx((-130.0, 25.0), abs=1e-9)
    assert got["He156a"] == pytest.approx((-130.0 + dhe, 25.0 + dhe), abs=0.1)
    assert got["H156a"] == pytest.approx((-150.0 + dh, 40.0 + dh), abs=0.1)
    # On the H axis, H keeps its own range and C sits ~150 km/s lower.
    onh = dict(zip(LINES, cfg.protect_ranges("IF6_C156", "H156a")))
    assert onh["H156a"] == pytest.approx((-150.0, 40.0), abs=1e-9)
    assert onh["C156a"] == pytest.approx((-130.0 + dch, 25.0 + dch), abs=0.1)


def test_line_protect_falls_back_to_cfg_protect(tmp_path):
    cfg = rrl_cfg(tmp_path, protect={"H156a": (-150.0, 40.0)})
    assert cfg.line_protect_kms("IF6_C156", "C156a") == (-130.0, 25.0)
    assert cfg.line_protect_kms("IF6_C156", "H156a") == (-150.0, 40.0)


def test_window_of_ifnum(tmp_path):
    cfg = rrl_cfg(tmp_path)
    assert cfg.window_of(6) == "IF6_C156"
    with pytest.raises(KeyError):
        cfg.window_of(3)


def test_protect_key_must_name_a_line_of_the_window(tmp_path):
    with pytest.raises(ValueError, match="OH1667"):
        rrl_cfg(tmp_path, protect={"OH1667": (-10.0, 10.0)})


def test_per_line_protect_must_lie_inside_analysis(tmp_path):
    with pytest.raises(ValueError, match="H156a"):
        rrl_cfg(tmp_path, protect={"H156a": (-500.0, 40.0)})


# -- callers ----------------------------------------------------------------

def test_finalize_protect_override_keeps_h_line(tmp_path):
    """On the C axis an H line at +150 km/s survives only with the RRL ranges."""
    cfg = rrl_cfg(tmp_path)
    v = np.linspace(400, -400, 8001)
    y = (np.random.default_rng(3).normal(0, 0.005, v.size)
         + 0.02 + 2e-5 * v + gauss(v, 0.1, 150.0, 25.0))
    res = finalize(cfg, v, y, protect_kms=cfg.protect_ranges("IF6_C156"))
    peak = np.nanmax(res["yclean"][np.abs(res["v"] - 150.0) < 3])
    assert peak == pytest.approx(0.1, abs=0.015)
    assert res["rms_native"] == pytest.approx(0.005, rel=0.05)
    true_base = 0.02 + 2e-5 * res["v"]
    assert np.max(np.abs(res["baseline"] - true_base)) < 0.002
    res0 = finalize(cfg, v, y)                   # default: cfg.protect_kms only
    assert res0["rms_native"] > 1.07 * res["rms_native"]   # H wings in the rms


class _AxisSpec:
    """Fake combined Spectrum on the C156a LSRK radio axis."""

    def __init__(self, v_kms, y, rest=RF["C156a"]):
        f = rest * (1.0 - np.asarray(v_kms) / C_KMS)
        self.spectral_axis = SpectralCoord(f * u.Hz, doppler_rest=rest * u.Hz,
                                           doppler_convention="radio")
        self.flux = np.asarray(y, float) * u.K

    def _copy(self):
        """dysh-like deep copy (products.save_prebaseline re-labels one)."""
        out = copy.copy(self)
        out.spectral_axis = self.spectral_axis.copy()
        return out

    @property
    def rest_value(self):
        """dysh-like rest frequency: the axis's doppler_rest."""
        return self.spectral_axis.doppler_rest

    @rest_value.setter
    def rest_value(self, value):
        self.spectral_axis = SpectralCoord(
            self.spectral_axis.to(u.Hz), doppler_rest=value,
            doppler_convention=self.spectral_axis.doppler_convention)


def test_stage2_channel_mask_uses_per_line_ranges():
    v = np.linspace(400, -400, 4001)
    y = np.random.default_rng(4).normal(0, 0.01, v.size)
    cfg_ns = type("C", (), {"protect_kms": (-130.0, 25.0)})()
    rests = [RF[l] for l in LINES]
    _, _, prot_default = stage2_channel_mask(cfg_ns, _AxisSpec(v, y), rests)
    wide_h = [(-150.0, 40.0), (-130.0, 25.0), (-130.0, 25.0)]
    _, _, prot = stage2_channel_mask(cfg_ns, _AxisSpec(v, y), rests,
                                     line_protect=wide_h)
    dh = rrl.velocity_offset_kms("H", ref="C")
    extra = (v > 25.0 + dh + 0.5) & (v < 40.0 + dh - 0.5)
    assert not prot_default[extra].any() and prot[extra].all()


class _FakeAxisSpec:
    def __init__(self, f):
        self._f = np.asarray(f, float)

    def with_frame(self, frame):
        out = _FakeAxisSpec(self._f)
        out.spectral_axis = self._f * u.Hz
        return out


def test_protect_mask_topo_uses_per_line_ranges(tmp_path):
    cfg = rrl_cfg(tmp_path)
    f = np.linspace(1.7140e9, 1.7180e9, 40001)
    m = _protect_mask_topo(cfg, _FakeAxisSpec(f), 6)
    vh = C_KMS * (RF["H156a"] - f) / RF["H156a"]
    assert m[(vh > 30.0) & (vh < 39.0)].all()            # widened H range
    assert not m[(vh > 41.0) & (vh < 45.0)].any()        # past every range


# -- products ---------------------------------------------------------------

def test_postbaseline_all_uses_per_line_ranges(tmp_path):
    """A narrow H-axis feature at +150 km/s on the C axis is RFI by default
    but protected (never flagged) under the window's per-line ranges."""
    import pandas as pd
    from ohreduce import products
    v = np.linspace(400, -400, 4001)
    y = np.random.default_rng(5).normal(0, 0.01, v.size)
    spike = np.abs(v - 150.0) < 0.3
    y[spike] = 0.5
    flagged = {}
    for key, protect in (("rrl", RRL_PROTECT), ("default", None)):
        (tmp_path / key).mkdir()
        cfg = rrl_cfg(tmp_path / key, protect=protect)
        cfg.pre_dir.mkdir(parents=True)
        pd.DataFrame({"velocity_kms": v, "Ta_K": y}).to_csv(
            cfg.pre_dir / "p1_C156a_II.csv", index=False)
        products.postbaseline_all(cfg, verbose=False)
        out = pd.read_csv(cfg.post_dir / "p1_C156a_II.csv")
        at = np.abs(out["velocity_kms"] - 150.0) < 0.3
        flagged[key] = out["rfi_mask"][at].to_numpy()
    assert flagged["default"].all()
    assert not flagged["rrl"].any()


def test_save_prebaseline_protected_column_uses_per_line_ranges(tmp_path):
    import pandas as pd
    from ohreduce import products

    class _Spec(_AxisSpec):
        def write(self, path, overwrite=True):
            pass

    cfg = rrl_cfg(tmp_path)
    v = np.linspace(400, -400, 4001)
    spec = _Spec(v, np.random.default_rng(6).normal(0, 0.01, v.size))
    products.save_prebaseline(cfg, dict(name="p1", window="IF6_C156",
                                        per_pol={0: spec}, stokes_i=spec))
    df = pd.read_csv(cfg.pre_dir / "p1_C156a_II.csv")
    dh = rrl.velocity_offset_kms("H", ref="C")
    vv = df["velocity_kms"].to_numpy()
    extra = (vv > 25.0 + dh + 0.5) & (vv < 40.0 + dh - 0.5)
    assert df["protected"].to_numpy()[extra].all()
