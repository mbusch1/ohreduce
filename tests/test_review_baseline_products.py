"""Review tests for baseline, combine, products, artifacts and dysh_compat.

Fast unit tests on synthetic numpy data (no local data tree) for behavior
that the older test files leave untested: the robust statistics, the
ridge fit, the protect-window guarantee (a broad line inside protect_kms
survives the baseline and is never flagged), smoothing/decimation,
stage-2 masking, the cache loader's pointing filter, exposure
accounting, radiometer weighting and frame-aware interpolation, the
product schemas, and the artifact catalogue.

Tests marked ``xfail(strict=True)`` document review findings (see the
review notes, IDs C-B1-B4 / C-R1-R9): they fail on the current code by
design, and will start XPASS-failing (strict) once a fix lands, which
is the cue to drop the marker.
"""
import copy
import pickle
import types

import numpy as np
import pandas as pd
import pytest
import astropy.units as u
from astropy.coordinates import SpectralCoord

from ohreduce import baseline, combine, products
from ohreduce.artifacts import (load_known_artifacts, artifact_pairs,
                                in_artifact_window, resolve_spectrum)
from ohreduce.baseline import (mad_sigma, ridge_polyfit, robust_baseline,
                               window_channel_index, flag_rfi_velocity,
                               smooth_decimate, offline_rms, finalize,
                               stage2_channel_mask)
from ohreduce.dysh_compat import frame_aware_average
from tests.test_config import make_cfg

# AGBT19A_484-like velocity ranges (km/s) and the OH 1667 rest frequency.
PROTECT = (-130.0, 25.0)
FIT = (-260.0, 160.0)
F1667 = 1.66735903e9
C_KMS = 299792.458


def gauss(v, amp, v0, fwhm):
    """Gaussian of peak ``amp`` (K) at ``v0`` with ``fwhm`` (km/s)."""
    s = fwhm / 2.3548
    return amp * np.exp(-0.5 * ((v - v0) / s) ** 2)


# ---------------------------------------------------------------------------
# Robust statistics and window helpers
# ---------------------------------------------------------------------------

def test_mad_sigma_matches_gaussian_sigma():
    """mad_sigma of N(0, 2) noise is ~2 (the 1.4826 factor is right)."""
    x = np.random.default_rng(1).normal(0.0, 2.0, 200_000)
    assert abs(float(mad_sigma(x)) - 2.0) < 0.02


def test_mad_sigma_ignores_outliers_and_nans():
    """10% huge outliers and some NaNs barely move the robust sigma."""
    # Setup: unit noise, then corrupt 10% with 1000-sigma spikes + NaNs.
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 1.0, 50_000)
    x[::10] = 1000.0
    x[5::97] = np.nan
    # Assert: within ~15% of 1 (the outliers inflate the MAD slightly).
    assert 0.95 < float(mad_sigma(x)) < 1.2


def test_mad_sigma_along_axis():
    """axis=1 gives one sigma per row, matching each row's scale."""
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(0, 1.0, 20_000), rng.normal(5, 3.0, 20_000)])
    s = mad_sigma(x, axis=1)
    assert s.shape == (2,)
    assert np.allclose(s, [1.0, 3.0], rtol=0.03)


def test_mad_sigma_all_nan_is_nan():
    """An all-NaN input gives NaN, not an exception."""
    # nanmedian of all-NaN warns; the test pins that warning and the NaN.
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        assert np.isnan(mad_sigma(np.full(10, np.nan)))


def test_window_channel_index_is_inclusive_and_order_free():
    """Both window edges are inside; descending axes work; empty is OK."""
    # Descending velocity axis, as GBT spectra usually are.
    vel = np.array([30.0, 25.0, 0.0, -130.0, -131.0])
    assert list(window_channel_index(vel, PROTECT)) == [1, 2, 3]
    assert window_channel_index(vel, (100.0, 200.0)).size == 0


# ---------------------------------------------------------------------------
# Ridge / robust polynomial baseline
# ---------------------------------------------------------------------------

def test_ridge_polyfit_lam0_matches_np_polyfit():
    """lam = 0 reproduces np.polyfit (after reversing to increasing order)."""
    rng = np.random.default_rng(4)
    x = np.linspace(-1, 1, 300)
    y = 0.3 - 0.2 * x + 0.7 * x ** 3 + rng.normal(0, 0.01, x.size)
    c = ridge_polyfit(x, y, 3, 0.0)
    assert np.allclose(c, np.polyfit(x, y, 3)[::-1], atol=1e-9)


def test_ridge_polyfit_never_penalises_the_constant():
    """Even a huge lam leaves a pure offset exactly recovered."""
    x = np.linspace(-1, 1, 100)
    c = ridge_polyfit(x, np.full(100, 7.5), 4, 1e6)
    assert np.isclose(c[0], 7.5) and np.allclose(c[1:], 0.0, atol=1e-9)


def test_ridge_polyfit_shrinks_higher_terms():
    """lam > 0 shrinks the non-constant coefficients toward zero."""
    x = np.linspace(-1, 1, 200)
    y = 1.0 + 2.0 * x
    c0 = ridge_polyfit(x, y, 1, 0.0)
    c1 = ridge_polyfit(x, y, 1, 1.0)
    assert abs(c1[1]) < abs(c0[1])


def test_broad_line_inside_protect_survives_robust_baseline():
    """A 60 km/s FWHM, 50 mK line centred inside protect_kms is not fitted
    away: the residual peak keeps >97% of the amplitude (order 3)."""
    # Setup: curved bandpass + line fully inside -130..25 km/s, no noise.
    v = np.linspace(-300, 200, 2700)
    bandpass = 0.5 + 1e-3 * v + 2e-6 * v ** 2 - 3e-9 * v ** 3
    line = gauss(v, 0.050, -52.0, 60.0)
    y = bandpass + line
    # Action.
    base = robust_baseline(v, y, 3, PROTECT, FIT)
    # Assert: the line survives at its peak, and off-window the residual
    # is just the line's own far wings (the cubic bandpass is removed).
    resid = y - base
    assert abs(resid[np.argmax(line)] - 0.050) < 0.0015
    off = (v < PROTECT[0]) & (v >= FIT[0])
    assert np.max(np.abs(resid[off] - line[off])) < 2e-4


def test_robust_baseline_clips_a_strong_spike_outside_protect():
    """A 1 K narrow spike in the fit region is clipped, not fitted."""
    # Setup: flat 0.2 K + 2 mK noise + a 1 K, 2 km/s box spike at +100.
    rng = np.random.default_rng(5)
    v = np.linspace(-260, 160, 2100)
    y = 0.2 + rng.normal(0, 0.002, v.size)
    y[np.abs(v - 100.0) < 1.0] += 1.0
    # Action + assert: the baseline stays within 1 mK of 0.2 K everywhere.
    base = robust_baseline(v, y, 3, PROTECT, FIT)
    assert np.max(np.abs(base - 0.2)) < 0.001


def test_robust_baseline_exclude_and_nan_are_ignored():
    """Excluded and NaN channels do not pull the fit; result is finite."""
    v = np.linspace(-260, 160, 2100)
    y = 0.1 + 0.0 * v
    y[100:120] = np.nan
    y[200:210] = 50.0                      # garbage, but excluded
    excl = np.zeros(v.size, bool)
    excl[200:210] = True
    base = robust_baseline(v, y, 2, PROTECT, FIT, exclude=excl)
    assert np.all(np.isfinite(base))
    assert np.allclose(base, 0.1, atol=1e-9)


def test_robust_baseline_too_few_points_returns_zeros():
    """Review C-R2: < order+5 usable channels -> an all-zero baseline,
    silently (pins current behavior so a change is noticed)."""
    # Setup: only 6 finite off-window channels, offset 5 K.
    v = np.linspace(-260, 160, 421)
    y = np.full(v.size, 5.0)
    y[v > -255] = np.nan
    # Assert: no baseline at all, so the 5 K offset would survive.
    assert np.all(robust_baseline(v, y, 3, PROTECT, FIT) == 0.0)


# ---------------------------------------------------------------------------
# RFI flagging, smoothing, rms, finalize
# ---------------------------------------------------------------------------

def _flat_noise(seed=6, n=2101):
    """0.2 km/s channels over FIT with 2 mK white noise."""
    v = np.linspace(FIT[0], FIT[1], n)
    return v, np.random.default_rng(seed).normal(0, 0.002, n)


def test_flagger_never_touches_a_broad_line_in_protect():
    """A strong broad line inside the window gets no flags at all."""
    v, y = _flat_noise()
    y = y + gauss(v, 0.2, -50.0, 40.0)     # 100 sigma, broad
    mask = flag_rfi_velocity(v, y, PROTECT)
    assert not mask[(v >= PROTECT[0]) & (v <= PROTECT[1])].any()


def test_flagger_flags_and_grows_a_narrow_spike_outside_protect():
    """A one-channel 50 mK spike outside protect is flagged, +-3 grown."""
    v, y = _flat_noise()
    k = int(np.argmin(np.abs(v - 100.0)))
    y[k] += 0.05
    mask = flag_rfi_velocity(v, y, PROTECT)
    # Assert: the spike and its 3-channel grow are flagged.
    assert mask[k - 3:k + 4].all()
    # ... and the far side of the band is clean.
    assert not mask[v < -200].any()


def test_smooth_decimate_grid_constant_and_noise():
    """Output grid spacing is target_kms, a constant is preserved, and the
    rms of white noise drops roughly as sqrt(kernel width)."""
    # Setup: 0.185 km/s channels, constant 1 K + unit-ish noise.
    rng = np.random.default_rng(7)
    v = np.arange(-100, 100, 0.185)
    g, yc = smooth_decimate(v, np.ones(v.size), 1.0)
    assert np.allclose(np.diff(g), 1.0)
    assert np.allclose(yc, 1.0)
    # Noise: FWHM 1 km/s ~ 5.4 channels -> rms down by ~sqrt(2 sqrt(pi)
    # sigma_chan) ~ 2.6x.
    _, yn = smooth_decimate(v, rng.normal(0, 1.0, v.size), 1.0)
    assert 0.3 < np.std(yn) < 0.5


def test_smooth_decimate_propagates_a_wide_nan_gap():
    """A 5 km/s NaN gap gives NaN output there; isolated NaNs are filled."""
    v = np.arange(-50, 50, 0.2)
    y = np.ones(v.size)
    y[(v > -2.5) & (v < 2.5)] = np.nan      # wide gap
    y[np.argmin(np.abs(v - 30.0))] = np.nan  # single masked channel
    g, yg = smooth_decimate(v, y, 1.0)
    assert np.isnan(yg[np.argmin(np.abs(g - 0.0))])
    assert np.isclose(yg[np.argmin(np.abs(g - 30.0))], 1.0)


def test_smooth_decimate_accepts_descending_axis():
    """A descending input axis gives the same result as ascending."""
    v = np.arange(-20, 20, 0.2)
    y = np.sin(v / 3.0)
    g1, y1 = smooth_decimate(v, y)
    g2, y2 = smooth_decimate(v[::-1], y[::-1])
    assert np.allclose(g1, g2) and np.allclose(y1, y2, equal_nan=True)


def test_offline_rms_excludes_the_window_and_falls_back():
    """rms ignores a strong line inside protect; with < 5 off-window
    channels it falls back to all channels."""
    v, y = _flat_noise()
    y = y + gauss(v, 1.0, -50.0, 60.0)
    assert abs(offline_rms(v, y, PROTECT) - 0.002) < 0.0003
    # Fallback: every channel inside the window.
    vin = np.linspace(-100, 0, 50)
    assert np.isfinite(offline_rms(vin, np.arange(50.0), PROTECT))


def test_finalize_keeps_broad_line_and_returns_sorted_cropped(tmp_path):
    """End-to-end: a broad 30 mK line in protect survives finalize; arrays
    are ascending and cropped to analysis_kms; the 1 km/s product exists."""
    # Setup: descending axis (as in prebaseline CSVs) beyond analysis_kms.
    cfg = make_cfg(tmp_path)
    rng = np.random.default_rng(8)
    v = np.arange(300.0, -350.0, -0.2)
    y = (0.3 + 2e-4 * v + gauss(v, 0.030, -60.0, 50.0)
         + rng.normal(0, 0.002, v.size))
    # Action.
    res = finalize(cfg, v, y)
    # Assert: ordering/cropping contract.
    assert np.all(np.diff(res["v"]) > 0)
    assert res["v"][0] >= FIT[0] and res["v"][-1] <= FIT[1]
    # Assert: the line keeps its amplitude in the 1 km/s product.
    k = int(np.argmin(np.abs(res["v1"] + 60.0)))
    assert abs(res["y1"][k] - 0.030) < 0.004
    assert res["n_flagged"] == int(res["mask"].sum())


# ---------------------------------------------------------------------------
# Stage-2 mask on a combined spectrum (fake dysh Spectrum)
# ---------------------------------------------------------------------------

class _AxisSpec:
    """Fake combined Spectrum: LSRK radio SpectralCoord axis, flux in K,
    and a write() that fails (to exercise the FITS-failure path)."""

    def __init__(self, v_kms, y):
        """Build the frequency axis from ``v_kms`` for OH 1667 (radio)."""
        f = F1667 * (1.0 - np.asarray(v_kms) / C_KMS)
        self.spectral_axis = SpectralCoord(f * u.Hz, doppler_rest=F1667 * u.Hz,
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

    def write(self, path, overwrite=True):
        """Always fail, like a broken FITS writer."""
        raise OSError("disk full (simulated)")


def _stage2_case():
    """Descending-velocity spectrum with three narrow features: -20 sigma
    dips at -80 (inside protect) and +150 km/s, and a +20 sigma spike at
    +120 km/s."""
    v = np.linspace(200, -300, 2701)
    y = np.random.default_rng(9).normal(0, 0.01, v.size)
    inside = np.abs(v + 80.0) < 0.3
    neg_out = np.abs(v - 150.0) < 0.3
    pos_out = np.abs(v - 120.0) < 0.3
    y[inside] -= 0.2
    y[neg_out] -= 0.2
    y[pos_out] += 0.2
    return v, y, inside, neg_out, pos_out


def test_stage2_flags_outside_and_protects_inside():
    """Stage 2 flags narrow features outside the window and nothing inside
    it (negatives included; see review C-N1/C-R6)."""
    v, y, inside, neg_out, pos_out = _stage2_case()
    cfg = make_cfg_ns()
    ym, mask, prot = stage2_channel_mask(cfg, _AxisSpec(v, y), [F1667])
    # Assert: protected == the window, as computed from the velocity axis
    # (channels within 0.01 km/s of an edge are skipped: the Hz -> km/s
    # round trip can move an exact-edge channel by a rounding error).
    edge = (np.abs(v - PROTECT[0]) < 0.01) | (np.abs(v - PROTECT[1]) < 0.01)
    want = (v >= PROTECT[0]) & (v <= PROTECT[1])
    assert np.array_equal(prot[~edge], want[~edge])
    assert mask[neg_out].all() and mask[pos_out].all()
    assert not mask[prot].any()
    # Assert: the masked copy is NaN exactly where flagged.
    assert np.array_equal(np.isnan(ym), mask)


def make_cfg_ns():
    """Minimal cfg stand-in for stage2_channel_mask (only protect_kms)."""
    return types.SimpleNamespace(protect_kms=PROTECT)


def test_save_prebaseline_schema_and_swallowed_fits_failure(tmp_path, capsys):
    """CSV schema of the prebaseline product; a failing FITS write is only
    printed (review C-R5) and the base name is still reported as written."""
    # Setup: one pol + Stokes I, both the same fake spectrum.
    cfg = make_cfg(tmp_path)
    v, y, *_ = _stage2_case()
    spec = _AxisSpec(v, y)
    result = dict(name="p1", window="IF0", per_pol={0: spec}, stokes_i=spec)
    # Action.
    written = products.save_prebaseline(cfg, result)
    # Assert: both products listed, CSV columns in the documented order.
    assert written == ["p1_OH1667_YY", "p1_OH1667_II"]
    df = pd.read_csv(cfg.pre_dir / "p1_OH1667_II.csv")
    assert list(df.columns) == ["velocity_kms", "Ta_K", "freq_Hz",
                                "Ta_K_rfi_masked", "rfi_mask", "protected"]
    assert np.allclose(df.velocity_kms, v, atol=1e-6)
    # Assert: no FITS file, only a printed warning.
    assert not (cfg.pre_dir / "p1_OH1667_II.fits").exists()
    assert "FITS write failed" in capsys.readouterr().out


def test_read_post_falls_back_to_basesub(tmp_path):
    """read_post returns Ta_K_clean when present, else Ta_K_basesub."""
    cfg = make_cfg(tmp_path)
    cfg.post_dir.mkdir(parents=True)
    pd.DataFrame({"velocity_kms": [1.0, 2.0], "Ta_K_basesub": [3.0, 4.0]}
                 ).to_csv(cfg.post_dir / "p1_OH1667_II.csv", index=False)
    v, t = products.read_post(cfg, "p1", "OH1667", kms1=False)
    assert list(v) == [1.0, 2.0] and list(t) == [3.0, 4.0]


def test_postbaseline_qa_schema(tmp_path):
    """postbaseline_qa.csv has the documented columns and name split."""
    # Setup: a single flat prebaseline CSV for a position with a '+' name.
    cfg = make_cfg(tmp_path)
    cfg.pre_dir.mkdir(parents=True)
    v = np.arange(-260.0, 160.0, 0.2)
    y = np.random.default_rng(10).normal(0, 0.003, v.size)
    pd.DataFrame({"velocity_kms": v, "Ta_K": y}).to_csv(
        cfg.pre_dir / "108+1_OH1667_XX.csv", index=False)
    # Action + assert.
    products.postbaseline_all(cfg, verbose=False)
    qa = pd.read_csv(cfg.post_dir / "postbaseline_qa.csv")
    assert list(qa.columns) == ["name", "line", "pol", "rms_native_mK",
                                "rms_1kms_mK", "n_rfi_chan"]
    assert (qa.name[0], qa.line[0], qa.pol[0]) == ("108+1", "OH1667", "XX")
    assert abs(qa.rms_native_mK[0] - 3.0) < 0.3


# ---------------------------------------------------------------------------
# combine: cache loading and exposure accounting (fake payloads)
# ---------------------------------------------------------------------------

def _write_payload(cache, session, name, ifnum, plnum, ra, dec,
                   exposure=3600.0):
    """Pickle a minimal payload dict with a meta-only fake spectrum."""
    spec = types.SimpleNamespace(meta={"CRVAL2": ra, "CRVAL3": dec})
    pay = dict(spec=spec, session=session, exposure=exposure, n_int=10,
               n_flagged=1)
    # File name follows the cache convention load_cache globs for.
    with open(cache / f"{session}_{name}_if{ifnum}_pl{plnum}.pkl", "wb") as f:
        pickle.dump(pay, f)


@pytest.fixture
def cache_cfg(tmp_path):
    """A cfg stand-in whose cache_dir exists and is empty."""
    cache = tmp_path / "cache"
    cache.mkdir()
    return types.SimpleNamespace(cache_dir=cache)


def test_load_cache_filters_ifnums_and_pol(cache_cfg):
    """Only the requested IFs and pol of the requested position load."""
    d = cache_cfg.cache_dir
    _write_payload(d, "s01", "P", 0, 0, 300.0, 40.0)
    _write_payload(d, "s01", "P", 3, 0, 300.0, 40.0)   # other window
    _write_payload(d, "s01", "P", 0, 1, 300.0, 40.0)   # other pol
    _write_payload(d, "s01", "Q", 0, 0, 300.0, 40.0)   # other position
    out = combine.load_cache(cache_cfg, "P", [0], 0)
    assert len(out) == 1 and out[0]["session"] == "s01"


def test_load_cache_drops_a_mispointed_session(cache_cfg, capsys):
    """With 3 sessions, one 10' away in Dec is dropped and reported."""
    d = cache_cfg.cache_dir
    _write_payload(d, "s01", "P", 0, 0, 300.0, 40.0)
    _write_payload(d, "s02", "P", 0, 0, 300.0, 40.0 + 1 / 120)  # 0.5'
    _write_payload(d, "s03", "P", 0, 0, 300.0, 40.0 + 10 / 60)  # 10'
    out = combine.load_cache(cache_cfg, "P", [0], 0)
    assert [p["session"] for p in out] == ["s01", "s02"]
    assert "dropping s03" in capsys.readouterr().out


def test_load_cache_keeps_data_when_two_sessions_disagree(cache_cfg, capsys):
    """Two sessions x two duplicate IFs, 10' apart: something must survive
    (currently the median sits between them and all 4 are dropped)."""
    d = cache_cfg.cache_dir
    # Both duplicate IFs per session; s02 sits 10' north of s01.
    for ifn in (1, 2):
        _write_payload(d, "s01", "P", ifn, 0, 300.0, 40.0)
        _write_payload(d, "s02", "P", ifn, 0, 300.0, 40.0 + 10 / 60)
    out = combine.load_cache(cache_cfg, "P", [1, 2], 0)
    assert [p["session"] for p in out] == ["s01", "s01"]
    assert "pointing conflict" in capsys.readouterr().out


def test_load_cache_handles_ra_wrap(cache_cfg):
    """Three sessions within 0.2' of each other across RA = 0 all survive."""
    d = cache_cfg.cache_dir
    _write_payload(d, "s01", "P", 0, 0, 359.999, 30.0)
    _write_payload(d, "s02", "P", 0, 0, 0.001, 30.0)
    _write_payload(d, "s03", "P", 0, 0, 0.002, 30.0)
    assert len(combine.load_cache(cache_cfg, "P", [0], 0)) == 3


def _combine_cfg(tmp_path, ifnums):
    """Real ProjectConfig with one window over ``ifnums``, cache dir made."""
    cfg = make_cfg(tmp_path,
                   windows={"W": {"ifnums": list(ifnums), "lines": ["OH1667"]}})
    cfg.cache_dir.mkdir(parents=True)
    return cfg


def test_combine_exposure_divides_duplicate_ifs(tmp_path, monkeypatch):
    """Two sessions x two byte-identical IFs of 3600 s -> 7200 s per pol."""
    # Setup: averaging is irrelevant here; stub it out.
    cfg = _combine_cfg(tmp_path, (1, 2))
    monkeypatch.setattr(combine, "frame_aware_average",
                        lambda specs, **kw: specs[0])
    # Two sessions ...
    for s in ("s01", "s02"):
        # ... times two duplicate IFs, all 3600 s and co-pointed.
        for ifn in (1, 2):
            _write_payload(cfg.cache_dir, s, "p1", ifn, 0, 300.0, 40.0)
    # Action + assert.
    res = combine.combine_position(cfg, "p1", "W", plnums=(0,), verbose=False)
    assert res["exposure"][0] == 7200.0
    assert res["qa"][0]["n_session_spectra"] == 4


def test_combine_exposure_with_a_missing_duplicate_payload(tmp_path,
                                                           monkeypatch):
    """s02's IF2 payload is missing: on-source time is still 2 x 3600 s."""
    cfg = _combine_cfg(tmp_path, (1, 2))
    monkeypatch.setattr(combine, "frame_aware_average",
                        lambda specs, **kw: specs[0])
    _write_payload(cfg.cache_dir, "s01", "p1", 1, 0, 300.0, 40.0)
    _write_payload(cfg.cache_dir, "s01", "p1", 2, 0, 300.0, 40.0)
    _write_payload(cfg.cache_dir, "s02", "p1", 1, 0, 300.0, 40.0)
    res = combine.combine_position(cfg, "p1", "W", plnums=(0,), verbose=False)
    assert res["exposure"][0] == 7200.0


def test_combine_raises_without_any_cache(tmp_path):
    """No cached payloads for the position -> RuntimeError."""
    cfg = _combine_cfg(tmp_path, (0,))
    # Empty cache: combine_position must refuse, not return an empty result.
    with pytest.raises(RuntimeError, match="No cached spectra"):
        combine.combine_position(cfg, "p1", "W", verbose=False)


# ---------------------------------------------------------------------------
# frame_aware_average: weights and interpolation (fake spectra)
# ---------------------------------------------------------------------------

AX = np.linspace(1.664e9, 1.665e9, 64)


class _Spec:
    """Fake Spectrum: stored axis (Hz), flux (K), meta, dysh-like average()."""

    def __init__(self, y, axis=AX, tsys=20.0, expo=100.0):
        """``tsys``/``expo`` of None are left out of meta."""
        self._spectral_axis = np.asarray(axis) * u.Hz
        self.observer = self._observer = "lsrk"
        self._data = np.asarray(y, float)
        self.meta = {}
        # Omit TSYS when asked, to exercise the missing-weight path.
        if tsys is not None:
            self.meta["TSYS"] = tsys
        # Likewise for EXPOSURE.
        if expo is not None:
            self.meta["EXPOSURE"] = expo

    @property
    def spectral_axis(self):
        """The stored axis (Quantity, Hz)."""
        return self._spectral_axis

    @property
    def flux(self):
        """Data as a Quantity in K."""
        return self._data * u.K

    def average(self, others, weights="tsys", align=True):
        """Zero spectrum on our axis; the caller overwrites its data."""
        return _Spec(np.zeros_like(self._data), axis=self._spectral_axis.value)


def test_frame_aware_average_uses_radiometer_weights():
    """w = EXPOSURE / TSYS**2: Tsys 20 K vs 40 K -> weights 4:1."""
    a = _Spec(np.ones(64), tsys=20.0)
    b = _Spec(np.zeros(64), tsys=40.0)
    out = frame_aware_average([a, b])
    assert np.allclose(out._data, 0.8)


def test_frame_aware_average_aligns_on_each_input_axis():
    """An input whose stored axis is shifted by one channel is interpolated
    so a narrow feature lines up at full amplitude on the reference axis."""
    # Setup: the same sky spike at reference channel 20; in B it sits at
    # B's own index 19 because B's axis is shifted by one channel.
    df = AX[1] - AX[0]
    ya = np.zeros(64)
    ya[20] = 1.0
    yb = np.zeros(64)
    yb[19] = 1.0
    out = frame_aware_average([_Spec(ya), _Spec(yb, axis=AX + df)])
    # Assert: full amplitude, at channel 20; B's lost edge channel is
    # NaN-free under "skip" (A alone fills it).
    assert np.isclose(out._data[20], 1.0)
    assert np.isfinite(out._data).all()


def test_frame_aware_average_single_input_is_passthrough():
    """One input comes back as the same object (no copy, no reweighting)."""
    a = _Spec(np.ones(64))
    assert frame_aware_average([a]) is a


@pytest.mark.xfail(strict=True, reason="review finding C-R3: missing TSYS "
                   "falls back to w = 1.0, off the EXPOSURE/TSYS**2 scale")
def test_frame_aware_average_missing_tsys_does_not_dominate():
    """An input without TSYS should not outweigh an equal-exposure input
    with a valid TSYS (currently it gets 1.0 vs 0.25, i.e. 80%)."""
    a = _Spec(np.ones(64), tsys=None)
    b = _Spec(np.zeros(64), tsys=20.0)
    out = frame_aware_average([a, b])
    assert np.all(out._data <= 0.5)


def test_frame_aware_average_flux_matches_data_with_real_dysh():
    """With real dysh Spectra, ``avg.flux`` must equal the frame-aware
    ``avg._data``: B (axis shifted 5 channels) fills A's masked gap."""
    Spectrum = pytest.importorskip("dysh.spectra.spectrum").Spectrum
    # Setup: two fakes sharing topocentric meta; B's stored axis shifted.
    a = Spectrum.fake_spectrum(nchan=256, seed=1)
    b = Spectrum.fake_spectrum(nchan=256, seed=2)
    ax = a.spectral_axis
    df = np.diff(ax.to_value(u.Hz))[0]
    b._spectral_axis = ax.replicate(value=ax.to_value(u.Hz) + 5 * df,
                                    unit=u.Hz)
    # Both masked at their OWN channels 100-102 (a topocentric carrier).
    for s in (a, b):
        s._data[100:103] = np.nan
        s._mask[100:103] = True
    # Action.
    out = frame_aware_average([a, b], nan_policy="skip")
    # Assert: the frame-aware data are finite there, and so must flux be.
    assert np.isfinite(out._data[100:103]).all()
    assert np.isfinite(out.flux.value[100:103]).all()


def test_frame_aware_average_weights_follow_the_true_frame():
    """Output weights are the per-channel sum of the inputs' own weights in
    the true frame: where only A is finite (B masked at its own channels,
    which land 5 channels away on A's grid) the weight is A's alone."""
    Spectrum = pytest.importorskip("dysh.spectra.spectrum").Spectrum
    a = Spectrum.fake_spectrum(nchan=256, seed=1)
    b = Spectrum.fake_spectrum(nchan=256, seed=2)
    ax = a.spectral_axis
    df = np.diff(ax.to_value(u.Hz))[0]
    b._spectral_axis = ax.replicate(value=ax.to_value(u.Hz) + 5 * df,
                                    unit=u.Hz)
    b._data[100:103] = np.nan
    b._mask[100:103] = True
    wa = float(np.ma.getdata(a.weights)[0])
    wb = float(np.ma.getdata(b.weights)[0])
    out = frame_aware_average([a, b], nan_policy="skip")
    w = np.ma.getdata(out.weights)
    # B's channels 100-102 sit at A's 105-107 (B's axis is +5 channels);
    # linear interpolation also spoils one neighbour each side (104, 108).
    assert w[105:108] == pytest.approx(wa)
    assert w[150] == pytest.approx(wa + wb)
    assert not np.asarray(out.mask)[105:108].any()


# ---------------------------------------------------------------------------
# Known-artifact catalogue
# ---------------------------------------------------------------------------

HEADER = "position,line,v_kms_peak,v_kms_lo,v_kms_hi,reason,source_document\n"


def _cat(tmp_path, rows):
    """Write a catalogue CSV with HEADER + rows; return its path."""
    p = tmp_path / "cat.csv"
    p.write_text(HEADER + rows)
    return p


def test_catalogue_missing_column_is_rejected(tmp_path):
    """Dropping a required column raises and names it."""
    p = tmp_path / "cat.csv"
    p.write_text("position,line,v_kms_lo,v_kms_hi,reason,source_document\n"
                 "A,OH1667,1,2,r,s\n")
    # The error must name the dropped column.
    with pytest.raises(ValueError, match="v_kms_peak"):
        load_known_artifacts(p)


def test_catalogue_whitespace_source_is_rejected(tmp_path):
    """A whitespace-only source_document counts as missing provenance."""
    p = _cat(tmp_path, 'A,OH1667,1,0,2,"r","   "\n')
    # Whitespace-only provenance must fail like an empty one.
    with pytest.raises(ValueError, match="source_document"):
        load_known_artifacts(p)


def test_catalogue_multiple_rows_for_one_pair_are_ored(tmp_path):
    """Two windows for the same pair mark both ranges."""
    df = load_known_artifacts(_cat(tmp_path, "A,OH1667,1,0,2,r,s\n"
                                             "A,OH1667,11,10,12,r,s\n"))
    m = in_artifact_window(df, "A", "OH1667", [-1.0, 1.0, 5.0, 11.0, 13.0])
    assert list(m) == [False, True, False, True, False]
    assert artifact_pairs(df) == {("A", "OH1667")}


def test_resolve_reports_missing(tmp_path):
    """No usable spectrum -> (None, None, 'missing') in both branches; an
    uncatalogued pair ignores the fallback."""
    df = load_known_artifacts(_cat(tmp_path, "A,OH1667,1,0,2,r,s\n"))
    fb = (np.zeros(3), np.ones(3))
    assert resolve_spectrum("B", "OH1667", None, fb, df) == (None, None,
                                                             "missing")
    assert resolve_spectrum("A", "OH1667", None, None, df) == (None, None,
                                                               "missing")


@pytest.mark.xfail(strict=True, reason="review finding C-R8: a NaN velocity "
                   "bound passes validation and then masks nothing")
def test_catalogue_rejects_a_missing_velocity_bound(tmp_path):
    """An empty v_kms_lo must be refused like an inverted window."""
    # A NaN lower bound should be refused (currently it is accepted).
    with pytest.raises(ValueError):
        load_known_artifacts(_cat(tmp_path, "A,OH1667,1,,5,r,s\n"))
