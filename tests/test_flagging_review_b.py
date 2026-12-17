"""Tests for the 2026-12-08 flagging review (group B), on synthetic data.

  * B-1  stage 4, single-line IF: the polarisation-asymmetry test was absolute
         (``asym_nsigma`` in combined sigma), so a bright unpolarised line
         with an ordinary XX/YY gain mismatch was flagged.  Opt-in fix:
         ``asym_frac`` -- the pols must also differ by that fraction of the
         feature.
  * B-2  stage 2b, single-line IF: no veto, so a line reaching ``nsigma`` per
         scan was masked session-wide.  Opt-in fix: :func:`steady_line_veto`
         keeps channels whose feature is as strong in nearly every scan and
         pol (a line), leaving them to stages 4 and 6.
  * B-4  ``partner_line_index`` took one global window; with per-line protect
         ranges the partner map disagreed with the protect mask.
  * B-5  ``baseline.stage2_channel_mask`` filled NaN with the GLOBAL median
         before its running median, so every masked run dragged the baseline
         and flagged its neighbours (the bug fixed in ``_highpass`` on
         2026-09-17).  Opt-in fix: ``nan_fill="interp"``.

Defaults keep existing products identical; each test checks both the old
default and the new option.
"""
import types

import astropy.units as u
import numpy as np
from astropy.coordinates import SpectralCoord

from ohreduce.baseline import stage2_channel_mask
from ohreduce.staged_flagging import (C_KMS, partner_line_index,
                                      scan_channel_flags, session_carrier_mask,
                                      steady_line_veto)

R65, R67 = 1665.402e6, 1667.359e6


def _pols(nchan=4000, sigma=0.01, seed=7):
    """Two pols of white noise on a 1 kHz topocentric-like axis."""
    rng = np.random.default_rng(seed)
    f = 1720.0e6 + 1030.0 * np.arange(nchan)
    return f, {0: rng.normal(0, sigma, nchan), 1: rng.normal(0, sigma, nchan)}


# ---------------------------------------------------------------- B-1 ----

def _bright_line_with_gain_mismatch():
    """Single-line IF: a 3-channel 200-sigma line, pol 0 5% brighter."""
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    line = np.zeros(f.size); line[1999:2002] = [1.0, 2.0, 1.0]
    s[0] += 1.05 * line
    s[1] += 1.00 * line
    return f, s, protect


def test_b1_default_still_flags_a_bright_line_with_gain_mismatch():
    """Documents the old behaviour, kept by default: the line is flagged."""
    f, s, protect = _bright_line_with_gain_mismatch()
    masks, _ = session_carrier_mask(f, s, protect)
    assert masks[0][1999:2002].any()


def test_b1_asym_frac_keeps_a_bright_line_with_gain_mismatch():
    """With asym_frac the 5% pol difference no longer counts as polarised."""
    f, s, protect = _bright_line_with_gain_mismatch()
    masks, cand = session_carrier_mask(f, s, protect, asym_frac=0.25)
    assert not masks[0][1995:2006].any() and not masks[1][1995:2006].any()
    assert len(cand) and not cand.flagged.any()


def test_b1_asym_frac_still_flags_a_one_pol_carrier():
    """A one-pol in-window spike is 100% polarised: still flagged."""
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    s[0][2000] += 0.1                                  # 10 sigma, pol 0 only
    masks, _ = session_carrier_mask(f, s, protect, asym_frac=0.25)
    assert masks[0][2000] and not masks[1][2000]


# ---------------------------------------------------------------- B-2 ----

def _scans(nscan=8, nchan=3000, sigma=0.03, seed=3):
    """Per-scan, per-pol scan averages: list of (plnum, spectrum)."""
    rng = np.random.default_rng(seed)
    return [(p, rng.normal(0, sigma, nchan)) for _ in range(nscan) for p in (0, 1)]


def test_b2_scan_channel_flags_can_return_z():
    """return_z=True also returns the per-channel z used for the decision."""
    _, y = _scans()[0]
    protect = np.zeros(y.size, bool); protect[1000:2000] = True
    flags, z = scan_channel_flags(y, protect, return_z=True)
    assert flags.shape == z.shape == y.shape
    assert np.array_equal(flags, scan_channel_flags(y, protect))


def test_b2_steady_line_is_vetoed_but_a_one_scan_burst_is_not():
    """A line at ~9 sigma in every scan and pol is kept; a burst is masked."""
    scans = _scans()
    protect = np.zeros(3000, bool); protect[1000:2000] = True
    results = []
    for i, (p, y) in enumerate(scans):
        y = y.copy()
        y[1500] += 0.27                                # steady line, ~9 sigma/scan
        if i == 5:
            y[1700] += 0.4                             # one-scan burst, ~13 sigma
        results.append(scan_channel_flags(y, protect, return_z=True))
    # Without the veto (old behaviour) both are masked session-wide.
    union = np.zeros(3000, bool)
    for fl, _ in results:
        union |= fl
    assert union[1500] and union[1700]
    kept = steady_line_veto(results)
    assert not kept[1500]
    assert kept[1700]


def test_b2_steady_veto_needs_the_same_sign():
    """A channel positive in half the scans and negative in the rest is not
    steady (a line has one sign)."""
    scans = _scans()
    protect = np.zeros(3000, bool); protect[1000:2000] = True
    results = []
    for i, (p, y) in enumerate(scans):
        y = y.copy()
        y[1500] += 0.27 if i % 2 == 0 else -0.27
        results.append(scan_channel_flags(y, protect, return_z=True))
    assert steady_line_veto(results)[1500]


# ---------------------------------------------------------------- B-4 ----

def _if1_axis(n=16384, df=1030.0):
    """LSRK axis covering both main lines."""
    return 1662.0e6 + df * np.arange(n)


def _chan(f, rest, v):
    return int(np.argmin(np.abs(f - rest * (1 - v / C_KMS))))


def test_b4_partner_index_tuple_behaviour_unchanged():
    """A single (lo, hi) still applies to both lines."""
    f = _if1_axis()
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    c = _chan(f, R67, 30.0)
    assert abs(idx[c] - _chan(f, R65, 30.0)) <= 1


def test_b4_partner_index_accepts_per_line_ranges():
    """One range per line: a channel outside ITS line's range has no partner."""
    f = _if1_axis()
    ranges = [(-10.0, 10.0), (-40.0, 40.0)]            # OH1665 narrow, OH1667 wide
    idx = partner_line_index(f, (R65, R67), ranges)
    # OH1667 at +30 km/s is inside its own range: partner = OH1665 at +30.
    assert abs(idx[_chan(f, R67, 30.0)] - _chan(f, R65, 30.0)) <= 1
    # OH1665 at +30 km/s is outside OH1665's range: no partner.
    assert idx[_chan(f, R65, 30.0)] == -1
    # OH1665 at +5 km/s is inside: partner = OH1667 at +5.
    assert abs(idx[_chan(f, R65, 5.0)] - _chan(f, R67, 5.0)) <= 1


def test_b4_partner_index_rejects_wrong_number_of_ranges():
    f = _if1_axis()
    try:
        partner_line_index(f, (R65, R67), [(-10.0, 10.0)])
    except ValueError:
        return
    raise AssertionError("expected ValueError for one range and two lines")


# ---------------------------------------------------------------- B-5 ----

F1667 = R67


class _AxisSpec:
    """Fake combined Spectrum: LSRK radio axis for OH 1667, flux in K."""

    def __init__(self, v_kms, y):
        f = F1667 * (1.0 - np.asarray(v_kms) / C_KMS)
        self.spectral_axis = SpectralCoord(f * u.Hz, doppler_rest=F1667 * u.Hz,
                                           doppler_convention="radio")
        self.flux = np.asarray(y, float) * u.K


def _sloped_with_gap():
    """Unbaselined combined spectrum: 5 K of bandpass slope, 10 mK noise, and a
    60-channel masked run far from the band's median level."""
    v = np.linspace(200, -300, 2701)
    y = np.linspace(0.0, 5.0, v.size) + np.random.default_rng(9).normal(0, 0.01, v.size)
    gap = slice(2300, 2360)                            # near the high end of the slope
    y[gap] = np.nan
    return v, y, gap


def test_b5_median_fill_flags_the_neighbours_of_a_masked_run():
    """Documents the bug, kept by default: channels beside the gap are flagged."""
    v, y, gap = _sloped_with_gap()
    cfg = types.SimpleNamespace(protect_kms=(-40.0, 40.0))
    _, mask, _ = stage2_channel_mask(cfg, _AxisSpec(v, y), [F1667])
    near = np.zeros(v.size, bool); near[gap.start - 80:gap.stop + 80] = True
    near[gap] = False
    assert mask[near].sum() > 10


def test_b5_interp_fill_does_not_flag_the_neighbours():
    """With nan_fill='interp' a clean sloped spectrum stays unflagged."""
    v, y, gap = _sloped_with_gap()
    cfg = types.SimpleNamespace(protect_kms=(-40.0, 40.0))
    _, mask, _ = stage2_channel_mask(cfg, _AxisSpec(v, y), [F1667], nan_fill="interp")
    assert mask[np.isfinite(y)].sum() == 0


def test_b5_interp_fill_still_flags_a_spike():
    """The fix must not blind the mask: a 20-sigma spike beside the gap is flagged."""
    v, y, gap = _sloped_with_gap()
    y[gap.stop + 20] += 0.2
    cfg = types.SimpleNamespace(protect_kms=(-40.0, 40.0))
    _, mask, _ = stage2_channel_mask(cfg, _AxisSpec(v, y), [F1667], nan_fill="interp")
    assert mask[gap.stop + 20]


def test_b5_bad_nan_fill_value_raises():
    v, y, _ = _sloped_with_gap()
    cfg = types.SimpleNamespace(protect_kms=(-40.0, 40.0))
    try:
        stage2_channel_mask(cfg, _AxisSpec(v, y), [F1667], nan_fill="zero")
    except ValueError:
        return
    raise AssertionError("expected ValueError for an unknown nan_fill")


def test_b5_config_validates_combined_mask_fill(tmp_path):
    """ProjectConfig accepts 'median' (default) and 'interp', nothing else."""
    from ohreduce.config import ProjectConfig
    kw = dict(project="P", sdfits_dir=tmp_path, reduced_dir=tmp_path / "R",
              windows={"1666": {"ifnums": [1], "lines": ["OH1667"]}},
              restfreqs={"OH1667": F1667}, analysis_kms=(-200.0, 200.0),
              protect_kms=(-40.0, 40.0), pol_name={0: "XX", 1: "YY"},
              object_to_name=str, positions=[])
    assert ProjectConfig(**kw).combined_mask_fill == "median"
    assert ProjectConfig(**kw, combined_mask_fill="interp").combined_mask_fill == "interp"
    try:
        ProjectConfig(**kw, combined_mask_fill="zero")
    except ValueError:
        return
    raise AssertionError("expected ValueError for an unknown combined_mask_fill")


# ---------------------------------------------------------------- B-6 ----
# Stage 6b: a catalogued carrier left unmasked because no single session can
# re-detect it is still there; stacked over every session it shows (Eos: 101
# of 1762 catalogue frequencies at |Stouffer z| > 4, none at null channels).

from ohreduce.staged_flagging import catalogue_stack_test


def _session_records(nsess=40, nchan=2000, sigma=0.01, seed=21):
    """One session average per session, each on its own shifted topo axis."""
    rng = np.random.default_rng(seed)
    recs = []
    for k in range(nsess):
        f = 1666.0e6 + 1030.0 * np.arange(nchan) + rng.uniform(-3000, 3000)
        recs.append((f, rng.normal(0, sigma, nchan)))
    return recs


def _add_at(recs, f0, amp):
    for f, y in recs:
        y[np.argmin(np.abs(f - f0))] += amp


def test_b6_weak_carrier_in_every_session_is_flagged_by_the_stack():
    """A 1-sigma carrier at a fixed topocentric frequency: invisible in each
    session, ~6 sigma in the 40-session stack."""
    recs = _session_records()
    f_car = 1666.0e6 + 1030.0 * 1000.3
    _add_at(recs, f_car, 0.01)
    t = catalogue_stack_test([(f_car, 1030.0)], recs)
    assert t.flagged.iloc[0] and t.z.iloc[0] > 4 and t.n.iloc[0] == 40


def test_b6_noise_entry_is_not_flagged():
    recs = _session_records()
    t = catalogue_stack_test([(1666.0e6 + 1030.0 * 700.6, 1030.0)], recs)
    assert not t.flagged.iloc[0]


def test_b6_one_bright_line_cannot_flag_an_entry():
    """A 30-sigma line in ONE spectrum is clipped to 5: 5/sqrt(40) < 1."""
    recs = _session_records()
    f0 = 1666.0e6 + 1030.0 * 1200.2
    f, y = recs[0]
    y[np.argmin(np.abs(f - f0))] += 0.30
    t = catalogue_stack_test([(f0, 1030.0)], recs)
    assert not t.flagged.iloc[0]


def test_b6_masked_channels_are_skipped_and_counted():
    """Spectra masked (NaN) at the entry do not enter the stack."""
    recs = _session_records()
    f0 = 1666.0e6 + 1030.0 * 900.1
    for f, y in recs[:10]:
        y[np.abs(f - f0) <= 1030.0] = np.nan
    t = catalogue_stack_test([(f0, 1030.0)], recs)
    assert t.n.iloc[0] == 30


def test_b6_entry_outside_every_band_has_n_zero():
    recs = _session_records()
    t = catalogue_stack_test([(1600.0e6, 1030.0)], recs)
    assert t.n.iloc[0] == 0 and not t.flagged.iloc[0]
