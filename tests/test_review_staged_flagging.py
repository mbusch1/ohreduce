"""Review tests for ``ohreduce.staged_flagging`` (code review, 2026-10).

Two kinds of test, all on small synthetic numpy data (no local data tree):

  * unit tests for helpers that had no direct test (_stage2_residual,
    _dagostino_skew_z, _anscombe_kurt_z, _dump_column_z, _partner_confirms,
    _is_fold_image, _highpass edge cases, _cluster_fill edge cases,
    waterfall_channel_mask / masked_weighted_average / topocentric_stack /
    scan_delay_ratio / recurring_topocentric_carriers edge cases);
  * regression tests for review findings, marked ``xfail(strict=True)`` so
    the suite stays green while the bug exists and turns red (XPASS) once it
    is fixed -- then drop the marker.  Finding IDs refer to the review notes
    (B = bug, R = risk, N = nit).
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ohreduce.staged_flagging import (_anscombe_kurt_z, _cluster_fill,
                                      _dagostino_skew_z, _dump_column_z,
                                      _highpass, _is_fold_image,
                                      _partner_confirms, _stage2_residual,
                                      carrier_waterfall_flags, epoch_groups,
                                      global_carrier_catalogue,
                                      masked_weighted_average,
                                      partner_line_index,
                                      recurring_topocentric_carriers,
                                      scan_delay_ratio, session_carrier_mask,
                                      topocentric_stack,
                                      waterfall_channel_mask)

# OH main-line rest frequencies [Hz].
R65, R67 = 1665.402e6, 1667.359e6


def _noise_wf(ndump=120, nchan=1024, sigma=0.05, seed=0):
    """Seeded [ndump, nchan] waterfall: smooth ~10 K bandpass plus white noise."""
    rng = np.random.default_rng(seed)
    bandpass = 10.0 + np.cos(np.linspace(0, 3, nchan))
    return bandpass[None, :] + rng.normal(0, sigma, (ndump, nchan))


# --------------------------------------------------------------------------
# Stage 2 helpers
# --------------------------------------------------------------------------

def test_stage2_residual_is_unit_sigma_and_removes_steady_structure():
    """_stage2_residual normalises noise to ~1 and cancels time-steady offsets.

    A steady +5 K channel and the bandpass must vanish (time median removed),
    and the reference sigma must equal the injected noise.
    """
    # Noise waterfall with a large steady offset in one channel.
    wf = _noise_wf(seed=1)
    wf[:, 500] += 5.0
    z, s, ref = _stage2_residual(wf)
    # z is ~N(0, 1) everywhere, including the steady channel.
    assert abs(float(np.nanstd(z[:, 100:900])) - 1.0) < 0.05
    assert abs(float(np.nanmedian(z[:, 500]))) < 0.2
    # sigma_ref recovers the injected 0.05 K noise.
    assert np.allclose(np.median(ref), 0.05, rtol=0.05)


def test_stage2_short_waterfall_flags_nothing():
    """Fewer than 4 dumps: no time statistics, so no cell is flagged."""
    wf = _noise_wf(ndump=3, seed=2)
    wf[1, 300] += 100.0
    assert not waterfall_channel_mask(wf).any()


def test_stage2_never_flags_band_edges():
    """A huge one-cell spike inside the edge_frac band edges is left alone."""
    # Spikes at channel 5 (edge, 6% of 1024 = 61) and 500 (inside).
    wf = _noise_wf(seed=3)
    wf[10, 5] += 50.0
    wf[10, 500] += 50.0
    m = waterfall_channel_mask(wf)
    assert not m[:, :61].any()
    assert m[10, 500]


def test_stage2_ignores_nan_dumps_from_stage1():
    """NaN dumps (stage 1) neither raise nor get flagged as cells."""
    wf = _noise_wf(seed=4)
    wf[20:25] = np.nan
    m = waterfall_channel_mask(wf)
    assert not m[20:25].any()


# --------------------------------------------------------------------------
# Moment transforms -- must agree with scipy's reference implementations
# --------------------------------------------------------------------------

def test_dagostino_skew_z_matches_scipy_skewtest():
    """_dagostino_skew_z reproduces scipy.stats.skewtest's statistic."""
    # Skewed (exponential) and symmetric samples of several sizes.
    rng = np.random.default_rng(5)
    # Small, medium and large n, where the transform's terms differ most.
    for n in (25, 120, 600):
        # One skewed and one symmetric sample at each n.
        for x in (rng.exponential(size=n), rng.normal(size=n)):
            g1 = stats.skew(x)                       # biased m3 / m2**1.5
            assert np.isclose(_dagostino_skew_z(g1, n), stats.skewtest(x).statistic,
                              rtol=1e-6, atol=1e-9)


def test_anscombe_kurt_z_matches_scipy_kurtosistest():
    """_anscombe_kurt_z (Pearson b2 input) reproduces scipy.stats.kurtosistest."""
    rng = np.random.default_rng(6)
    # Small, medium and large n, as in the skew test above.
    for n in (25, 120, 600):
        # One heavy-tailed (Student t, 3 dof) and one Gaussian sample at each n.
        for x in (rng.standard_t(3, size=n), rng.normal(size=n)):
            b2 = stats.kurtosis(x, fisher=False)    # Pearson, ~3 for a Gaussian
            assert np.isclose(_anscombe_kurt_z(b2, n), stats.kurtosistest(x).statistic,
                              rtol=1e-6, atol=1e-9)


# --------------------------------------------------------------------------
# Stage 6 helpers and verdicts
# --------------------------------------------------------------------------

def test_dump_column_z_is_per_dump_significance_and_skips_dead_dumps():
    """_dump_column_z returns z ~ amplitude/sigma per dump; a mostly-NaN dump is NaN.

    The high pass is spectral, so a steady 2-sigma offset at the column is
    still measured as ~2 in every dump (a temporal high pass would erase it).
    """
    # Steady 2-sigma carrier at channel 400; dump 7 mostly flagged.
    wf = _noise_wf(seed=7)
    wf[:, 400] += 2 * 0.05
    wf[7, :800] = np.nan
    z = _dump_column_z(wf, [400, 600])
    assert z.shape == (120, 2)
    assert np.isnan(z[7]).all()
    assert abs(float(np.nanmedian(z[:, 0])) - 2.0) < 0.3
    assert abs(float(np.nanmedian(z[:, 1]))) < 0.3


def test_carrier_waterfall_flags_empty_inputs():
    """No waterfalls: empty dump masks, not steady, z 0 (no crash)."""
    dumps, steady, z = carrier_waterfall_flags([], [10, 20])
    assert dumps == [] and not steady.any() and np.all(z == 0)


def test_review_stage6_strong_steady_carrier_is_still_steady():
    """A STRONGER steady carrier must not get a weaker steady verdict.

    At 3 sigma per dump the column is steady with z ~17; at 8 sigma per dump
    every dump exceeds nsigma_dump, all are excised, and the pooled sum of
    the survivors is empty -- steady False, z_steady 0.0.
    """
    # Same noise, steady carrier at 3 and at 8 sigma per dump.
    out = {}
    # Run the same waterfall at each amplitude and keep (steady, z).
    for amp in (3.0, 8.0):
        wf = _noise_wf(seed=8)
        wf[:, 500] += amp * 0.05
        _, steady, z = carrier_waterfall_flags([wf], [500])
        out[amp] = (bool(steady[0]), float(z[0]))
    # The weak one is (correctly) steady; the strong one should be too.
    assert out[3.0][0]
    assert out[8.0][0] and out[8.0][1] >= out[3.0][1]


def test_stage6_steady_verdict_holds_across_strengths():
    """A-B1: steady at every per-dump strength from 3 to 8 sigma (the old
    verdict flipped to False near 5.3 sigma)."""
    for amp in np.arange(3.0, 8.01, 0.25):
        wf = _noise_wf(seed=8)
        wf[:, 500] += amp * 0.05
        _, steady, _ = carrier_waterfall_flags([wf], [500])
        assert steady[0], amp


def test_stage6_steady_column_is_not_excised_dump_by_dump():
    """A steady column is decided as a whole channel (where calibrate's line
    guard can still spare a real line), so none of its dumps is excised."""
    wf = _noise_wf(seed=8)
    wf[:, 500] += 8.0 * 0.05
    dumps, steady, _ = carrier_waterfall_flags([wf], [500])
    assert steady[0] and not dumps[0][:, 0].any()


def test_stage6_minority_burst_stays_bursty():
    """30 of 120 dumps at 8 sigma is a burst: those dumps are excised and
    the channel is kept (the steady fallback needs a majority of dumps)."""
    wf = _noise_wf(seed=9)
    wf[10:40, 500] += 8.0 * 0.05
    dumps, steady, _ = carrier_waterfall_flags([wf], [500])
    assert not steady[0] and dumps[0][10:40, 0].all()


# --------------------------------------------------------------------------
# Stage 3
# --------------------------------------------------------------------------

def test_masked_weighted_average_all_masked_channel_is_nan_with_zero_weight():
    """A channel masked in every scan comes out NaN with summed weight 0."""
    a = np.ones((3, 4))
    m = np.zeros((3, 4), bool)
    m[:, 1] = True
    avg, den = masked_weighted_average([a], [m], [np.ones(3)])
    assert np.isnan(avg[1]) and den[1] == 0
    assert np.all(avg[[0, 2, 3]] == 1.0)


def test_masked_weighted_average_ignores_nan_cells_even_unmasked():
    """A NaN cell is dropped (weight 0) even if its mask says good."""
    a = np.array([[1.0, 2.0], [np.nan, 4.0]])
    avg, den = masked_weighted_average([a], [np.zeros((2, 2), bool)], [np.ones(2)])
    assert avg[0] == 1.0 and den[0] == 1.0 and avg[1] == 3.0


def test_review_weighted_average_nan_weight():
    """One dump with a NaN weight (e.g. TSYS NaN) should not blank the average."""
    # Four constant dumps; the first has an undefined weight.
    a = np.ones((4, 5))
    w = np.array([np.nan, 1.0, 1.0, 1.0])
    avg, _ = masked_weighted_average([a], [np.zeros((4, 5), bool)], [w])
    assert np.all(avg == 1.0)


# --------------------------------------------------------------------------
# Partner line
# --------------------------------------------------------------------------

def test_partner_index_is_symmetric_and_single_line_gives_minus_one():
    """partner(partner(c)) ~ c for in-window channels; one line -> all -1.

    Also checks a descending-frequency axis (VEGAS can be either way).
    """
    # Both lines in band, 1030 Hz channels, descending axis.
    f = (1666.40e6 + 8192 * 1030.0) - np.arange(16384) * 1030.0
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    inwin = np.flatnonzero(idx >= 0)
    assert inwin.size > 0
    # Round trip; at a window edge the partner can round to a channel just
    # outside the other window (-1), so only full round trips are compared.
    back = idx[idx[inwin]]
    full = back >= 0
    assert full.mean() > 0.99
    assert np.all(np.abs(back[full] - inwin[full]) <= 1)
    assert np.all(partner_line_index(f, (R67,), (-40.0, 40.0)) == -1)


def test_review_partner_index_off_band_is_minus_one():
    """A window whose partner line lies outside the band must map to -1.

    The axis covers the 1667 window but not 1665; currently every in-window
    channel maps to channel 0 (the band edge).
    """
    f = 1666.9e6 + np.arange(2000) * 1030.0
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    assert np.all(idx == -1)


def test_partner_confirms_requires_same_sign():
    """A positive candidate is confirmed only by POSITIVE partner signal."""
    # Candidate at 10 (+8); partner channel 50 holds +4, channel 80 holds -4.
    z = np.zeros(100)
    z[10] = 8.0
    z[50] = 4.0
    z[80] = -4.0
    idx = np.full(100, -1)
    idx[10] = 50
    assert _partner_confirms(z, 10, idx, veto_nsigma=3.0)
    idx[10] = 80
    assert not _partner_confirms(z, 10, idx, veto_nsigma=3.0)
    # No partner mapping at all.
    assert not _partner_confirms(z, 10, None, veto_nsigma=3.0)


# --------------------------------------------------------------------------
# Stage 4 helpers and edge cases
# --------------------------------------------------------------------------

def test_highpass_all_nan_and_constant():
    """All-NaN input stays all-NaN; a constant spectrum high-passes to 0."""
    assert np.isnan(_highpass(np.full(50, np.nan), 11)).all()
    assert np.allclose(_highpass(np.full(50, 3.0), 11), 0.0)


def test_cluster_fill_edges():
    """Too few flags -> nothing; a run at channel 0 is clipped, not wrapped;
    duplicate indices count once."""
    assert not _cluster_fill([5, 6, 7], 100, min_count=4).any()
    m = _cluster_fill([0, 2, 4, 6], 100, max_gap=3, min_count=4, grow=2)
    assert m[0:9].all() and not m[9] and not m[-1]
    assert not _cluster_fill([5, 5, 5, 5], 100, min_count=4).any()


def test_is_fold_image_needs_both_ghost_and_parent():
    """_is_fold_image is True only with BOTH a negative ghost beside the feature
    and a stronger (or masked) parent one throw away."""
    # 1 kHz channels; feature at 500, throw 200 channels.
    n, df = 1000, 1e3
    f = np.arange(n) * df
    throw = 200 * df
    z = np.zeros(n)
    z[500] = 10.0                                    # the positive feature
    args = dict(f=f, f0=f[500], k=1, throw_hz=throw, df=df, reach=20,
                ratio=1.0, neg_nsigma=6.0)
    # Neither condition: a real carrier.
    assert not _is_fold_image(z=z, **args)
    # Parent only (stronger feature one throw down), no negative ghost.
    z[300] = 50.0
    assert not _is_fold_image(z=z, **args)
    # Parent AND a negative ghost beside the feature: a fold image.
    z[495] = -20.0
    assert _is_fold_image(z=z, **args)
    # Ghost but no parent; a masked (NaN) parent then suffices.
    z[300] = 0.0
    assert not _is_fold_image(z=z, **args)
    masked = np.zeros(n, bool)
    masked[305] = True
    assert _is_fold_image(z=z, masked=masked, **args)


def test_session_carrier_mask_single_pol_and_empty_candidates():
    """One pol only: asym is NaN, so in-window features are kept; pure noise
    gives an empty candidate table that still has every column."""
    rng = np.random.default_rng(9)
    f = 1.66e9 + np.arange(3000) * 1030.0
    protect = np.zeros(f.size, bool)
    protect[1400:1600] = True
    # Pure noise: no candidates, but a well-formed table.
    y = rng.normal(0, 0.01, f.size)
    masks, cand = session_carrier_mask(f, {0: y.copy()}, protect)
    assert not masks[0].any() and cand.empty
    assert list(cand.columns) == ["freq_hz", "plnum", "nchan", "z", "asym",
                                  "in_protect", "partner_z", "flagged"]
    # A 10-sigma in-window spike in the only pol: kept (no pol to compare).
    y[1500] += 0.1
    masks, cand = session_carrier_mask(f, {0: y}, protect)
    assert not masks[0][1500] and (~cand.flagged).any()


def test_session_carrier_mask_respects_band_edges():
    """Spikes inside the edge_frac band edges are never candidates."""
    rng = np.random.default_rng(10)
    f = 1.66e9 + np.arange(3000) * 1030.0
    y = rng.normal(0, 0.01, f.size)
    y[50] += 1.0                                     # 6% of 3000 = 180
    masks, cand = session_carrier_mask(f, {0: y, 1: y.copy()},
                                       np.zeros(f.size, bool))
    assert not masks[0][:180].any() and cand.empty


def test_review_stage4_ghost_test_needs_single_channel_kernel():
    """kernels=(2,) must not switch off the ghost-of-a-ghost protection."""
    # Same geometry as test_stage4_does_not_propagate_images_of_a_ghost.
    rng = np.random.default_rng(7)
    f = 1.66e9 + np.arange(4000) * 1030.0
    s = {0: rng.normal(0, 0.01, 4000), 1: rng.normal(0, 0.01, 4000)}
    protect = np.zeros(4000, bool)
    protect[2400:2600] = True
    comb = np.where(np.arange(40) % 3 == 0, 0.2, 2.0)
    # Carrier comb and its negative ghost, identical in both pols.
    for p in (0, 1):
        s[p][480:520] += comb
        s[p][1480:1520] -= 0.5 * comb
    masks, _ = session_carrier_mask(f, s, protect, throw_hz=1000 * 1030.0,
                                    kernels=(2,))
    # The clean sky two throws up must stay unmasked.
    assert not masks[0][2470:2530].any()


# --------------------------------------------------------------------------
# Scan quality
# --------------------------------------------------------------------------

def test_scan_delay_ratio_nan_without_usable_wings():
    """No line in band (or too few wing channels): NaN, which never flags."""
    f = 1.60e9 + np.arange(4000) * 1030.0           # far from both OH lines
    y = np.random.default_rng(11).normal(0, 0.03, f.size)
    assert np.isnan(scan_delay_ratio(f, y, (R65, R67)))


# --------------------------------------------------------------------------
# Across sessions
# --------------------------------------------------------------------------

def test_recurring_carriers_need_min_sessions():
    """Two sessions with a perfect topocentric-fixed feature are not enough
    (min_sessions=3)."""
    ratios = 1 - np.array([40.0, 20.0]) / 299792.458
    c = pd.DataFrame(dict(session=["s01", "s02"], freq_hz=[1665.6e6] * 2,
                          lsr_ratio=ratios))
    carriers, table = recurring_topocentric_carriers(c)
    assert carriers == () and not table.carrier.any()


def test_review_empty_candidate_tables_with_columns_are_fine():
    """Empty tables, with or without the expected columns, return ((), empty frame).

    A bare ``pd.DataFrame()`` used to raise (review nit A-N4).
    """
    assert recurring_topocentric_carriers(pd.DataFrame())[0] == ()
    assert global_carrier_catalogue(pd.DataFrame(), 1030.0)[0] == ()
    c = pd.DataFrame(dict(session=[], freq_hz=[], lsr_ratio=[]))
    assert recurring_topocentric_carriers(c)[0] == ()
    g = pd.DataFrame(dict(freq_hz=[], flagged=pd.Series([], dtype=bool),
                          sessions=[]))
    assert global_carrier_catalogue(g, 1030.0)[0] == ()


def test_global_catalogue_snaps_duplicates_to_one_entry():
    """Both pols / both kernels of one carrier (sub-quarter-channel apart) give
    ONE catalogue entry of +-1 channel."""
    df = 1000.0
    c = pd.DataFrame(dict(freq_hz=[1667.0e6, 1667.0e6 + 50, 1667.0e6 + 80],
                          flagged=[True] * 3,
                          sessions=[frozenset(["s01"]), frozenset(["s01"]),
                                    frozenset(["s02"])],
                          stage5=[False] * 3))
    cat, table = global_carrier_catalogue(c, df)
    assert cat == ((1667.0e6, 1000.0),)
    assert table.n_sessions.iloc[0] == 2


# --------------------------------------------------------------------------
# Stage 5
# --------------------------------------------------------------------------

def test_epoch_groups_boundary_and_empty():
    """A group spans up to 2*tol from its first member, inclusive; empty -> []."""
    g = epoch_groups({"a": 0.0, "b": 2.0, "c": 2.01}, tol_kms=1.0)
    assert g == [["a", "b"], ["c"]]
    assert epoch_groups({}) == []


def test_review_epoch_groups_nan_shift():
    """A NaN shift must not glue -40 and -20 km/s sessions into one epoch."""
    g = epoch_groups({"s01": np.nan, "s02": -40.0, "s03": -20.0})
    assert not any({"s02", "s03"} <= set(x) for x in g)


def test_topocentric_stack_no_usable_member_is_all_nan():
    """Members without a usable sigma (constant spectra) leave an all-NaN stack;
    a reference channel outside every member's band is NaN."""
    ref = 1.66e9 + np.arange(500) * 1000.0
    flat = topocentric_stack(ref, [ref], [np.ones(500)])
    assert np.isnan(flat).all()
    # A noisy member covering only the lower half of the reference axis.
    y = np.random.default_rng(12).normal(0, 0.01, 250)
    st = topocentric_stack(ref, [ref[:250]], [y])
    assert np.isfinite(st[10:240]).all() and np.isnan(st[260:]).all()


# --------------------------------------------------------------------------
# Fixes of the 2026-10-15 group-A findings (2026-12-08)
# --------------------------------------------------------------------------

def test_review_partner_index_keeps_in_band_partners():
    """Off-band partners are -1 (A-R1), in-band ones are still mapped.

    The axis covers the whole 1667 window but only the high-frequency part of
    the 1665 window: channels whose partner is in band keep it, the rest -1.
    """
    # 1665 window (+-40 km/s) is 1665.18-1665.62 MHz; start the band at 1665.40.
    f = 1665.40e6 + np.arange(2200) * 1030.0
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    v67 = 299792.458 * (R67 - f) / R67
    inwin67 = (v67 >= -40) & (v67 <= 40)
    # 1667 channels at v > 0 have their 1665 partner below 1665.40: none.
    assert np.all(idx[inwin67 & (v67 > 1.0)] == -1)
    # 1667 channels at v < -1 km/s have an in-band partner, never channel 0.
    ok = idx[inwin67 & (v67 < -1.0)]
    assert np.all(ok > 0)


def test_review_masked_weighted_average_empty_raises_valueerror():
    """An empty input list is a clear ValueError (A-R3), not a TypeError."""
    with pytest.raises(ValueError):
        masked_weighted_average([], [], [])


def test_review_epoch_groups_nan_is_singleton_and_order_free():
    """A NaN-shift session is its own group, whatever the dict order (A-R2)."""
    a = epoch_groups({"s01": np.nan, "s02": -40.0, "s03": -20.0})
    b = epoch_groups({"s02": -40.0, "s03": -20.0, "s01": np.nan})
    assert a == b == [["s02"], ["s03"], ["s01"]]


def test_review_stage4_box_straddling_window_edge_gets_partner_rule():
    """A pol-symmetric carrier split over the two channels at a window edge
    is flagged in a two-line IF (A-N3).

    Channel e is the first protected channel of the 1667 window and e-1 lies
    just outside.  Each holds 5 sigma (below the 6-sigma single-channel cut),
    so only the k=2 box starting at e-1 (7.1 sigma) sees it.  That box used
    to get the out-of-window threshold but the pol-asymmetry rule (its start
    channel has no partner), so a symmetric carrier was kept.
    """
    rng = np.random.default_rng(21)
    f = 1665.0e6 + np.arange(3000) * 1030.0
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    v67 = 299792.458 * (R67 - f) / R67
    v65 = 299792.458 * (R65 - f) / R65
    protect = ((v67 >= -40) & (v67 <= 40)) | ((v65 >= -40) & (v65 <= 40))
    win67 = np.flatnonzero((v67 >= -40) & (v67 <= 40))
    e = int(win67.min())
    assert not protect[e - 1] and idx[e] >= 0
    sig = 0.01
    s = {p: rng.normal(0, sig, f.size) for p in (0, 1)}
    for p in (0, 1):
        s[p][e - 1:e + 1] += 5 * sig
    masks, cand = session_carrier_mask(f, s, protect, partner_idx=idx)
    assert masks[0][e - 1:e + 1].all() and masks[1][e - 1:e + 1].all()
