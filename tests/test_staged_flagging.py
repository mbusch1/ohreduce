"""Unit tests for ``ohreduce.staged_flagging`` on synthetic spectra.

Covers every stage of the staged RFI flagger:

  * stage 2   waterfall_channel_mask -- intermittent cells / flickering channels
  * stage 3   masked_weighted_average -- cell masks and per-dump weights
  * stage 4   session_carrier_mask -- in/out of window, pol asymmetry, fold
              images and fold-ghost wiggles, partner-line veto, two-channel
              matched filter (plus one test on captured s19 M31-5 data,
              tests/data_s19_m31_5_stage4.npz)
  * across sessions  recurring_topocentric_carriers, global_carrier_catalogue
  * stage 2b  partner_line_index, scan_channel_flags
  * stage 5   epoch_groups, topocentric_stack
  * stage 2c  scan_delay_ratio, bad_scans_by_delay
  * stage 6   carrier_waterfall_flags
  * stage 2m  waterfall_moment_flags (optional diagnostic)
  * helpers   _cluster_fill, _highpass

Most numbers in the injections are chosen relative to the noise sigma, so
the comments quote significances rather than kelvin.
"""
import numpy as np
import pandas as pd

from ohreduce.staged_flagging import (masked_weighted_average,
                                      recurring_topocentric_carriers,
                                      session_carrier_mask,
                                      waterfall_channel_mask)

# Module-level generator: tests that use it depend on execution order, so
# the newer tests below use local, seeded generators instead.
RNG = np.random.default_rng(11)


def _wf(ndump=60, nchan=2000, sigma=0.1):
    """Synthetic [ndump, nchan] waterfall: a sinusoidal bandpass plus noise."""
    bandpass = 1.0 + 0.3 * np.sin(np.linspace(0, 6, nchan))
    return bandpass[None, :] + RNG.normal(0, sigma, (ndump, nchan))


# stage 2 ------------------------------------------------------------------

def test_stage2_flags_an_intermittent_spike_but_not_a_steady_line_or_carrier():
    """Stage 2 catches a one-dump burst but leaves time-steady features alone.

    Each channel's time median is removed first, so a steady carrier (stage
    4's job) and a steady sky line must never be flagged here.  The line is
    a 7-channel Gaussian profile, peak 0.3 (3 sigma per dump), at 1197-1203
    (review A-N6: it used to collapse to one channel).
    """
    # Steady carrier, steady "line", and one burst in dump 17.
    wf = _wf()
    wf[:, 700] += 0.08                        # steady carrier, ~1 sigma per dump
    wf[:, 1197:1204] += 0.3 * np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)  # steady line
    wf[17, 900] += 2.0                        # one-dump narrowband burst
    m = waterfall_channel_mask(wf)
    # Only the burst cell is flagged.
    assert m[17, 900]
    assert not m[:, 700].any() and not m[:, 1197:1204].any()


def test_stage2_flags_a_flickering_channel_whole():
    """A channel whose temporal scatter is anomalous is flagged in every dump.

    On every third dump +0.6 (6 sigma) inflates that channel's MAD far above
    its neighbours' reference, so the whole-channel test fires.
    """
    wf = _wf()
    wf[::3, 1000] += 0.6                      # on every third dump
    m = waterfall_channel_mask(wf)
    assert m[:, 1000].all()


# stage 3 ------------------------------------------------------------------

def test_stage3_average_honours_cell_masks_and_weights():
    """Masked cells get zero weight and per-dump weights act as radiometer weights.

    Channel 2 is masked in scan b, so it averages scan a alone (1.0); other
    channels average 1 and 3 equally (2.0).  With weights 1 vs 3 the mean is
    (4*1 + 12*3) / 16.
    """
    # Two 4-dump scans of constant 1 and 3; channel 2 masked in scan b.
    a = np.ones((4, 5)); b = 3 * np.ones((4, 5))
    ma = np.zeros((4, 5), bool); mb = np.zeros((4, 5), bool)
    mb[:, 2] = True                           # channel 2 only from scan a
    avg, den = masked_weighted_average([a, b], [ma, mb], [np.ones(4), np.ones(4)])
    assert avg[2] == 1.0 and avg[0] == 2.0
    # Unequal per-dump weights, no masks.
    avg2, _ = masked_weighted_average([a, b], [ma, ma], [np.ones(4), 3 * np.ones(4)])
    assert np.isclose(avg2[0], (4 * 1 + 12 * 3) / 16)


# stage 4 ------------------------------------------------------------------

def _pols(nchan=4000, sigma=0.01):
    """Two-pol noise session averages on a 1030 Hz topocentric axis (shared RNG)."""
    f = 1.66e9 + np.arange(nchan) * 1030.0
    yy = RNG.normal(0, sigma, nchan)
    xx = RNG.normal(0, sigma, nchan)
    return f, {0: yy, 1: xx}


def _pols_local(nchan=4000, sigma=0.01, seed=7):
    """Like :func:`_pols` but with its own seeded RNG (order-independent)."""
    rng = np.random.default_rng(seed)
    f = 1.66e9 + np.arange(nchan) * 1030.0
    return f, {0: rng.normal(0, sigma, nchan), 1: rng.normal(0, sigma, nchan)}


def test_stage4_flags_a_one_pol_carrier_inside_the_science_window():
    """In a single-line IF, a one-pol (polarized) in-window spike is flagged.

    Thermal OH is unpolarized, so a 10-sigma feature in YY only is RFI; it is
    masked in that pol only and recorded at its exact channel frequency.
    """
    # Window 1800-2200; +10 sigma in pol 0 at channel 2000.
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    s[0][2000] += 0.1                         # YY only, 10 sigma
    masks, cand = session_carrier_mask(f, s, protect)
    assert masks[0][2000] and not masks[1][2000]
    assert cand[(cand.plnum == 0) & cand.flagged].freq_hz.iloc[0] == f[2000]


def test_stage4_keeps_an_unpolarized_line_inside_the_science_window():
    """An equal-in-both-pols in-window feature is kept but listed as a candidate.

    This is the "possible sky" path: no mask, but a candidate row with
    flagged=False for the cross-session recurrence test.
    """
    # 3-channel, 15-sigma feature identical in both pols.
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    # Inject the identical feature into both polarizations.
    for p in (0, 1):
        s[p][1990:1993] += 0.15               # equal in both pols
    masks, cand = session_carrier_mask(f, s, protect)
    assert not masks[0][1985:1998].any() and not masks[1][1985:1998].any()
    assert (~cand.flagged).any()              # recorded as a candidate, kept


def test_stage4_flags_anything_outside_the_window_and_its_fold_images():
    """Outside the window polarization does not matter; fold images are masked.

    A symmetric 10-sigma spike at channel 500 is flagged in both pols, and
    with a 1000-channel throw its +throw image at channel 1500 is masked.
    """
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    s[0][500] += 0.1; s[1][500] += 0.1        # symmetric but outside the window
    throw = 1000 * 1030.0
    masks, _ = session_carrier_mask(f, s, protect, throw_hz=throw)
    assert masks[0][500] and masks[1][500]
    assert masks[0][1500]                     # +throw image


def test_stage4_does_not_propagate_images_of_a_ghost():
    """Positive wiggles of a negative fold ghost are flagged but not propagated."""
    # s19 M31-5 (2026-10-14): a strong carrier (1657.8 MHz, z~240) leaves a
    # negative fold ghost one throw up whose high-passed comb has POSITIVE
    # wiggles (z~20-25).  Those wiggles were flagged as features and their
    # own +throw images masked -- one more throw up, on clean sky that held
    # M31-5's 1665 line.  The fold makes images at +-1 throw only; a ghost
    # has no images of its own.
    f, s = _pols_local()
    protect = np.zeros(f.size, bool); protect[2400:2600] = True
    throw = 1000 * 1030.0
    # Carrier comb at 480-520 and its half-strength negative ghost one
    # throw up at 1480-1520; the sky two throws up (2480-2520) is clean.
    comb = np.where(np.arange(40) % 3 == 0, 0.2, 2.0)   # dense carrier comb, uneven
    # Same comb and ghost in both pols, so the pol test cannot reject it.
    for p in (0, 1):
        s[p][480:520] += comb                 # outside the window
        s[p][1480:1520] -= 0.5 * comb         # its negative ghost (+throw)
    masks, cand = session_carrier_mask(f, s, protect, throw_hz=throw)
    # Precondition: the ghost really does produce flagged positive wiggles.
    ghost = cand[(cand.freq_hz > f[1475]) & (cand.freq_hz < f[1525])]
    assert (ghost.flagged & (ghost.z > 0)).any()   # the comb's hp ghost has + wiggles
    # Carrier and ghost masked; nothing two throws up.
    assert masks[0][480:520].all() and masks[0][1480:1520].all()
    assert not masks[0][2470:2530].any()      # but no ghost-of-a-ghost on the sky
    assert not masks[1][2470:2530].any()


def test_stage4_recognises_ghost_wiggles_in_the_gaps_of_a_comb():
    """Ghost wiggles in a comb GAP are recognised although the parent is weak there.

    The parent must be searched within the high-pass half-window one throw
    away, not just at the same channel.
    """
    # Real s19 geometry: the positive wiggles sit where the parent comb is
    # locally WEAK (a gap between teeth) -- they are positive only relative to
    # the 41-channel running median of the negative ghost around them.  The
    # parent is strong within the high-pass window, not at the same channel.
    f, s = _pols_local()
    protect = np.zeros(f.size, bool); protect[2400:2600] = True
    throw = 1000 * 1030.0
    comb = np.zeros(60); comb[:22] = 2.0; comb[38:] = 2.0       # 16-channel gap
    # Gapped comb and its ghost in both pols.
    for p in (0, 1):
        s[p][470:530] += comb
        s[p][1470:1530] -= 0.5 * comb
    masks, cand = session_carrier_mask(f, s, protect, throw_hz=throw)
    # Wiggles in the gap are flagged, yet nothing appears two throws up.
    gap = cand[(cand.freq_hz > f[1492]) & (cand.freq_hz < f[1508])]
    assert (gap.flagged & (gap.z > 0)).any()  # wiggles in the gap are flagged
    assert not masks[0][2470:2530].any() and not masks[1][2470:2530].any()


def test_stage4_real_s19_ghost_comb_leaves_the_sky_two_throws_up_clear():
    """Regression on captured data: the s19 M31-5 1665 line region stays unmasked.

    Needs tests/data_s19_m31_5_stage4.npz (freq_hz, yy, xx, protect).
    """
    # Captured stage-4 input of AGBT25A_129 s19 M31-5 IF1 (2026-10-14), cropped
    # at 1666.4 MHz.  A carrier comb at 1657.70-1657.98 MHz (|z| to ~400) puts a
    # negative ghost at +throw; its positive high-pass wiggles sit in the GAPS
    # of the comb, where the parent is weak at the same channel but strong
    # within the high-pass window.  1665.72-1665.96 MHz is clean (|z| < 5) and
    # holds M31-5's 1665 line: it must not be masked.
    from pathlib import Path
    d = np.load(Path(__file__).parent / "data_s19_m31_5_stage4.npz")
    f = d["freq_hz"]
    s = {0: d["yy"].astype(float), 1: d["xx"].astype(float)}
    masks, _ = session_carrier_mask(f, s, d["protect"], throw_hz=4.0e6)
    # Union over pols, as calibrate applies it.
    u = masks[0] | masks[1]
    sky = (f > 1665.72e6) & (f < 1665.96e6)
    carrier = (f > 1657.70e6) & (f < 1657.98e6)
    assert (u & sky).sum() <= 5                # was 138 before the fix
    assert (u & carrier).sum() >= 190          # the carrier itself stays masked


def test_stage4_treats_an_already_masked_parent_as_a_parent():
    """A NaN (already masked) parent one throw away still marks a ghost wiggle."""
    # In pass 2 the carrier itself is usually masked (NaN) by stage 6 before
    # stage 4 runs, so its strength is gone from the spectrum -- but its ghost's
    # wiggles are still there and must not be propagated either.
    f, s = _pols_local()
    protect = np.zeros(f.size, bool); protect[2400:2600] = True
    throw = 1000 * 1030.0
    comb = np.where(np.arange(40) % 3 == 0, 0.2, 2.0)
    # Ghost only; the carrier channels are NaN, as after stage 6.
    for p in (0, 1):
        s[p][1480:1520] -= 0.5 * comb         # ghost of the carrier ...
        s[p][480:520] = np.nan                # ... which stage 6 already masked
    masks, cand = session_carrier_mask(f, s, protect, throw_hz=throw)
    ghost = cand[(cand.freq_hz > f[1475]) & (cand.freq_hz < f[1525])]
    assert (ghost.flagged & (ghost.z > 0)).any()
    assert not masks[0][2470:2530].any() and not masks[1][2470:2530].any()


def test_stage4_still_propagates_a_carrier_with_a_weaker_neighbour_one_throw_away():
    """The ghost test must not suppress real carriers that merely have neighbours.

    Two unrelated positive carriers one throw apart: neither sits inside a
    negative ghost, so both get their fold images masked.
    """
    f, s = _pols_local()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    throw = 1000 * 1030.0
    s[0][500] += 0.3; s[1][500] += 0.3        # carrier
    s[0][1505] += 0.1; s[1][1505] += 0.1      # unrelated weaker carrier ~1 throw up
    masks, _ = session_carrier_mask(f, s, protect, throw_hz=throw)
    assert masks[0][1500]                     # carrier's +throw image still masked
    assert masks[0][2505]                     # and the weaker one's image too


# across sessions ------------------------------------------------------------

def _cands(freqs, ratios):
    """Candidate table with one session per row: session, freq_hz, lsr_ratio."""
    return pd.DataFrame(dict(session=[f"s{i:02d}" for i in range(len(freqs))],
                             freq_hz=freqs, lsr_ratio=ratios))


def test_recurrence_promotes_a_topocentric_fixed_feature():
    """Fixed topocentric frequency over a 20 km/s frame-shift span -> carrier.

    The carrier entry is session-restricted and lists the contributing
    sessions.
    """
    # Six sessions, frame shifts 20-40 km/s, identical topocentric frequency.
    ratios = 1 - np.array([40, 36, 32, 27, 23, 20]) / 299792.458
    carriers, table = recurring_topocentric_carriers(_cands([1665.6145e6] * 6, ratios))
    assert len(carriers) == 1 and table.carrier.iloc[0]
    assert "s00" in carriers[0][2]


def test_recurrence_rejects_an_lsr_fixed_line():
    """A feature fixed in LSR (a real line) wanders in topo and is not promoted.

    tol_hz is widened so the wandering members still form one cluster; the
    frame test (topo spread vs LSR spread) must then reject it.
    """
    ratios = 1 - np.array([40, 36, 32, 27, 23, 20]) / 299792.458
    f_topo = 1667.33e6 / ratios               # fixed in LSR, wanders in topo
    carriers, table = recurring_topocentric_carriers(
        _cands(f_topo, ratios), tol_hz=150e3)
    assert carriers == () and not table.carrier.any()


def test_recurrence_cannot_decide_on_a_short_frame_baseline():
    """Sessions with nearly equal frame shifts (< 5 km/s span) cannot separate
    topocentric from LSR, so nothing is promoted."""
    ratios = 1 - np.array([40.7, 40.5, 40.1]) / 299792.458   # Feb 19-24 only
    carriers, _ = recurring_topocentric_carriers(_cands([1667.5553e6] * 3, ratios))
    assert carriers == ()


def test_stage4_never_propagates_negative_ghosts_back_onto_a_real_line():
    """Negative features are never propagated: their images land on the real line.

    A real line at 2000 has negative fold ghosts at 1000 and 3000; masking
    those is acceptable, but their +-throw images would mask the line.
    """
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    throw = 1000 * 1030.0
    # Line and both fold ghosts in both pols (unpolarized).
    for p in (0, 1):
        s[p][2000] += 0.16                    # real unpolarized line, in window
        s[p][1000] -= 0.08                    # its fold ghosts, outside
        s[p][3000] -= 0.08
    masks, _ = session_carrier_mask(f, s, protect, throw_hz=throw)
    assert masks[0][1000] and masks[0][3000]  # ghosts themselves may be masked
    assert not masks[0][1997:2004].any() and not masks[1][1997:2004].any()


def test_stage4_catches_a_moderate_one_pol_carrier_in_window():
    """A 6-sigma one-pol carrier (asym ~4.2 > 4) is still flagged in window."""
    f, s = _pols()
    protect = np.zeros(f.size, bool); protect[1800:2200] = True
    s[0][2050] += 0.06                        # YY only, 6 sigma: asym ~4.2
    masks, _ = session_carrier_mask(f, s, protect)
    assert masks[0][2050]


# partner-line veto -------------------------------------------------------------

from ohreduce.staged_flagging import partner_line_index, scan_channel_flags

# OH main-line rest frequencies [Hz].
R65, R67 = 1665.402e6, 1667.359e6


def _if1_axis(n=16384, df=1030.0):
    """IF1-like axis [Hz]: n channels of df centred on 1666.40 MHz (both lines)."""
    return (1666.40e6 - n / 2 * df) + np.arange(n) * df


def _chan_at(f, rest, v):
    """Channel of ``f`` nearest the line ``rest`` at radio velocity ``v`` [km/s]."""
    return int(np.argmin(np.abs(f - rest * (1 - v / 299792.458))))


def test_partner_index_maps_1667_velocity_to_1665_velocity():
    """A 1667 window channel maps to the 1665 channel at the same velocity (+-1);
    channels outside both windows map to -1."""
    f = _if1_axis()
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    c67 = _chan_at(f, R67, +3.1)
    assert abs(idx[c67] - _chan_at(f, R65, +3.1)) <= 1
    assert idx[_chan_at(f, R67, +150.0)] == -1         # outside both windows


def _if1_spectra(sigma=0.009):
    """Two-pol noise spectra on :func:`_if1_axis` (seeded)."""
    f = _if1_axis()
    rng = np.random.default_rng(7)
    return f, {0: rng.normal(0, sigma, f.size), 1: rng.normal(0, sigma, f.size)}


def _protect(f):
    """Science-window mask: +-40 km/s around either main line."""
    v65 = 299792.458 * (R65 - f) / R65
    v67 = 299792.458 * (R67 - f) / R67
    return (np.abs(v65) <= 40) | (np.abs(v67) <= 40)


def test_stage4_partner_veto_keeps_a_real_line_and_flags_a_carrier():
    """Two-line IF: a line seen at 1665 AND 1667 is kept; a lone spike is flagged.

    The carrier is in one pol only here, but the partner rule ignores
    polarization -- what condemns it is the missing 1665 counterpart.
    """
    f, s = _if1_spectra()
    prot = _protect(f)
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    # Real line at +3.1 km/s in both lines and pols; carrier at +5.2 km/s.
    line67, line65 = _chan_at(f, R67, 3.1), _chan_at(f, R65, 3.1)
    carrier = _chan_at(f, R67, 5.2)
    # The real line and its partner appear in both pols; the carrier does not.
    for p in (0, 1):
        s[p][line67 - 1:line67 + 2] += 0.16       # real line, 1667
        s[p][line65 - 1:line65 + 2] += 0.09       # its 1665 partner
    s[0][carrier] += 0.09                         # carrier, 10 sigma, no partner
    masks, cand = session_carrier_mask(f, s, prot, partner_idx=idx)
    assert not masks[0][line67 - 2:line67 + 3].any()
    assert not masks[0][line65 - 2:line65 + 3].any()
    assert masks[0][carrier]


def test_scan_level_flags_an_in_window_spike_but_not_a_confirmed_bright_line():
    """Stage 2b: a 10-sigma unconfirmed in-window spike is flagged per scan;
    an MBM 40-like line confirmed by its partner (~4 sigma) is not."""
    f = _if1_axis()
    prot = _protect(f)
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    y = np.random.default_rng(42).normal(0, 0.03, f.size)   # one 10-minute scan
    line67, line65 = _chan_at(f, R67, 3.1), _chan_at(f, R65, 3.1)
    y[line67] += 0.25; y[line65] += 0.12          # MBM 40-like: ~8 and ~4 sigma
    spike = _chan_at(f, R67, -13.0)
    y[spike] += 0.3                               # 10 sigma, no partner
    fl = scan_channel_flags(y, prot, idx)
    assert fl[spike] and not fl[line67]


# stage 5 --------------------------------------------------------------------

from ohreduce.staged_flagging import epoch_groups, topocentric_stack


def test_epoch_groups_split_on_frame_shift():
    """Sessions split into epochs by frame shift; every session lands in one group.

    Group order is by shift, so the -40 km/s cluster is first; the assert
    accepts either end to stay agnostic about sort direction.
    """
    vs = {"s01": -39.8, "s02": -40.1, "s07": -40.3, "s10": -36.6,
          "s16": -27.6, "s18": -27.9, "s23": -20.3}
    g = epoch_groups(vs, tol_kms=1.0)
    assert ["s01", "s02", "s07"] == sorted(g[0]) or sorted(g[-1]) == ["s01", "s02", "s07"]
    assert any(sorted(x) == ["s16", "s18"] for x in g)
    assert all(len(x) >= 1 for x in g) and sum(len(x) for x in g) == len(vs)


def test_topocentric_stack_lifts_a_weak_fixed_carrier_above_threshold():
    """16 sessions with a 3-sigma carrier at a fixed topocentric frequency stack
    to > 8 sigma (ideal sqrt(16) * 3 = 12), despite sub-channel axis offsets."""
    rng = np.random.default_rng(3)
    ref = 1.660e9 + np.arange(4000) * 1030.0
    axes, spec = [], []
    # Each member: axis offset by up to +-400 Hz, carrier in its nearest channel.
    for k in range(16):                         # 16 session spectra, tiny axis offsets
        f = ref + rng.uniform(-400, 400)
        y = rng.normal(0, 0.01, f.size)
        y[np.argmin(np.abs(f - ref[2000]))] += 0.03   # 3 sigma per session
        axes.append(f); spec.append(y)
    st = topocentric_stack(ref, axes, spec)
    # Significance against the stack's own MAD sigma.
    from ohreduce.baseline import mad_sigma
    z = st / mad_sigma(st[300:3700])
    assert z[1999:2002].max() > 8


def test_topocentric_stack_does_not_inflate_channels_with_partial_coverage():
    """A channel covered by one member only must not be judged as an N-member one."""
    # Mask edges: members sit a fraction of a channel off the reference grid, so
    # interpolation across their NaN runs leaves ONE member finite beside the
    # mask.  A -3 sigma value there must not read as a -3*sqrt(N) sigma carrier
    # against the full-stack MAD (found by the birdie audit, 2026-09-17).
    rng = np.random.default_rng(5)
    ref = 1.660e9 + np.arange(4000) * 1030.0
    axes, spec = [], []
    # 16 members, each offset by a fraction of a channel except the reference.
    for k in range(16):
        f = ref + (0.0 if k == 0 else rng.uniform(-500, -100))
        y = rng.normal(0, 0.01, f.size)
        y[2001:2005] = np.nan                   # the same carrier masked in every member
        # Only the reference member carries the -3 sigma edge value.
        if k == 0:
            y[2000] = -0.03                      # reference member, -3 sigma at the edge
        axes.append(f); spec.append(y)
    st = topocentric_stack(ref, axes, spec)
    from ohreduce.baseline import mad_sigma
    z = st / mad_sigma(st[300:3700])
    assert abs(z[2000]) < 5


# scan quality -----------------------------------------------------------------

from ohreduce.staged_flagging import bad_scans_by_delay, scan_delay_ratio


def test_delay_ratio_is_near_the_floor_for_noise_and_large_for_wander():
    """White noise gives a ratio ~1; an 8 km/s baseline ripple gives > 3.

    An 8 km/s period is ~45 kHz, i.e. a delay of ~22 us, inside the default
    5-35 us band.
    """
    f = _if1_axis()
    rng = np.random.default_rng(9)
    y = rng.normal(0, 0.03, f.size)
    quiet = scan_delay_ratio(f, y, (R65, R67))
    # Add a sinusoidal wander in 1667 velocity.
    v = 299792.458 * (R67 - f) / R67
    wavy = y + 0.02 * np.sin(2 * np.pi * v / 8.0)            # 8 km/s wander
    loud = scan_delay_ratio(f, wavy, (R65, R67))
    assert 0.5 < quiet < 2.0
    assert loud > 3.0


def test_delay_ratio_barely_moves_for_a_bright_narrow_line():
    """A bright narrow line in the core (|v| < 10 km/s) does not change the ratio
    at all, because the core never enters the fit or the FFT."""
    f = _if1_axis()
    y = np.random.default_rng(10).normal(0, 0.03, f.size)
    base = scan_delay_ratio(f, y, (R65, R67))
    for rest, amp in ((R67, 0.17), (R65, 0.09)):              # MBM 40 per scan, both lines
        c = _chan_at(f, rest, 3.1)
        y[c - 1:c + 2] += amp * np.array([0.5, 1.0, 0.5])
    assert np.isclose(scan_delay_ratio(f, y, (R65, R67)), base)   # core never enters


def test_bad_scans_by_delay_uses_an_absolute_threshold():
    """Strictly above max_ratio=3 flags; NaN (no usable wings) never flags."""
    assert list(bad_scans_by_delay([1.2, 3.5, np.nan, 2.9])) == [False, True, False, False]


# two-channel matched filter, cluster fill, global catalogue ----------------------

from ohreduce.staged_flagging import _cluster_fill, global_carrier_catalogue


def test_stage4_catches_a_carrier_split_between_two_channels():
    """A carrier split 5+5 sigma over two channels is missed by k=1, caught by k=2.

    The flagged candidate row must be a two-channel (nchan == 2) one.
    """
    f, s = _if1_spectra()
    prot = _protect(f)
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    c = _chan_at(f, R67, 5.2)
    s[0][c] += 0.045                               # 10 sigma total, 5 sigma per channel
    s[0][c + 1] += 0.045
    # Single-channel test only vs the default (1, 2) kernels.
    single, _ = session_carrier_mask(f, s, prot, partner_idx=idx, kernels=(1,))
    both, cand = session_carrier_mask(f, s, prot, partner_idx=idx)
    assert not single[0][c:c + 2].any()            # the old single-channel test misses it
    assert both[0][c] and both[0][c + 1]
    assert (cand[cand.flagged].nchan == 2).any()


def test_two_channel_filter_still_keeps_a_real_line():
    """The k=2 filter must not break the partner veto for a 3-channel real line."""
    f, s = _if1_spectra()
    prot = _protect(f)
    idx = partner_line_index(f, (R65, R67), (-40.0, 40.0))
    l67, l65 = _chan_at(f, R67, 3.1), _chan_at(f, R65, 3.1)
    # 3-channel real line in both main lines and both pols.
    for p in (0, 1):
        s[p][l67 - 1:l67 + 2] += 0.16
        s[p][l65 - 1:l65 + 2] += 0.09
    masks, _ = session_carrier_mask(f, s, prot, partner_idx=idx)
    assert not masks[0][l67 - 3:l67 + 4].any() and not masks[1][l65 - 3:l65 + 4].any()


def test_cluster_fill_masks_a_dense_comb_whole_but_not_isolated_flags():
    """Five flags with gaps <= 8 fill 100..126 grown by 1 (99..127);
    isolated flags at 900 and 1500 are left alone."""
    m = _cluster_fill([100, 104, 111, 118, 126, 900, 1500], 2000, max_gap=12, min_count=4, grow=1)
    assert m[99:128].all() and not m[128] and not m[98]
    assert not m[900] and not m[1500]


def test_global_catalogue_needs_recurrence_or_a_stage5_stack():
    """A frequency enters the catalogue if flagged in >= 2 sessions or by stage 5.

    Rows: a pair 800 Hz apart from s01/s02 (recurs -> both members kept as
    separate entries), a stage-5 row (qualifies alone), a one-session row
    (rejected) and an unflagged row (ignored).  Entries carry no session
    restriction.
    """
    df = 1030.0
    c = pd.DataFrame(dict(
        freq_hz=[1667.5553e6, 1667.5561e6, 1668.1397e6, 1666.0e6, 1666.0e6 + 900],
        flagged=[True, True, True, True, False],
        sessions=[frozenset(["s01"]), frozenset(["s02"]), frozenset(["s01", "s02", "s03"]),
                  frozenset(["s05"]), frozenset(["s06"])],
        stage5=[False, False, True, False, False]))
    cat, table = global_carrier_catalogue(c, df)
    centres = np.array([e[0] for e in cat])
    assert np.any(np.abs(centres - 1667.5553e6) < 300) and np.any(np.abs(centres - 1667.5561e6) < 300)
    assert np.any(np.abs(centres - 1668.1397e6) < 300)          # stage 5 alone suffices
    assert not np.any(np.abs(centres - 1666.0e6) < 2000)        # one session, not recurring
    assert all(len(e) == 2 for e in cat)                        # masked in every session


def test_highpass_does_not_create_plateaus_beside_a_masked_run():
    """NaN runs are bridged by interpolation, not the global median.

    A masked run inside a +0.4 local offset must not make its neighbours
    look like a plateau (the global-median fill gave ~40 sigma there).
    """
    from ohreduce.staged_flagging import _highpass
    y = np.full(4000, 0.1) + RNG.normal(0, 0.01, 4000)
    y[1500:2500] += 0.4                       # local pre-baseline offset, far from the global median
    y[1900:1960] = np.nan                     # a masked run inside it
    hp = _highpass(y, 41)
    # 40 channels either side of the masked run.
    near = np.r_[1860:1900, 1960:2000]
    assert np.nanmax(np.abs(hp[near])) < 0.06  # < 6 sigma; the global fill gave ~40 sigma
    assert np.isnan(hp[1900:1960]).all()


# stage 6 -- targeted waterfall re-test of catalogued carriers ------------------

from ohreduce.staged_flagging import carrier_waterfall_flags


def _wf6(ndump=120, nchan=2048, sigma=0.05, seed=11):
    """Seeded [ndump, nchan] waterfall (cosine bandpass ~10 K + noise) and sigma."""
    rng = np.random.default_rng(seed)
    bandpass = 10.0 + 2.0 * np.cos(np.linspace(0, 3, nchan))
    return bandpass[None, :] + rng.normal(0, sigma, (ndump, nchan)), sigma


def test_waterfall_retest_excises_a_bursty_carrier_without_masking_the_channel():
    """Bursty carrier: its 3 burst dumps are excised and the channel is kept."""
    wf, s = _wf6()
    wf[40:43, 900] += 8 * s                       # 3 of 120 dumps
    dump, steady, z = carrier_waterfall_flags([wf], [900])
    assert dump[0][40:43, 0].all()                # those dumps flagged
    assert dump[0][:, 0].sum() <= 6               # and almost nothing else
    assert not steady[0]                          # channel kept for the session


def test_waterfall_retest_masks_the_channel_for_a_steady_carrier():
    """Weak steady carrier (1.5 sigma/dump): no bursts, channel masked as steady."""
    wf, s = _wf6(seed=12)
    wf[:, 900] += 1.5 * s                         # 1.5 sigma in EVERY dump (~16 sigma averaged)
    dump, steady, z = carrier_waterfall_flags([wf], [900])
    assert steady[0] and z[0] > 5
    assert dump[0][:, 0].mean() < 0.1             # no burst to excise


def test_waterfall_retest_leaves_an_absent_carrier_alone():
    """No carrier: not steady, |z| < 3, and only the ~0.3% false-positive dumps."""
    wf, s = _wf6(seed=13)
    dump, steady, z = carrier_waterfall_flags([wf], [900])
    assert not steady[0] and abs(z[0]) < 3
    assert dump[0][:, 0].sum() <= 3               # ~0.3% false positives at 3 sigma


def test_waterfall_retest_pools_scans_and_pols_for_the_steady_decision():
    """The steady test pools all waterfalls of the session."""
    # A carrier too weak to stand out in one scan of 20 dumps must still be
    # caught once the scans of the session are pooled.
    wfs = []
    # Six 20-dump scans, each with the same weak steady carrier at 900.
    for k in range(6):
        wf, s = _wf6(ndump=20, seed=20 + k)
        wf[:, 900] += 1.2 * s
        wfs.append(wf)
    dump, steady, z = carrier_waterfall_flags(wfs, [900])
    assert steady[0] and z[0] > 5


# optional diagnostic: higher moments over time --------------------------------

from ohreduce.staged_flagging import waterfall_moment_flags


def test_moments_flag_sparse_bursts_that_stage2_misses():
    """5 of 120 dumps at 6 sigma: invisible to stage 2's 7-sigma cut, caught by
    the moment test, and the burst cells are exactly the ones excised."""
    wf, s = _wf6(seed=31)
    burst = [10, 31, 55, 80, 97]
    wf[burst, 700] += 6 * s                       # 5 of 120 dumps at 6 sigma
    assert not waterfall_channel_mask(wf)[:, 700].any()   # stage 2 is blind to it
    out = waterfall_moment_flags([wf])
    assert out["channels"][700]
    assert set(np.flatnonzero(out["cell_masks"][0][:, 700])) == set(burst)


def test_moments_ignore_a_steady_carrier_and_a_steady_line():
    """A steady offset changes only the mean, not skew/kurtosis: never flagged."""
    wf, s = _wf6(seed=32)
    wf[:, 900] += 1.5 * s                         # steady carrier
    wf[:, 1200:1260] += 0.3 * s                   # steady broad line
    out = waterfall_moment_flags([wf])
    assert not out["channels"][900]
    assert not out["channels"][1200:1260].any()


def test_moments_have_few_false_positives_on_noise():
    """Pure noise: at most 2 channels and 10 cells flagged at nsigma=5."""
    wf, s = _wf6(seed=33)
    out = waterfall_moment_flags([wf])
    assert out["channels"].sum() <= 2
    assert sum(m.sum() for m in out["cell_masks"]) <= 10


def test_moments_pool_scans_and_skip_masked_cells():
    """Bursts too sparse per scan are found after pooling 4 scans; NaN cells
    (removed upstream) are excluded from the per-channel count n."""
    wfs = []
    # Four 30-dump scans with sparse bursts and some removed cells.
    for k in range(4):
        wf, s = _wf6(ndump=30, seed=40 + k)
        wf[[3, 17], 600] += 6 * s                 # two bursts per 30-dump scan
        wf[:5, 1500] = np.nan                     # cells removed upstream
        wfs.append(wf)
    out = waterfall_moment_flags(wfs)
    assert out["channels"][600]
    assert out["n"][1500] == 4 * 25


def test_stage2_unchanged_by_residual_refactor():
    """Pins stage 2 behaviour after it was split into _stage2_residual: a
    20-sigma cell and a 3x-noisier channel are still flagged."""
    wf, s = _wf6(seed=34)
    wf[50, 300] += 20 * s
    wf[:, 800] += np.random.default_rng(1).normal(0, 3 * s, wf.shape[0])
    m = waterfall_channel_mask(wf)
    assert m[50, 300] and m[:, 800].all()
