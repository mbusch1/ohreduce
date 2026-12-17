"""Staged RFI flagging on the topocentric axis, before any frame conversion.

You normally do not call these functions yourself: set
``cfg.staged_flagging=True`` and run ``calibrate.reduce_session``, which
runs every stage in order (the two-pass recipe is in the
:mod:`ohreduce.calibrate` docstring).  Per-stage settings go in
``cfg.staged_params``, one kwargs dict per stage.

Usage::

    import dataclasses
    cfg = dataclasses.replace(cfg, staged_flagging=True, staged_params={
        "stage2": {"nsigma_cell": 7.0},            # waterfall_channel_mask
        "stage6": {"max_burst_frac": 0.5},         # carrier_waterfall_flags
        "moments": {"excise": False},              # opt-in diagnostic stage
    })

Four stages, each at the level where its target is visible:

  1. per integration  -- whole dumps that are outliers (``calibrate.detect_bad_dumps``,
                         unchanged): bursty broadband RFI.
  2. per channel, on the waterfall -- :func:`waterfall_channel_mask`: single
                         (dump, channel) cells far off their channel's own time
                         behaviour, and channels whose temporal scatter is
                         anomalous.  Catches intermittent narrowband RFI.  A
                         STEADY carrier is invisible here (~1 sigma per dump) and
                         a steady astronomical line is removed with each
                         channel's time median, so neither is touched.
  3. average          -- :func:`masked_weighted_average`, radiometer-weighted,
                         honouring the stage-1/2 masks cell by cell (dysh flag
                         rules do not survive the frequency-switch fold reliably).
  4. per channel, on the session average -- :func:`session_carrier_mask`:
     narrow
                         channels far above a high-passed baseline.  This is where
                         a steady carrier finally stands out, and it must happen
                         while the axis is still topocentric: after LSR conversion
                         and cross-session averaging a carrier is smeared across
                         channels and diluted.  Inside the protected science
                         window a feature is flagged only if it is POLARIZATION-
                         ASYMMETRIC (thermal OH is unpolarized in XX/YY); a
                         symmetric in-window feature is kept as possible sky and
                         recorded as a candidate.

Candidates from every session feed :func:`recurring_topocentric_carriers`,
which promotes a symmetric in-window feature to a carrier only if it recurs at
a FIXED topocentric frequency across sessions whose topocentric-to-LSR shifts
differ enough to tell the two frames apart -- the one test that separates a
carrier from a real line that happens to be equally bright in both pols.

As actually wired in ``calibrate._reduce_staged`` (2026-10 review note; the
list above is the original four-stage design):

  1   calibrate.detect_bad_dumps                  whole dumps, per scan/pol
  2   waterfall_channel_mask                      cells/channels, per scan/pol
  2b  scan_channel_flags                          in-window spikes, per scan avg
  2c  scan_delay_ratio + bad_scans_by_delay       drop wandering scans (opt-in)
  2m  waterfall_moment_flags                      sparse bursts (opt-in)
  6   carrier_waterfall_flags                     re-test global catalogue
  3   dysh ScanBlock.timeaverage (NOT masked_weighted_average, which has no
      caller in the package)
  4   session_carrier_mask                        in two-line IFs the in-window
                                                  rule is the partner-line veto
  5   epoch_groups + topocentric_stack + session_carrier_mask, across sessions
      (calibrate.stage5_epoch_carriers); global_carrier_catalogue builds the
      stage-6 catalogue.  recurring_topocentric_carriers is likewise unused
      by the package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .baseline import mad_sigma

# Speed of light [km/s]; used for radio-convention velocity <-> frequency.
C_KMS = 299792.458


# --------------------------------------------------------------------------
# Stage 2 -- per channel on one scan's folded waterfall
# --------------------------------------------------------------------------


def _stage2_residual(wf, run_size=31, edge_frac=0.06):
    """Stage-2 normalised residual of one waterfall:
    ``(z, sigma_chan, sigma_ref)``.

    Each channel's time median is subtracted, then each dump's median across
    channels; ``z`` is that residual over the running median (``run_size``
    channels) of the channels' robust temporal sigma.

    Parameters: ``wf`` [ndump, nchan] calibrated waterfall (K; NaN = already
    flagged), ``run_size`` running-median width in channels, ``edge_frac``
    fraction of channels at each band edge excluded from the per-dump median.
    Returns ``z`` [ndump, nchan] (dimensionless), ``sigma_chan`` [nchan] each
    channel's MAD sigma over time (K) and ``sigma_ref`` [nchan] its running
    median across channels (K).  Shared by stage 2 and the moment diagnostic
    so both see exactly the same normalisation.
    """
    # Usable (non-edge) channel range: the band edges roll off and would bias
    # the per-dump median.
    nchan = wf.shape[1]
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)
    # Remove the time-steady part of every channel (bandpass, steady lines AND
    # steady carriers), then the per-dump broadband level (gain wobble), so
    # only time-variable structure is left.
    r = wf - np.nanmedian(wf, axis=0)[None, :]
    r = r - np.nanmedian(r[:, lo:hi], axis=1)[:, None]
    # Each channel's robust temporal scatter, and a smooth reference for it
    # from its neighbours: a channel that flickers inflates its own sigma, so
    # its cells are judged against the neighbours' sigma instead.  NaN sigmas
    # (fully flagged channels) are filled so the median filter stays defined.
    s = np.asarray(mad_sigma(r, axis=0), float).ravel()
    ref = median_filter(
        np.nan_to_num(s, nan=np.nanmedian(s)), size=run_size, mode="nearest"
    )
    # Normalise; a zero reference (noise-free channels) gives inf/NaN quietly.
    with np.errstate(invalid="ignore", divide="ignore"):
        z = r / ref[None, :]
    return z, s, ref


def waterfall_channel_mask(
    wf, nsigma_cell=7.0, nsigma_chan=6.0, run_size=31, edge_frac=0.06
):
    """Boolean mask [ndump, nchan] of cells to drop from one scan's waterfall.

    Each channel's time median is subtracted (removing the bandpass, any steady
    line AND any steady carrier -- both are stage 4's business), then each
    dump's median across channels (broadband gain wobble).  A cell is flagged
    when it lies more than ``nsigma_cell`` times the REFERENCE temporal sigma
    from zero -- the running median (``run_size`` channels) of the neighbouring
    channels' robust temporal sigmas, not the channel's own (a flickering
    channel would otherwise hide behind its own inflated scatter); a whole
    channel is flagged when its own temporal sigma is an outlier against that
    reference (a channel that flickers).  Band edges (``edge_frac`` of the
    channels at each end) are left alone.

    ``wf`` is the [ndump, nchan] calibrated waterfall in K, NaN where stage 1
    already removed a dump.  Called per scan and pol by
    ``calibrate._reduce_staged``.  Fewer than 4 dumps: nothing is flagged.
    """
    # Too few dumps for a meaningful time median / MAD: flag nothing.
    wf = np.asarray(wf, float)
    ndump, nchan = wf.shape
    mask = np.zeros(wf.shape, bool)
    # Fewer than 4 dumps: return the all-False mask.
    if ndump < 4:
        return mask
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)
    z, s, ref = _stage2_residual(wf, run_size, edge_frac)
    # Whole-channel test: how far each channel's temporal sigma sits ABOVE its
    # neighbours' reference, in units of the robust spread of that excess.
    # One-sided: an unusually quiet channel is not RFI.
    dev = s - ref
    spread = float(mad_sigma(dev[lo:hi]))
    chan_bad = np.zeros(nchan, bool)
    # Zero/NaN spread (flat or fully flagged band): flag no whole channel.
    if np.isfinite(spread) and spread > 0:
        chan_bad[lo:hi] = dev[lo:hi] > nsigma_chan * spread
    # Single-cell test (either sign), never at the band edges.
    cell_bad = np.abs(z) > nsigma_cell
    cell_bad[:, :lo] = False
    cell_bad[:, hi:] = False
    mask |= cell_bad
    mask[:, chan_bad] = True
    return mask


# --------------------------------------------------------------------------
# Optional stage 2s -- SumThreshold on the stage-2 residual (Offringa+ 2010)
# --------------------------------------------------------------------------


def _window_hits(v, M, thr, axis):
    """Bool, same shape as ``v``: samples covered by a length-``M`` window
    along ``axis`` whose sum exceeds ``thr * M`` in absolute value (either
    sign)."""
    v = np.moveaxis(v, axis, -1)
    n = v.shape[-1]
    c = np.concatenate(
        [np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, axis=-1)], axis=-1
    )
    S = c[..., M:] - c[..., :-M]  # windows starting at 0..n-M
    hit = (np.abs(S) > thr * M).astype(float)
    # a sample is covered by a hit window if any of the M windows ending
    # on or after it (and starting on or before it) hit
    h = np.concatenate(
        [np.zeros(hit.shape[:-1] + (1,)), np.cumsum(hit, axis=-1)], axis=-1
    )
    idx = np.arange(n)
    hi = np.minimum(idx, n - M) + 1  # last window start covering idx, +1
    lo = np.maximum(idx - M + 1, 0)  # first window start covering idx
    cov = (h[..., hi] - h[..., lo]) > 0
    return np.moveaxis(cov, -1, axis)


def sumthreshold_mask(
    wf,
    prior=None,
    chi1=7.0,
    rho=1.5,
    sizes_freq=(1, 2, 4, 8, 16, 32, 64),
    sizes_time=(1, 2, 4, 8),
    run_size=31,
    edge_frac=0.06,
):
    """SumThreshold (Offringa et al. 2010, MNRAS 405, 155) on one scan's
    stage-2 residual: cells to drop, [ndump, nchan] bool.

    The waterfall is normalised exactly as in stage 2
    (:func:`_stage2_residual`: channel time median and dump median removed,
    divided by the neighbouring channels' temporal sigma), so steady lines and
    carriers are invisible here. For each window length M (along frequency,
    then along time) a run of M samples is flagged when its mean exceeds
    ``chi1 / rho**log2(M)`` in absolute value; already-flagged samples count at
    that threshold with their own sign (NaN counts 0), so a burst's wings are
    picked up next to its core.
    M = 1 is stage 2's single-cell cut at the same ``chi1``.  This finds
    moderate RFI that is extended in frequency or time -- e.g. 30 channels at
    1.5 sigma -- below stage 2's per-cell cut.

    ``prior``: cells already flagged (e.g. the stage-2 mask); ``wf`` in K, NaN
    = stage-1 dumps.  Band edges (``edge_frac``) are never flagged.  Fewer
    than 4 dumps: nothing is flagged.  Returns the SumThreshold mask (it
    includes ``prior``).
    """
    wf = np.asarray(wf, float)
    ndump, nchan = wf.shape
    flag = (
        np.zeros(wf.shape, bool)
        if prior is None
        else np.asarray(prior, bool).copy()
    )
    if ndump < 4:
        return flag
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)
    z, _, _ = _stage2_residual(wf, run_size, edge_frac)
    finite = np.isfinite(z)
    zz = np.where(finite, z, 0.0)
    for axis, sizes in ((1, sizes_freq), (0, sizes_time)):
        for M in sizes:
            if M > wf.shape[axis]:
                break
            thr = chi1 / rho ** np.log2(M)
            v = np.where(flag & finite, np.sign(zz) * thr, zz)
            new = _window_hits(v, M, thr, axis) & finite
            new[:, :lo] = False
            new[:, hi:] = False
            flag |= new
    return flag


# --------------------------------------------------------------------------
# Optional diagnostic -- higher moments of each channel over time
# --------------------------------------------------------------------------


def _dagostino_skew_z(g1, n):
    """Approximately N(0,1) score of sample skewness ``g1`` from ``n`` samples.

    D'Agostino (1970) transform, as in ``scipy.stats.skewtest``.  ``g1`` is
    the biased sample skewness m3 / m2**1.5; ``g1`` and ``n`` broadcast
    ([nchan] arrays in practice).  Invalid ``n`` (< 3) gives NaN silently.
    """
    # Every step can hit log/sqrt of a negative or a division by zero for
    # small n; those channels are dropped later by the ``ok`` mask.
    n = np.asarray(n, float)
    # Silence log/sqrt/0-division warnings for small n; NaN is dropped later.
    with np.errstate(invalid="ignore", divide="ignore"):
        y = g1 * np.sqrt((n + 1) * (n + 3) / (6.0 * (n - 2)))
        beta2 = (
            3.0
            * (n * n + 27 * n - 70)
            * (n + 1)
            * (n + 3)
            / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
        )
        w2 = -1 + np.sqrt(2 * (beta2 - 1))
        delta = 1 / np.sqrt(0.5 * np.log(w2))
        alpha = np.sqrt(2.0 / (w2 - 1))
        # Guard the exact-zero case before the asinh-type log below.
        y = np.where(y == 0, 1e-12, y)
        return delta * np.log(y / alpha + np.sqrt((y / alpha) ** 2 + 1))


def _anscombe_kurt_z(b2, n):
    """Approximately N(0,1) score of Pearson kurtosis ``b2`` from ``n``
    samples.

    Anscombe & Glynn (1983) transform, as in ``scipy.stats.kurtosistest``.
    ``b2`` is the Pearson (NOT excess) kurtosis m4 / m2**2, so a Gaussian
    gives ~3.  Broadcasts like :func:`_dagostino_skew_z`; invalid ``n``
    (< 4) gives NaN silently.
    """
    # Expected value and variance of b2 under normality, then the cube-root
    # transform that makes its long right tail approximately Gaussian.
    n = np.asarray(n, float)
    # Silence warnings for small n (< 4 gives NaN, dropped by the caller).
    with np.errstate(invalid="ignore", divide="ignore"):
        e = 3.0 * (n - 1) / (n + 1)
        var = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
        x = (b2 - e) / np.sqrt(var)
        sb1 = (
            6.0
            * (n * n - 5 * n + 2)
            / ((n + 7) * (n + 9))
            * np.sqrt(6.0 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
        )
        a = 6.0 + 8.0 / sb1 * (2.0 / sb1 + np.sqrt(1 + 4.0 / sb1**2))
        t1 = 1 - 2 / (9.0 * a)
        # Signed cube root: ``den`` can be negative for very low kurtosis.
        den = 1 + x * np.sqrt(2 / (a - 4.0))
        t2 = np.sign(den) * np.cbrt((1 - 2 / a) / np.abs(den))
        return (t1 - t2) / np.sqrt(2 / (9.0 * a))


def waterfall_moment_flags(
    waterfalls,
    nsigma=5.0,
    excise_nsigma=3.5,
    run_size=31,
    edge_frac=0.06,
    min_dumps=20,
):
    """Channels whose time behaviour is non-Gaussian: sparse bursts below stage
    2.

    Stage 2 works on robust (MAD) statistics on purpose, which makes it blind
    to a channel that carries a few moderate bursts -- e.g. 3 dumps of 120 at
    4-5 sigma never reach its 7-sigma cell cut and barely move the channel's
    MAD.  Such a channel has positive skew and excess kurtosis.  Here each
    waterfall (cells already removed by stages 1-2 set to NaN) is normalised
    exactly as in stage 2, the surviving cells of all waterfalls are pooled per
    channel, and the channel's skew and excess kurtosis over time are scored
    after Gaussianising transforms (D'Agostino 1970 for skew, Anscombe &
    Glynn 1983 for kurtosis -- sample kurtosis at N~100 has a long right tail
    that a raw median/MAD score turns into false positives), against the
    EMPIRICAL spread across channels (median/MAD): on GBT data that null is
    ~1.3x wider than the Gaussian sqrt(6/N), sqrt(24/N).

    A steady carrier or line only shifts the mean and is invisible here (stage
    4 and 6 handle those).  On pure noise the largest
    score over ~1800 channels is ~3.6 (4.3 worst of 30 trials), hence
    ``nsigma=5``.  For one-sided bursts skew is the more sensitive of the two
    (3 dumps of 120 at 5 sigma: median z_skew 5.0, z_kurt 4.3).  On AGBT25A_129
    (2026-10-14) after stages 1-2, the channels it finds are mostly stage-6
    catalogue carriers and almost none leaves a >3 sigma residual in the
    session average -- so this is a diagnostic, off by default
    (``staged_params={"moments": {...}}`` turns it on).

    Skew is tested two-sided (``|z_skew| > nsigma``), kurtosis one-sided
    (only heavy tails).  Channels need at least ``min_dumps`` finite cells
    over all waterfalls and must lie inside the non-edge range; with fewer
    than 10 such channels no score is computed and nothing is flagged.
    ``waterfalls`` must be non-empty and share nchan; a waterfall with < 4
    dumps contributes nothing.

    Returns a dict: ``channels`` (bool [nchan]), ``z_skew`` and ``z_kurt``
    ([nchan] robust scores), ``n`` (cells per channel), and ``cell_masks`` --
    per input waterfall, the cells of flagged channels beyond ``excise_nsigma``
    (the burst dumps), for callers that choose to excise them.
    """
    # Normalise every waterfall exactly as stage 2 does; waterfalls too short
    # for a time median contribute only NaN (no cells) to the pool.
    wfs = [np.asarray(w, float) for w in waterfalls]
    nchan = wfs[0].shape[1]
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)
    zs = [
        (
            _stage2_residual(w, run_size, edge_frac)[0]
            if w.shape[0] >= 4
            else np.full(w.shape, np.nan)
        )
        for w in wfs
    ]
    # Pool all scans (and pols, if the caller passes them) along the time
    # axis, and take each channel's central moments over its finite cells.
    Z = np.vstack(zs)
    n = np.isfinite(Z).sum(0).astype(float)
    # Fully flagged channels give 0/0 moments; let them become NaN quietly.
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(Z, 0)
        d = Z - mu
        m2 = np.nanmean(d**2, 0)
        skew = np.nanmean(d**3, 0) / m2**1.5
        kurt = np.nanmean(d**4, 0) / m2**2 - 3.0
    # Channels that may be scored: non-edge, enough cells, finite moments.
    ok = np.zeros(nchan, bool)
    ok[lo:hi] = True
    ok &= (n >= min_dumps) & np.isfinite(skew) & np.isfinite(kurt)

    def _robust(x):
        """Score ``x`` [nchan] against its median/MAD over the ``ok`` channels.

        Uses the EMPIRICAL null across channels rather than the Gaussian
        one (real data are ~1.3x wider).  NaN outside ``ok``; all-NaN when
        fewer than 10 channels are usable or the spread is zero.
        """
        # Too few channels for a stable median/MAD: no scores at all.
        out = np.full(nchan, np.nan)
        # Fewer than 10 scorable channels: leave every score NaN.
        if ok.sum() < 10:
            return out
        med = np.median(x[ok])
        sig = float(mad_sigma(x[ok]))
        # Zero/NaN spread across channels: scores stay NaN, nothing is flagged.
        if np.isfinite(sig) and sig > 0:
            out[ok] = (x[ok] - med) / sig
        return out

    # Gaussianise skew and kurtosis per channel (kurtosis transform wants the
    # Pearson value, hence +3), then score each against the other channels.
    z_skew = _robust(_dagostino_skew_z(skew, n))
    z_kurt = _robust(_anscombe_kurt_z(kurt + 3.0, n))
    chans = ok & (
        (np.nan_to_num(z_kurt) > nsigma)
        | (np.abs(np.nan_to_num(z_skew)) > nsigma)
    )
    # For the flagged channels only, mark the individual burst cells (beyond
    # excise_nsigma in the stage-2 normalisation) in each input waterfall, so
    # the caller can excise the bursts and keep the channel.
    cell_masks = []
    # One cell mask per input waterfall, in input order (aligned with zs).
    for z in zs:
        m = np.zeros(z.shape, bool)
        m[:, chans] = np.abs(np.nan_to_num(z[:, chans])) > excise_nsigma
        cell_masks.append(m)
    return dict(
        channels=chans,
        z_skew=z_skew,
        z_kurt=z_kurt,
        n=n,
        cell_masks=cell_masks,
    )


# --------------------------------------------------------------------------
# Stage 6 -- targeted re-test of a catalogued carrier, on the waterfall
# --------------------------------------------------------------------------


def _dump_column_z(wf, cols, hp_size=41, edge_frac=0.06):
    """[ndump, len(cols)] high-passed amplitude at ``cols``, per dump, in its
    own sigma.

    The high pass is SPECTRAL -- each dump minus its own running median across
    channels.  Never temporal: a channel's time median IS the steady carrier
    this has to measure (that blindness is what stage 2 is for).

    ``wf`` is one [ndump, nchan] waterfall (K, NaN = flagged); ``cols`` are
    integer channel indices; ``hp_size`` is the running-median width in
    channels.  Each dump is divided by the MAD sigma of its own high-passed
    spectrum over the non-edge channels, so the output is per-dump
    significance.  Dumps with fewer than half their channels finite, or a
    flagged cell at a column, give NaN there.
    """
    wf = np.asarray(wf, float)
    n = wf.shape[1]
    lo, hi = int(edge_frac * n), int((1 - edge_frac) * n)
    idx = np.arange(n)
    out = np.full((wf.shape[0], len(cols)), np.nan)
    # One dump at a time: each dump has its own bandpass level and noise.
    for i, row in enumerate(wf):
        # Mostly-flagged dump (stage 1 removed it): leave its row NaN.
        ok = np.isfinite(row)
        # Fewer than half the channels finite: the dump was removed upstream.
        if ok.sum() < n // 2:
            continue
        # Bridge NaN cells by linear interpolation before the running median
        # (same reason as _highpass); the NaN cells themselves stay NaN in hp.
        hp = row - median_filter(
            np.interp(idx, idx[ok], row[ok]), size=hp_size, mode="nearest"
        )
        s = float(mad_sigma(hp[lo:hi]))
        # A dump with zero/NaN high-pass sigma keeps its NaN row.
        if np.isfinite(s) and s > 0:
            out[i] = hp[cols] / s
    return out


def carrier_waterfall_flags(
    waterfalls,
    cols,
    nsigma_dump=3.0,
    nsigma_steady=3.0,
    hp_size=41,
    edge_frac=0.06,
    max_burst_frac=0.5,
):
    """Re-test catalogued carrier channels where their time structure is
    visible.

    A carrier found anywhere in the survey is a *candidate* everywhere, but
    masking it in every session costs 7-17% of the channels inside the
    integration window once a position's sessions are combined (each session's
    topocentric mask lands at a different LSR velocity).  Most of those
    maskings are of nothing: at a catalogued frequency the median session shows
    0.77 sigma.  So each session re-tests the channel itself, at
    ``nsigma_dump``/``nsigma_steady`` rather than the 6 sigma of a blind search
    -- the frequency is known, so only ~1800 channels are tested instead of
    ~32000, and the false-positive cost is ~0.3% of dumps.

    Two verdicts per channel, because the carriers come in two kinds
    (measured 2026-09-17, ``carrier_time_structure.py``):

      * bursty (median 3 dumps of 120 at 4.3 sigma) -- the flagged dumps are
        excised and the channel is KEPT for the session.
      * steady (per-dump ~0.8 sigma, f_eff ~0.84; 24 of 25 strong carriers
        inside 1664.5-1668.5 MHz) -- no dump stands out, so the channel is
        masked for the session.  Column-flagging a steady carrier on the
        waterfall is the same statistic as masking the channel: its column
        mean IS the session average.

    ``waterfalls`` is every scan (and pol) of one session/source/IF: the steady
    test pools them, so a carrier too weak in one scan is still caught.
    ``cols`` are integer channel indices on the shared topocentric axis.
    Both tests are two-sided (a negative fold ghost counts too).

    A column is steady when the dumps left after burst excision still sum to
    ``nsigma_steady``, OR when more than ``max_burst_frac`` of its finite
    dumps are flagged (a "burst" lasting most of the session is a strong
    steady carrier, or a real line).  The second rule keeps the verdict
    monotonic in strength: before 2026-11-24 a carrier above ~5 sigma per
    dump had every dump excised and came out NOT steady (review A-B1).
    Steady columns are decided as whole channels, so their dump masks are
    cleared: calibrate's line guard can then spare a real line there,
    which dump-by-dump excision used to bypass.

    Returns ``(dump_masks, steady, z_steady)``: a [ndump_i, len(cols)] bool per
    input waterfall, and per column a bool and a pooled significance: of the
    surviving dumps, or of all finite dumps for majority-flagged columns.
    """
    # Per-dump significance at the catalogued columns; any dump beyond
    # nsigma_dump (either sign) is a burst to excise.
    cols = np.asarray(cols, int)
    zs = [_dump_column_z(wf, cols, hp_size, edge_frac) for wf in waterfalls]
    dump_masks = [np.abs(np.nan_to_num(z)) > nsigma_dump for z in zs]
    # Pool every dump of every scan/pol, drop the bursts and the NaN cells,
    # and combine the rest Stouffer-style (sum / sqrt(n)): a steady carrier
    # of ~0.8 sigma per dump reaches ~9 sigma over 120 dumps.
    Z = np.vstack(zs) if zs else np.zeros((0, cols.size))
    M = np.vstack(dump_masks) if dump_masks else np.zeros((0, cols.size), bool)
    keep = np.isfinite(Z) & ~M
    n = keep.sum(axis=0)
    # Columns with no surviving dump get z_steady 0 instead of a warning.
    with np.errstate(invalid="ignore", divide="ignore"):
        z_steady = np.where(
            n > 0,
            np.nansum(np.where(keep, Z, 0.0), axis=0)
            / np.sqrt(np.maximum(n, 1)),
            0.0,
        )
    # Majority-flagged columns: steady, scored on every finite dump.
    fin = np.isfinite(Z)
    nfin = fin.sum(axis=0)
    majority = (M & fin).sum(axis=0) > max_burst_frac * np.maximum(nfin, 1)
    majority &= nfin > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        z_all = np.nansum(np.where(fin, Z, 0.0), axis=0) / np.sqrt(
            np.maximum(nfin, 1)
        )
    z_steady = np.where(majority, z_all, z_steady)
    steady = majority | (np.abs(z_steady) >= nsigma_steady)
    # A steady column is masked (or line-guarded) as a whole channel.
    dump_masks = [dm & ~steady[None, :] for dm in dump_masks]
    return dump_masks, steady, z_steady


# --------------------------------------------------------------------------
# Stage 3 -- masked radiometer-weighted average
# --------------------------------------------------------------------------


def masked_weighted_average(waterfalls, masks, weights):
    """Average a list of scan waterfalls cell by cell, honouring masks.

    ``waterfalls`` / ``masks`` are lists of [ndump_i, nchan] arrays and
    ``weights`` a list of per-dump weight vectors (EXPOSURE / TSYS**2).
    Returns (average, per-channel summed weight); channels with no surviving
    cell are NaN.

    Not used by ``calibrate._reduce_staged``, which time-averages with dysh's
    ``ScanBlock.timeaverage`` instead.  A dump whose weight is non-finite
    or negative gets weight 0 (review A-R3: one NaN weight used to blank
    every channel).  An empty list raises ValueError.
    """
    # Nothing to average: say so instead of failing on None arithmetic.
    if len(waterfalls) == 0:
        raise ValueError(
            "masked_weighted_average needs at least one waterfall"
        )
    # Accumulate weighted sums and weights over every (dump, channel) cell
    # that is neither masked nor NaN; masked cells contribute zero weight.
    num = den = None
    # One scan at a time; each scan carries its own per-dump weights.
    for wf, m, w in zip(waterfalls, masks, weights):
        wf = np.asarray(wf, float)
        good = ~np.asarray(m, bool) & np.isfinite(wf)
        w = np.asarray(w, float)
        # Undefined (NaN/inf) or negative weight: the dump is dropped.
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        W = w[:, None] * good
        n = np.where(good, wf, 0.0) * W
        num = n.sum(0) if num is None else num + n.sum(0)
        den = W.sum(0) if den is None else den + W.sum(0)
    # Channels with no surviving weight come out NaN rather than 0/0.
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return avg, den


# --------------------------------------------------------------------------
# Partner main line: a real OH line appears in 1665 AND 1667 at one LSR
# velocity
# --------------------------------------------------------------------------


def partner_line_index(f_lsr_hz, restfreqs_hz, protect_kms):
    """For each channel, the channel where the OTHER line sits at the same LSR
    velocity.

    ``restfreqs_hz`` are the lines sharing this IF (e.g. OH 1665 and 1667).  A
    channel inside one line's protected velocity window maps to the channel of
    the other line at the same radio velocity; channels outside every window,
    or in an IF with a single line, map to -1.  The two main lines are ~350
    km/s apart in frequency, so a narrow carrier at one line's velocity has no
    counterpart at the other -- while a real line always does.

    ``f_lsr_hz`` is the LSRK sky-frequency axis [Hz] (any order).
    ``protect_kms`` is either one (lo, hi) radio-velocity window [km/s] used
    for every line, or a sequence with one (lo, hi) per entry of
    ``restfreqs_hz``, each in that line's own frame (a window with per-line
    ranges, ``cfg.line_protect_kms``; review B-4: a single global window
    disagreed with the per-line protect mask).  Returns an int array
    [nchan].  A partner frequency more than half a channel beyond either end
    of the axis maps to -1 (no partner in band; review A-R1: it used to be
    clipped to the band-edge channel, whose roll-off could then "confirm" a
    carrier).  Raises ValueError when per-line ranges do not match the lines.
    """
    f = np.asarray(f_lsr_hz, float)
    out = np.full(f.size, -1, int)
    # The veto needs exactly two lines (1665 + 1667); otherwise no partner.
    rest = list(restfreqs_hz)
    # One (lo, hi) for all lines, or one per line in that line's own frame.
    pk = np.asarray(protect_kms, float)
    if pk.ndim == 1:
        ranges = [tuple(pk)] * len(rest)
    else:
        # Per-line ranges: exactly one per line, or the map would be wrong.
        if len(pk) != len(rest):
            raise ValueError(
                "protect_kms needs one (lo, hi) per line in restfreqs_hz"
            )
        ranges = [tuple(r) for r in pk]
    # Single-line IF (or more than two lines): every channel keeps -1.
    if len(rest) != 2 or f.size < 2:
        return out
    order = np.argsort(f)
    # Half a channel of slack at each end of the band for nearest-channel
    # rounding.
    half = 0.5 * float(np.median(np.abs(np.diff(f))))
    fmin, fmax = f[order[0]] - half, f[order[-1]] + half
    # Both directions: 1665-window channels -> 1667, and 1667 -> 1665, each
    # side using its own line's protected range.
    for (a, b), (lo, hi) in zip(
        ((rest[0], rest[1]), (rest[1], rest[0])), ranges
    ):
        # Radio velocity of every channel w.r.t. line a; keep its window.
        v = C_KMS * (a - f) / a
        inwin = (v >= lo) & (v <= hi)
        fb = b * (1 - v[inwin] / C_KMS)  # partner frequency, same velocity
        # Nearest channel to fb on the (sorted) axis: compare the two
        # bracketing channels and take the closer one.
        j = np.searchsorted(f[order], fb).clip(1, f.size - 1)
        left, right = order[j - 1], order[j]
        pick = np.where(
            np.abs(f[left] - fb) <= np.abs(f[right] - fb), left, right
        )
        # Partner off the band: no partner (-1), never the band-edge channel.
        pick = np.where((fb >= fmin) & (fb <= fmax), pick, -1)
        out[np.flatnonzero(inwin)] = pick
    return out


def _partner_confirms(z, c, partner_idx, veto_nsigma, reach=1):
    """True when the partner line shows same-sign z >= veto_nsigma at c's
    velocity.

    ``z`` is the [nchan] significance spectrum, ``c`` the candidate channel,
    ``partner_idx`` from :func:`partner_line_index` (or None), and ``reach``
    the +-channels searched around the partner channel (absorbs the
    nearest-channel rounding).  False when there is no partner.
    """
    # No partner mapping, or c outside both windows: nothing can confirm it.
    if partner_idx is None or partner_idx[c] < 0:
        return False
    # Strongest partner value with the SAME sign as the candidate (a real
    # line is emission in both or absorption in both).
    j = partner_idx[c]
    zz = z[max(j - reach, 0) : j + reach + 1]
    zz = zz[np.isfinite(zz)]
    return bool(zz.size) and float(np.max(np.sign(z[c]) * zz)) >= veto_nsigma


def scan_channel_flags(
    spec,
    protect,
    partner_idx=None,
    nsigma=7.0,
    veto_nsigma=2.0,
    hp_size=41,
    edge_frac=0.06,
    return_z=False,
):
    """Channels to mask for a whole SESSION, detected on one scan's average.

    Inside the science window diffuse OH is invisible in a ~10 minute scan, so
    a narrow channel above ``nsigma`` there is RFI -- unless the partner main
    line confirms it at the same velocity (a bright line such as MBM 40 can
    reach ~6 sigma per scan).  Outside the window stages 2 and 4 already act.
    Returns a boolean channel mask; the caller masks those channels in every
    scan and pol of the session, so no level step can form in the average.

    ``spec`` [nchan] is one scan's time average (K, topocentric axis, NaN =
    masked); ``protect`` [nchan] bool marks the science windows.  The test
    is two-sided (|z| > nsigma).  This is stage 2b.  With ``return_z=True``
    returns ``(flags, z)``, z being the [nchan] significance the decision
    used (NaN where masked; zeros when the noise is unusable), for
    :func:`steady_line_veto`.
    """
    # High-pass to remove the bandpass, then express in MAD sigma over the
    # non-edge channels.
    y = np.asarray(spec, float)
    n = y.size
    lo, hi = int(edge_frac * n), int((1 - edge_frac) * n)
    hp = _highpass(y, hp_size)
    sig = float(mad_sigma(hp[lo:hi]))
    flags = np.zeros(n, bool)
    # Zero/NaN noise (spectrum fully masked or flat): flag nothing.
    if not np.isfinite(sig) or sig <= 0:
        return (flags, np.zeros(n)) if return_z else flags
    z = hp / sig
    # Candidates: in-window, non-edge, beyond nsigma; each one is flagged
    # unless the partner main line shows the same-sign signal.
    cand = np.flatnonzero(
        np.asarray(protect, bool) & (np.abs(np.nan_to_num(z)) > nsigma)
    )
    # Only non-edge candidates are tested; the band edges roll off.
    for c in cand[(cand >= lo) & (cand < hi)]:
        # Flag unless the partner main line confirms it as a real OH line.
        if not _partner_confirms(z, c, partner_idx, veto_nsigma):
            flags[c] = True
    return (flags, z) if return_z else flags


def steady_line_veto(results, steady_nsigma=None, min_frac=0.8):
    """Stage-2b union over scans, without channels that behave like a line.

    For an IF with no partner line (1612, 1720, or more than two lines) stage
    2b has no veto, so a line that reaches ``nsigma`` in a ~10 minute scan was
    masked for the whole session (review B-2).  A line is steady: it has the
    same sign and roughly the same strength in every scan and both pols.  A
    burst is not.  This drops from the union every flagged channel whose
    same-sign z reaches ``steady_nsigma`` in at least ``min_frac`` of all the
    scan averages, leaving it to stage 4 (pol asymmetry) and stage 6 (carrier
    catalogue), which judge steady features on the session average.

    ``results`` is a list of ``(flags, z)`` from :func:`scan_channel_flags`
    with ``return_z=True``, one per scan average of every pol (all on the same
    channel grid).  ``steady_nsigma`` defaults to half the smallest flagged
    |z| of each channel (a line flagged at 7 sigma in one scan is expected
    above ~3.5 sigma in the others).  Returns the boolean channel mask.
    """
    if not results:
        return np.zeros(0, bool)
    flags = np.array([np.asarray(fl, bool) for fl, _ in results])
    z = np.array([np.nan_to_num(np.asarray(zz, float)) for _, zz in results])
    union = flags.any(axis=0)
    out = union.copy()
    # Judge each channel some scan flagged.
    for c in np.flatnonzero(union):
        zc = z[:, c]
        hit = flags[:, c]
        # Sign of the flagged feature: that of its strongest flagged scan.
        sgn = np.sign(zc[hit][np.argmax(np.abs(zc[hit]))])
        thr = (
            steady_nsigma
            if steady_nsigma is not None
            else 0.5 * float(np.min(np.abs(zc[hit])))
        )
        # Steady: same sign and above thr in at least min_frac of the scans.
        if np.mean(sgn * zc >= thr) >= min_frac:
            out[c] = False
    return out


# --------------------------------------------------------------------------
# Scan quality -- window-scale baseline wander in a scan average
# --------------------------------------------------------------------------


def scan_delay_ratio(
    f_lsr_hz,
    spec,
    restfreqs_hz,
    halfwin_kms=40.0,
    core_kms=10.0,
    order=4,
    band_us=(5.0, 35.0),
    floor_min_us=100.0,
):
    """Window-scale delay power of a scan average, relative to its own white
    floor.

    For each line in the IF, an order-``order`` polynomial is fitted over the
    two WINGS (``core_kms`` <= |v| <= ``halfwin_kms`` about LSR 0) and each wing
    is transformed separately (Blackman-Harris), so a line in the core can
    never enter the metric -- an MBM 40-strength OH line only ~3 channels wide
    otherwise pushes power to low delay and flags every one of its scans.  No
    gap is interpolated.  The ratio is <P> over ``band_us`` (the integration-
    window scale) divided by <P> above ``floor_min_us`` (channel noise),
    each power first averaged over the two wings; the maximum over lines is
    returned.

    On AGBT26A_482 (1054 scans) the full-segment version had median 1.39,
    95th percentile 3.1 and 99th 81: a tail of scans whose baseline wanders on
    the window scale, the source of the excess scatter of W.

    ``f_lsr_hz`` [nchan] LSRK frequency axis [Hz], ``spec`` [nchan] scan
    average (K), ``restfreqs_hz`` the lines in the IF.  Delays are in
    microseconds (1/Hz * 1e6).  Returns NaN when no line has usable wings
    (>= 64 finite wing channels, each wing >= 32 channels, >= 90% finite).
    This is stage 2c, consumed by :func:`bad_scans_by_delay`.
    """
    from scipy.signal.windows import blackmanharris

    f = np.asarray(f_lsr_hz, float)
    y = np.asarray(spec, float)
    worst = np.nan
    # One ratio per line in the IF; the worst one represents the scan.
    for rest in restfreqs_hz:
        # Wing channels: inside the half-window but outside the line core,
        # finite only -- the core (where the line is) never enters the fit.
        v = C_KMS * (rest - f) / rest
        wing = (
            (np.abs(v) >= core_kms)
            & (np.abs(v) <= halfwin_kms)
            & np.isfinite(y)
        )
        # Too few finite wing channels for a stable polynomial fit: skip line.
        if wing.sum() < 64:
            continue
        # One low-order polynomial across both wings removes the bandpass
        # slope/curvature, so what is left is wander on smaller scales.
        x = v[wing] / halfwin_kms
        coef = np.polyfit(x, y[wing], order)
        dnu = float(np.median(np.abs(np.diff(f))))
        pb, pf = [], []
        # Each wing is a contiguous segment; transform them separately so the
        # gap over the core is never bridged.
        for side in (v <= -core_kms, v >= core_kms):
            sel = side & (np.abs(v) <= halfwin_kms)
            o = np.argsort(v[sel])
            vv, yy = v[sel][o], y[sel][o]
            r = yy - np.polyval(coef, vv / halfwin_kms)
            # Skip a wing that is short or more than 10% masked; fill the few
            # NaN channels linearly so the FFT is defined.
            good = np.isfinite(r)
            # Short or >10% masked wing: its power is not measured.
            if r.size < 32 or good.mean() < 0.9:
                continue
            idx = np.arange(r.size)
            r[~good] = np.interp(idx[~good], idx[good], r[good])
            # Windowed power spectrum vs delay [us]: the integration-window
            # band and the high-delay white-noise floor.
            w = blackmanharris(r.size)
            p = np.abs(np.fft.rfft((r - r.mean()) * w)) ** 2
            tau = np.fft.rfftfreq(r.size, d=dnu) * 1e6
            b = (tau >= band_us[0]) & (tau < band_us[1])
            fl = tau >= floor_min_us
            # Use the wing only if both delay ranges hold at least one bin.
            if b.any() and fl.any():
                pb.append(p[b].mean())
                pf.append(p[fl].mean())
        # Ratio of wing-averaged band power to wing-averaged floor power.
        if not pb or np.mean(pf) <= 0:
            continue
        ratio = float(np.mean(pb) / np.mean(pf))
        worst = ratio if not np.isfinite(worst) else max(worst, ratio)
    return worst


def bad_scans_by_delay(ratios, max_ratio=3.0):
    """Scans whose window-scale delay ratio exceeds ``max_ratio`` (NaN never
    flags).

    ``ratios`` is one :func:`scan_delay_ratio` value per scan, in scan order;
    returns a bool array of the same length (True = drop the scan).  The
    threshold is absolute, not relative to the session's own distribution.
    """
    r = np.asarray(ratios, float)
    return np.isfinite(r) & (r > max_ratio)


# --------------------------------------------------------------------------
# Stage 4 -- per channel on the session average, both pols together
# --------------------------------------------------------------------------


def _highpass(y, size):
    """``y`` minus its running median; masked (NaN) channels stay NaN.

    NaN runs are filled by LINEAR INTERPOLATION from their finite neighbours
    before the running median, never with the global median: pre-baseline
    session spectra sit hundreds of mK off their global median locally, so a
    global fill dragged the running median beside every masked run and made
    its neighbours look like 8-12 sigma plateaus.  Each round of masking then
    created new detections (found 2026-09-17 by the birdie audit).

    ``y`` is a [nchan] spectrum (any units), ``size`` the running-median
    width in channels.  All-NaN input returns all-NaN.  Also used by
    ``calibrate._line_guard``.
    """
    # Nothing finite to interpolate from: the whole result is masked.
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    # All channels masked: there are no neighbours to interpolate from.
    if not ok.any():
        return np.full(y.shape, np.nan)
    # Interpolate across NaN runs only for the median filter; subtracting
    # from the original y keeps those channels NaN in the output.
    i = np.arange(y.size)
    fill = np.interp(i, i[ok], y[ok])
    return y - median_filter(fill, size=size, mode="nearest")


def _cluster_fill(mask_idx, nchan, max_gap=12, min_count=4, grow=1):
    """Spans to mask whole: runs of >= ``min_count`` flags, gaps <=
    ``max_gap``.

    A dense comb of RFI (e.g. s08 XX at 1667.64-1667.75 MHz, alternating
    +-10-15 sigma over ~70 kHz) is flagged channel by channel, but the channels
    between the flags stay at 8-12 sigma: once their neighbours are masked the
    high-pass baseline shifts and they no longer reach threshold.  Masking the
    whole span is the only clean answer.

    ``mask_idx`` are flagged channel indices (duplicates allowed), ``nchan``
    the spectrum length; returns a bool [nchan] covering each qualifying run
    from its first to its last flagged channel, grown by ``grow`` channels.
    A gap is the index difference between consecutive flagged channels.
    """
    # Fewer flags in total than one cluster needs: nothing to fill.
    idx = np.unique(np.asarray(mask_idx, int))
    out = np.zeros(nchan, bool)
    # Too few flags overall for even one cluster: return all False.
    if idx.size < min_count:
        return out
    # Walk the sorted flags; a gap wider than max_gap (or the end) closes the
    # current run, which is filled whole if it holds enough flags.
    start = 0
    # k runs one past the last flag so that the final run is closed too.
    for k in range(1, idx.size + 1):
        # Gap wider than max_gap, or end of the flags: the current run ends
        # here.
        if k == idx.size or idx[k] - idx[k - 1] > max_gap:
            # Enough flags in the run: mask it from first to last flag, grown.
            if k - start >= min_count:
                out[max(idx[start] - grow, 0) : idx[k - 1] + grow + 1] = True
            start = k
    return out


def _is_fold_image(
    f,
    z,
    f0,
    k,
    throw_hz,
    df,
    reach,
    ratio,
    neg_nsigma,
    masked=None,
    z_wide=None,
):
    """True when the positive feature at ``f0`` is a wiggle of a fold ghost.

    A strong carrier comb leaves a NEGATIVE ghost one throw away; high-passing
    that ghost turns its weaker channels -- the gaps between the teeth -- into
    positive excursions, which are flagged like any feature.  They are images,
    and a fold image has no images of its own.  The test, both within ``reach``
    channels (the high-pass half-window, since that is the scale on which the
    wiggle was defined):

      * a parent one throw away: ``ratio`` times stronger than the feature, or
        already masked by an earlier stage (``masked``: NaN on input -- in
        ``calibrate._reduce_staged`` these are the stage-2b channels and any
        channel masked in every dump.  Stage-6 STEADY carriers are not NaN
        yet when stage 4 runs (they join the union afterwards), so they are
        caught by the ``ratio`` test instead);
      * the negative ghost itself beside the feature: a channel at or below
        ``-neg_nsigma`` in ``z_wide``, the significance against a baseline
        several high-pass windows wide (inside a broad ghost block the narrow
        high-pass re-centres on the block and hides that it is negative).  A
        real carrier never sits inside its own ghost, so a carrier that merely
        has a stronger neighbour one throw away is still propagated.

    ``z`` is the signed single-channel significance.

    Units: ``f`` [nchan] topocentric axis [Hz], ``f0`` the feature centre
    [Hz], ``k`` its width in channels, ``throw_hz`` the frequency-switch
    throw [Hz], ``df`` the channel width [Hz].  ``masked`` is a bool [nchan]
    (any NaN in the window counts as a masked parent, whatever masked it;
    review A-R5 kept deliberately: every NaN reaching stage 4 is itself an
    RFI flag, and the negative-ghost condition must hold as well).
    """
    # Condition 1: the feature must sit beside a strongly NEGATIVE region
    # (the ghost); without that it is a real carrier and is propagated.
    zn = z if z_wide is None else z_wide
    near = np.abs(f - f0) <= (reach + 0.5 * k) * df
    # No channel near the feature reaches -neg_nsigma: not a ghost wiggle.
    if not near.any() or float(np.min(zn[near])) > -neg_nsigma:
        return False
    # Strength of the feature itself, to compare against a possible parent.
    own_sel = np.abs(f - f0) <= (0.5 * k + 0.5) * df
    own = float(np.max(np.abs(z[own_sel]))) if own_sel.any() else 0.0
    # Condition 2: a parent one throw away (either side) that is masked or
    # at least ``ratio`` times stronger.  Off-band throws are skipped.
    for d in (-throw_hz, throw_hz):
        sel = np.abs(f - (f0 + d)) <= (reach + 0.5 * k) * df
        # Parent position falls off the band: no parent on this side.
        if not sel.any():
            continue
        # Parent already masked upstream (NaN on input): this is a fold image.
        if masked is not None and masked[sel].any():
            return True
        # Parent at least ratio times stronger than the feature: a fold image.
        if float(np.max(np.abs(z[sel]))) >= ratio * own > 0:
            return True
    return False


def session_carrier_mask(
    freq_hz,
    spec_by_pol,
    protect,
    nsigma=6.0,
    nsigma_protect=4.0,
    asym_nsigma=4.0,
    hp_size=41,
    grow=1,
    edge_frac=0.06,
    throw_hz=None,
    partner_idx=None,
    nsigma_partner=6.0,
    veto_nsigma=3.0,
    kernels=(1, 2),
    cluster_gap=12,
    cluster_min=4,
    ghost_ratio=1.0,
    asym_frac=0.0,
):
    """Stage-4 masks for one (session, source, IF), plus a candidate table.

    ``spec_by_pol`` maps plnum -> session-average spectrum on the shared
    topocentric ``freq_hz`` axis; ``protect`` is a boolean channel mask of the
    science windows (every line in the IF).  Outside ``protect`` any channel
    above ``nsigma`` (either sign) is flagged.  Inside it a channel above
    ``nsigma_protect`` is flagged only when its pol exceeds the other pol by
    ``asym_nsigma`` combined sigma -- an unpolarized line never does (measured:
    |asym| <= 1.3 on 38+45's 16-sigma OH lines).  That test is absolute, so a
    bright line with an ordinary XX/YY gain mismatch g crosses it once its
    single-pol significance exceeds ~asym_nsigma*sqrt(2)/g (~110 sigma at 5%;
    review B-1).  ``asym_frac`` > 0 adds a relative test: the pols must also
    differ by at least that fraction of this pol's feature ((this - other) /
    this, signed); 0 (the default) keeps the absolute test alone.  Flagged
    channels are grown by
    ``grow`` and, when ``throw_hz`` is given, the fold images at +-throw of the
    POSITIVE flagged features are masked too.  Negative features are never
    propagated: they are usually fold images themselves, and the images of a
    real line's negative ghosts land back on the real line.  Nor is a positive
    feature propagated when it is a wiggle of a fold ghost
    (:func:`_is_fold_image`: a ``ghost_ratio``-times stronger or already-masked
    parent one throw away, and the negative ghost beside it, both within the
    high-pass half-window) -- a fold image has no images of its own --
    propagating it masked clean sky two throws from the carrier (s19 M31-5,
    1665.7-1665.96 MHz, 2026-10-14).

    Where the IF carries two main lines (``partner_idx`` from
    :func:`partner_line_index`), the in-window rule is instead: flag above
    ``nsigma_partner`` unless the partner line shows same-sign signal of at
    least ``veto_nsigma`` at the same LSR velocity.  That keeps a real line of
    any polarization state and flags a carrier however it is polarized.

    Every test runs on each matched-filter width in ``kernels`` (sums of that
    many adjacent channels, with their own MAD sigma): a carrier that falls
    between two channels puts half its peak in each and, on the single-channel
    test alone, went undetected up to ~15 sigma total (injection-measured).
    Runs of at least ``cluster_min`` flagged channels, consecutive flags at
    most ``cluster_gap`` channels apart, are masked whole
    (:func:`_cluster_fill`; ``cluster_min=0`` disables it).

    The ghost test always uses the single-channel z, whatever ``kernels``
    holds.  A k-channel box counts as in-window when any of its channels is
    protected; its partner is that of its first channel that has one.  Units:
    ``freq_hz`` [Hz], spectra in K (NaN = masked), ``throw_hz`` [Hz]; all sigma
    thresholds are dimensionless.  Also run on the stage-5 epoch stacks by
    ``calibrate.stage5_epoch_carriers``.

    Returns (masks {plnum: bool array}, candidates DataFrame with freq_hz,
    plnum, nchan, z, asym, in_protect, partner_z, flagged).
    """
    # Shared set-up: non-edge range, a high-passed copy of each pol, and the
    # in-window threshold (partner rule in a two-line IF, else asymmetry).
    f = np.asarray(freq_hz, float)
    nchan = f.size
    protect = np.asarray(protect, bool)
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)
    pols = sorted(spec_by_pol)
    hp = {p: _highpass(spec_by_pol[p], hp_size) for p in pols}
    has_partner = partner_idx is not None and np.any(
        np.asarray(partner_idx) >= 0
    )
    thr_in = nsigma_partner if has_partner else nsigma_protect
    masks = {p: np.zeros(nchan, bool) for p in pols}
    flagged_idx = {p: [] for p in pols}
    rows = []
    # Single-channel z per pol for the fold-ghost test, computed whatever
    # ``kernels`` holds (review A-R4: it used to exist only when 1 was a
    # kernel, so kernels=(2,) silently switched the ghost test off).
    z1 = {}
    # One z spectrum per pol, from that pol's own MAD sigma (zeros if
    # unusable).
    for p in pols:
        s1 = float(mad_sigma(hp[p][lo:hi]))
        z1[p] = (
            np.nan_to_num(hp[p] / s1)
            if np.isfinite(s1) and s1 > 0
            else np.zeros(nchan)
        )
    # Channels NaN on input (masked upstream, e.g. by stage 6): the ghost
    # test treats these as an already-masked parent.
    was_nan = {
        p: ~np.isfinite(np.asarray(spec_by_pol[p], float)) for p in pols
    }
    # Wide-baseline significance (8x the high-pass window) for the ghost
    # test: inside a broad negative ghost block the narrow high-pass
    # re-centres on the block, so only a wide baseline shows it is negative.
    z_wide = {}
    # Only needed when fold images are propagated and the ghost test is on.
    if throw_hz and ghost_ratio:
        # Wide-baseline z per pol; all zeros when its sigma is unusable.
        for p in pols:
            hw = _highpass(spec_by_pol[p], 8 * hp_size + 1)
            sw = float(mad_sigma(hw[lo:hi]))
            z_wide[p] = (
                np.nan_to_num(hw / sw)
                if np.isfinite(sw) and sw > 0
                else np.zeros(nchan)
            )
    # One pass per matched-filter width k (box sums of k adjacent channels).
    for k in kernels:
        # Box-filter each pol and normalise by the box's own MAD sigma (a
        # k-channel sum has its own noise, including channel correlations).
        box, sig, z = {}, {}, {}
        # Box sum, its sigma and its z for each pol at this kernel width.
        for p in pols:
            b = (
                hp[p]
                if k == 1
                else np.convolve(hp[p], np.ones(k), mode="full")[k - 1 :]
            )
            box[p] = b  # box[p][c] = sum of channels c..c+k-1
            sig[p] = float(mad_sigma(b[lo:hi]))
            z[p] = (
                b / sig[p]
                if np.isfinite(sig[p]) and sig[p] > 0
                else np.full(nchan, np.nan)
            )
        # Box start c is "in window" when ANY of its k channels is protected
        # (review A-N3: the threshold used protect[c] alone, so a box
        # straddling a window edge got the out-of-window rule's threshold
        # but the in-window flag rule, without its partner).
        pbox = (
            np.convolve(protect.astype(int), np.ones(k, int), mode="full")[
                k - 1 :
            ]
            > 0
            if k > 1
            else protect
        )
        for p in pols:
            # No usable noise estimate for this pol/kernel: nothing to test.
            if not np.isfinite(sig[p]) or sig[p] <= 0:
                continue
            # Candidates: beyond thr_in inside the windows, beyond nsigma
            # outside, either sign; the box must lie wholly in the non-edge
            # range.  The threshold is chosen by protect[c] (box start).
            az = np.abs(np.nan_to_num(z[p]))
            cand = np.flatnonzero(np.where(pbox, az > thr_in, az > nsigma))
            cand = cand[(cand >= lo) & (cand < hi - (k - 1))]
            others = [q for q in pols if q != p]
            for c in cand:
                # Polarization asymmetry: this pol minus the other, in combined
                # sigma, signed so that "this pol stronger" is positive.  NaN
                # when there is no other pol (or it is masked there).
                asym = np.nan
                # Asymmetry needs a second pol; the first other pol is the
                # comparison.
                if others:
                    q = others[0]
                    den = np.hypot(sig[p], sig[q])
                    # Zero/NaN combined sigma: asym stays NaN (never
                    # polarized).
                    if np.isfinite(den) and den > 0:
                        asym = (box[p][c] - box[q][c]) / den * np.sign(z[p][c])
                inside = bool(pbox[c])
                pz = np.nan
                # Partner of the box: that of its first channel that has one
                # (for a box straddling a window edge, the in-window channel).
                pj = -1
                if inside and has_partner:
                    pin = np.asarray(partner_idx)[c : c + k]
                    pin = pin[pin >= 0]
                    pj = int(pin[0]) if pin.size else -1
                if pj >= 0:
                    # Two-line IF, in window: flag unless the partner line
                    # shows same-sign signal >= veto_nsigma within +-k
                    # channels of the partner channel.
                    j = pj
                    win = z[p][max(j - k, 0) : j + k + 1]
                    win = win[np.isfinite(win)]
                    pz = (
                        float(np.max(np.sign(z[p][c]) * win))
                        if win.size
                        else np.nan
                    )
                    flag = not (np.isfinite(pz) and pz >= veto_nsigma)
                else:
                    # Outside the windows: always flag.  In window without a
                    # partner: flag only a clearly polarized feature.
                    polarized = np.isfinite(asym) and asym > asym_nsigma
                    # Relative test (opt-in): the pol difference must also be a
                    # real fraction of the feature, not a gain mismatch.
                    if polarized and asym_frac > 0 and others:
                        q = others[0]
                        frac = (
                            (box[p][c] - box[q][c])
                            * np.sign(z[p][c])
                            / max(abs(box[p][c]), 1e-30)
                        )
                        polarized = bool(
                            np.isfinite(frac) and frac >= asym_frac
                        )
                    flag = (not inside) or polarized
                # Mask the box grown by ``grow`` on both sides; remember the
                # flagged channels for the cluster fill.
                if flag:
                    masks[p][max(c - grow, 0) : c + k + grow] = True
                    flagged_idx[p].extend(range(c, c + k))
                # Every candidate, flagged or kept, goes into the table (stage
                # 5 / the global catalogue cluster these rows later).
                rows.append(
                    dict(
                        freq_hz=float(f[c : c + k].mean()),
                        plnum=p,
                        nchan=k,
                        z=float(z[p][c]),
                        asym=float(asym),
                        in_protect=inside,
                        partner_z=pz,
                        flagged=bool(flag),
                    )
                )
    # Dense combs: mask whole spans so the gaps between teeth cannot leak.
    if cluster_min:
        # Fill each pol's dense flag runs separately.
        for p in pols:
            masks[p] |= _cluster_fill(
                flagged_idx[p], nchan, cluster_gap, cluster_min, grow
            )
    # Fold images: a carrier present in both FS phases leaves copies at
    # +-throw.  Propagate only POSITIVE flagged features, and not those that
    # are themselves wiggles of a fold ghost.
    if throw_hz and rows:
        df = np.median(np.abs(np.diff(f)))
        pos = pd.DataFrame(rows)
        pos = pos[pos.flagged & (pos.z > 0)]
        # Each positive flagged feature: its pol, centre [Hz] and width k.
        for p, f0, k in zip(pos.plnum, pos.freq_hz, pos.nchan):
            # A wiggle of a fold ghost has no images of its own: do not
            # propagate.
            if ghost_ratio and _is_fold_image(
                f,
                z1[p],
                f0,
                k,
                throw_hz,
                df,
                hp_size // 2,
                ghost_ratio,
                nsigma,
                was_nan[p],
                z_wide.get(p),
            ):
                continue
            # Mask (grow + k/2) channels either side of each image centre.
            for d in (-throw_hz, throw_hz):
                masks[p] |= np.abs(f - (f0 + d)) <= (grow + 0.5 * k) * df
    return masks, pd.DataFrame(
        rows,
        columns=[
            "freq_hz",
            "plnum",
            "nchan",
            "z",
            "asym",
            "in_protect",
            "partner_z",
            "flagged",
        ],
    )


# --------------------------------------------------------------------------
# Across sessions -- symmetric in-window candidates that recur topocentrically
# --------------------------------------------------------------------------


def recurring_topocentric_carriers(
    candidates,
    tol_hz=4e3,
    min_sessions=3,
    min_vframe_span_kms=5.0,
    frame_ratio=0.3,
    halfwidth_pad_hz=2e3,
):
    """Promote recurring, topocentric-fixed candidates to carriers.

    ``candidates`` has one row per candidate with columns session, freq_hz
    (topocentric) and lsr_ratio (f_lsr / f_topo for that session).  Candidates
    are clustered in topocentric frequency; a cluster is a carrier when it
    spans at least ``min_sessions`` sessions, those sessions' frame shifts span
    at least ``min_vframe_span_kms``, and its topocentric spread is below
    ``frame_ratio`` times its LSR spread (a real line does the opposite).

    Clustering is single-linkage: consecutive sorted frequencies closer than
    ``tol_hz`` [Hz] join one cluster, so a cluster can be wider than
    ``tol_hz``.  Each carrier's half-width is half its topocentric spread
    plus ``halfwidth_pad_hz``.  Not called by the package itself (the
    pipeline uses stage 5/6 instead).

    Returns a tuple of (center_hz, halfwidth_hz, sessions) entries in the
    ``ProjectConfig.rfi_topo_hz`` format, and the cluster table.
    """
    # No candidates at all (even a bare DataFrame without columns, review
    # A-N4): no carriers and an empty cluster table.
    if candidates.empty:
        return (), pd.DataFrame()
    c = candidates.sort_values("freq_hz").reset_index(drop=True)
    # Single-linkage clustering along the sorted topocentric frequencies.
    groups, cur = [], [0]
    # A step above tol_hz between sorted neighbours starts a new cluster.
    for i in range(1, len(c)):
        # Within tol_hz of the previous frequency: same cluster.
        if c.freq_hz[i] - c.freq_hz[i - 1] <= tol_hz:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    out, rows = [], []
    for g in groups:
        # Spread of the cluster in both frames: a carrier is tight in topo
        # and smeared in LSR, a real line the reverse.  vspan says whether
        # the sessions' frame shifts differ enough to tell them apart.
        d = c.loc[g]
        f_lsr = d.freq_hz * d.lsr_ratio
        vspan = float((d.lsr_ratio.max() - d.lsr_ratio.min()) * C_KMS)
        topo = float(d.freq_hz.max() - d.freq_hz.min())
        lsr = float(f_lsr.max() - f_lsr.min())
        n = int(d.session.nunique())
        ok = (
            n >= min_sessions
            and vspan >= min_vframe_span_kms
            and topo < frame_ratio * max(lsr, 1e-9)
        )
        rows.append(
            dict(
                center_hz=float(d.freq_hz.median()),
                n_sessions=n,
                vframe_span_kms=vspan,
                topo_spread_hz=topo,
                lsr_spread_hz=lsr,
                carrier=ok,
            )
        )
        # Carriers become session-restricted rfi_topo_hz entries.
        if ok:
            out.append(
                (
                    float(d.freq_hz.median()),
                    topo / 2 + halfwidth_pad_hz,
                    frozenset(d.session.unique()),
                )
            )
    return tuple(out), pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 5 -- sessions stacked in topocentric frequency, within epoch groups
# --------------------------------------------------------------------------


def epoch_groups(vshift_by_session, tol_kms=1.0):
    """Group sessions whose topocentric-to-LSR shifts agree within +-tol_kms.

    Within a group the frequency <-> LSR-velocity mapping is effectively fixed
    (e.g. Feb 2026: 0.9 km/s spread, ~5 kHz), so a stack there is coherent for
    a carrier AND for a real line -- which keeps the partner-line veto valid.
    Returns a list of lists of session names, ordered by shift.

    ``vshift_by_session`` maps session name -> shift [km/s].  Groups are
    greedy: a group starts at its lowest shift and takes every session up to
    2 * ``tol_kms`` above it.  A session with a non-finite shift is put in a
    group of its own, after the others: its mapping is unknown, so it can
    be stacked with nothing (review A-R2: a NaN used to merge groups,
    depending on dict order).
    """
    # Unknown shifts: one singleton group each, in input order, at the end.
    bad = [[s] for s, v in vshift_by_session.items() if not np.isfinite(v)]
    items = sorted(
        ((s, v) for s, v in vshift_by_session.items() if np.isfinite(v)),
        key=lambda kv: kv[1],
    )
    groups, cur, lo = [], [], None
    # Walk sessions in shift order; close the group once a session lies more
    # than 2*tol above the group's first (lowest) shift.
    for s, v in items:
        # Shift too far above the group's lowest: close the current group.
        if cur and v - lo > 2 * tol_kms:
            groups.append(cur)
            cur = []
        # A new group's first session sets its reference (lowest) shift.
        if not cur:
            lo = v
        cur.append(s)
    # Close the last open group.
    if cur:
        groups.append(cur)
    return groups + bad


def topocentric_stack(ref_hz, axes_hz, spectra, hp_size=41, edge_frac=0.06):
    """Inverse-variance mean of high-passed spectra on a reference topocentric
    axis.

    Each input is high-passed on its own axis (removing its bandpass), weighted
    by 1/sigma^2 from its own MAD, and interpolated onto ``ref_hz``.  NaN
    (masked) channels carry no weight.  This is a DETECTOR: the stack is never
    a data product, and nothing is converted to LSR from it.

    Each channel is scaled by sqrt(weight / median weight), so the stack has
    uniform noise and one MAD sigma applies everywhere.  Without it, a channel
    beside a mask -- where interpolation leaves only the on-grid member finite
    -- carries single-member noise but is judged against the N-member sigma:
    the birdie audit (2026-09-17) found -7 to -13 "sigma" stack features that
    were a -2 to -3 sigma value in one member.

    ``ref_hz`` [nref] and each of ``axes_hz`` [nchan_i] are topocentric
    frequencies [Hz]; ``spectra`` the matching [nchan_i] spectra (K).
    Returns [nref]; channels no member covers are NaN (all-NaN if no member
    has a usable sigma).  Interpolation also spreads each NaN run by up to
    one reference channel.
    """
    ref = np.asarray(ref_hz, float)
    num = np.zeros(ref.size)
    den = np.zeros(ref.size)
    for f, y in zip(axes_hz, spectra):
        # High-pass on the member's own axis and get its noise level; a
        # member without a usable sigma is skipped.
        f = np.asarray(f, float)
        hp = _highpass(y, hp_size)
        n = hp.size
        lo, hi = int(edge_frac * n), int((1 - edge_frac) * n)
        s = float(mad_sigma(hp[lo:hi]))
        # Unusable noise (flat or fully masked member): it adds no weight.
        if not np.isfinite(s) or s <= 0:
            continue
        # Interpolate onto the reference grid (np.interp needs ascending x);
        # outside the member's band, and next to its NaN runs, yi is NaN.
        o = np.argsort(f)
        yi = np.interp(ref, f[o], hp[o], left=np.nan, right=np.nan)
        good = np.isfinite(yi)
        w = 1.0 / s**2
        num[good] += w * yi[good]
        den[good] += w
    # No member had a usable sigma: the stack is all NaN.
    if not (den > 0).any():
        return np.full(ref.size, np.nan)
    # Rescale to uniform noise: the weighted mean has sigma 1/sqrt(den), so
    # multiplying by sqrt(den / median den) gives every channel the noise of
    # a typical (fully covered) channel.
    scale = np.sqrt(den / np.median(den[den > 0]))
    # Uncovered channels (den 0) become NaN without a warning.
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            den > 0, scale * num / np.where(den > 0, den, 1.0), np.nan
        )


# --------------------------------------------------------------------------
# Global catalogue -- a carrier found anywhere is masked everywhere
# --------------------------------------------------------------------------


def catalogue_stack_test(
    entries, records, nsigma=4.0, clip=5.0, hp_size=41, edge_frac=0.06
):
    """Stage 6b: which catalogued carriers are present when ALL sessions are
    stacked.

    Stage 6 re-tests each catalogue frequency in each session and masks it only
    where that session shows it.  A carrier below a session's threshold is
    still there: on Eos the unmasked catalogue channels summed over sessions
    reach |z| > 4 for 101 of 1762 frequencies (none at null channels), and on
    AGBT24B_320 for 34 (review B-6, 2026-12-08).  This stacks the evidence:
    for each entry, the high-passed single-channel z of every record at the
    channel nearest the entry centre (when within its half-width and finite),
    clipped to +-``clip`` so that one bright real line cannot carry the sum,
    combined as a Stouffer sum S = sum(z) / sqrt(n).

    ``entries`` are ``(center_hz, halfwidth_hz[, ...])`` topocentric [Hz] (the
    stage-6 catalogue); ``records`` are ``(f_topo_hz, spectrum)`` pairs, one
    per cached session average and pol (NaN = masked).  A real line is fixed in
    LSR, so across sessions it lands on a given topocentric frequency only when
    the Doppler offsets agree; spread over the whole cache its clipped
    contribution is small.  Returns a DataFrame (center_hz, halfwidth_hz, n,
    z, flagged) in entry order; ``flagged`` is |z| >= ``nsigma``.  Flagged
    entries are meant for :func:`ohreduce.calibrate.apply_recurring_carriers`.
    """
    prepared = []
    # High-pass each record once and express it in its own MAD sigma.
    for f, y in records:
        f = np.asarray(f, float)
        y = np.asarray(y, float)
        n = y.size
        lo, hi = int(edge_frac * n), int((1 - edge_frac) * n)
        hp = _highpass(y, hp_size)
        sig = float(mad_sigma(hp[lo:hi]))
        # Unusable noise (all masked or flat): the record cannot vote.
        if not np.isfinite(sig) or sig <= 0:
            continue
        z = hp / sig
        z[:lo] = np.nan
        z[hi:] = np.nan
        order = np.argsort(f)
        prepared.append((f[order], z[order]))
    rows = []
    # One Stouffer sum per catalogue entry.
    for e in entries:
        c, hw = float(e[0]), float(e[1])
        vals = []
        # Each record votes with its channel nearest the entry centre.
        for f, z in prepared:
            j = int(np.searchsorted(f, c))
            cand = [k for k in (j - 1, j) if 0 <= k < f.size]
            if not cand:
                continue
            k = min(cand, key=lambda i: abs(f[i] - c))
            if abs(f[k] - c) <= hw and np.isfinite(z[k]):
                vals.append(np.clip(z[k], -clip, clip))
        nv = len(vals)
        zs = float(np.sum(vals) / np.sqrt(nv)) if nv else np.nan
        rows.append(
            dict(
                center_hz=c,
                halfwidth_hz=hw,
                n=nv,
                z=zs,
                flagged=bool(nv and abs(zs) >= nsigma),
            )
        )
    return pd.DataFrame(
        rows, columns=["center_hz", "halfwidth_hz", "n", "z", "flagged"]
    )


def global_carrier_catalogue(
    candidates, df_hz, tol_hz=1.5e3, min_sessions=2, halfwidth_chan=1.0
):
    """Carriers to mask in EVERY session, from stage-4 and stage-5 flags.

    ``candidates`` has columns freq_hz (topocentric), flagged, and a
    ``sessions`` column holding a frozenset of the sessions that flagged it
    (one session for a stage-4 row, the whole epoch group for a stage-5 row,
    marked ``stage5=True``).  Flagged frequencies are clustered within
    ``tol_hz``; a cluster qualifies when it comes from a stage-5 stack (already
    a recurrence test) or was flagged in at least ``min_sessions`` sessions.
    Every member frequency is kept as its own entry of +-``halfwidth_chan``
    channels, so a wandering carrier is masked where it was seen rather than
    over its whole range.  A carrier below threshold in one session is still
    there: the audit of the stage 1-5 products found 5.5-5.8 sigma leftovers of
    catalogued carriers in single sessions and epoch stacks.

    ``df_hz`` is the channel width [Hz].  Member frequencies are snapped to a
    quarter-channel grid so near-duplicates (both pols, both kernels) give one
    entry.  Called by ``calibrate.build_global_catalogue``; the entries are
    re-tested per session by :func:`carrier_waterfall_flags` (stage 6).

    Returns a tuple of (center_hz, halfwidth_hz) entries (no session
    restriction) and the cluster table.
    """
    # No candidates at all (even a bare DataFrame without columns, review
    # A-N4): no carriers, empty cluster table.
    if candidates.empty:
        return (), pd.DataFrame()
    c = (
        candidates[candidates.flagged]
        .sort_values("freq_hz")
        .reset_index(drop=True)
    )
    # Nothing flagged in any session: no carriers, empty cluster table.
    if c.empty:
        return (), pd.DataFrame()
    # Single-linkage clustering of the flagged frequencies (as in
    # recurring_topocentric_carriers).
    groups, cur = [], [0]
    # A step above tol_hz between sorted neighbours starts a new cluster.
    for i in range(1, len(c)):
        # Within tol_hz of the previous frequency: same cluster.
        if c.freq_hz[i] - c.freq_hz[i - 1] <= tol_hz:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    out, rows = [], []
    for g in groups:
        # A cluster qualifies through a stage-5 stack (already a recurrence
        # test) or by being flagged in enough distinct sessions; both pols of
        # one session count as one session.
        d = c.loc[g]
        sess = frozenset().union(*d.sessions)
        from_stack = bool(
            d.get("stage5", pd.Series(False, index=d.index)).any()
        )
        ok = from_stack or len(sess) >= min_sessions
        rows.append(
            dict(
                center_hz=float(d.freq_hz.median()),
                n_members=len(d),
                n_sessions=len(sess),
                from_stage5=from_stack,
                spread_hz=float(d.freq_hz.max() - d.freq_hz.min()),
                carrier=ok,
            )
        )
        # One narrow entry per distinct member frequency (quarter-channel
        # grid), so a wandering carrier is masked only where it was seen.
        if ok:
            # Each distinct member frequency becomes its own narrow catalogue
            # entry.
            for fc in np.unique(
                np.round(d.freq_hz.to_numpy() / (0.25 * df_hz)) * 0.25 * df_hz
            ):
                out.append((float(fc), halfwidth_chan * df_hz))
    return tuple(out), pd.DataFrame(rows)
