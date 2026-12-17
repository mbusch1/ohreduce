"""
Baseline removal (stage 3), velocity-domain RFI flags, and noise estimates.

``finalize`` runs the two-pass robust polynomial baseline: provisional
baseline -> RFI channel flags -> refit excluding the RFI -> 1 km/s
products.  ``products.postbaseline_all`` calls it for every product; call
it yourself to try other orders or ridge strengths on one spectrum.

Usage::

    import pandas as pd
    from ohreduce import baseline

    d = pd.read_csv(cfg.pre_dir / "108+1_OH1667_II.csv")
    res = baseline.finalize(cfg, d.velocity_kms.values, d.Ta_K.values,
                            order=3, l2_lambda=0.0)
    res["v"], res["yclean"]      # native resolution, ascending v, flags NaN
    res["v1"], res["y1"]         # 1 km/s smoothed product
    res["rms1"]                  # robust rms at 1 km/s (K)

    sigma = baseline.mad_sigma(res["yclean"])  # the package's noise estimator

The science window
(``cfg.protect_kms``) is excluded from every fit and protected from
positive clipping, so a broad weak OH signal (the Busch et al. 2021 use
case) can never be fit away or clipped.  Keep the baseline order LOW
(default 3): a broad ~100 km/s signal is exactly what a high-order
polynomial would eat.

Every public function takes ``cfg: ProjectConfig`` as its first argument
(or explicit args, for the lower-level fitting primitives) -- no
module-level project state.

Where this sits in the pipeline:
  calibrate (stage 1, per session) -> combine (sessions/IFs/pols)
  -> products.save_prebaseline (calls stage2_channel_mask here)
  -> products.postbaseline_all (calls finalize here)
  -> analysis.* (reads the postbaseline CSVs).
All velocities are LSRK radio-convention km/s; all intensities are
antenna temperature Ta in K.

History: extracted from the AGBT19A_484 project's ``reduction/postprocess.py``
and ``reduction/pipeline.py`` (from the Nuclear Wind pipeline's
``finalize_spectrum``).
"""

from __future__ import annotations

import numpy as np
import astropy.units as u

# --------------------------------------------------------------------------
# Robust statistics helpers (verbatim from pipeline.py)
# --------------------------------------------------------------------------


def mad_sigma(x, axis=None):
    """Gaussian-equivalent sigma from the median absolute deviation.

    Parameters: ``x`` is an array of any shape (NaNs are ignored);
    ``axis`` is the reduction axis (None = whole array).  Returns
    1.4826 * MAD, which equals the standard deviation for Gaussian noise
    but is insensitive to a minority of outliers (RFI spikes, lines).
    Returns a NumPy scalar for ``axis=None``, otherwise an array with
    ``axis`` removed.  An all-NaN input gives NaN (with a RuntimeWarning).
    """
    # keepdims=True so the median broadcasts back against x along `axis`.
    med = np.nanmedian(x, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=axis)
    # 1.4826 = 1 / Phi^-1(3/4): converts a Gaussian MAD to sigma.
    return 1.4826 * mad


def velocity_kms(spec, restfreq_hz):
    """Radio-convention velocity (km/s) of a dysh Spectrum for one line.

    ``restfreq_hz`` is the line rest frequency in Hz.  The velocity is in
    whatever frame ``spec.spectral_axis`` is in -- LSRK for every spectrum
    that has been through ``set_frame("lsrk")`` (and, for averages,
    through ``dysh_compat.restore_lsrk_axis``).  The explicit
    ``doppler_radio`` equivalency overrides any doppler convention stored
    on the axis.  Returns a plain float array, one value per channel, in
    channel order (usually DEscending velocity for the GBT).
    """
    return spec.spectral_axis.to(
        u.km / u.s, equivalencies=u.doppler_radio(restfreq_hz * u.Hz)
    ).value


def protect_mask(vel, protect_kms):
    """Boolean per-channel mask of the protected velocity range(s).

    ``protect_kms`` is either one ``(lo, hi)`` window [km/s] or a sequence
    of such windows (e.g. ``ProjectConfig.protect_ranges`` of an RRL window,
    one range per C/He/H line); the mask is then their union.  Both edges
    are inclusive.  ``vel`` is a per-channel velocity array (km/s, any order).
    """
    vel = np.asarray(vel, float)
    # One (lo, hi) pair: the historical single window, same arithmetic.
    if np.ndim(protect_kms) == 1:
        lo, hi = protect_kms
        return (vel >= lo) & (vel <= hi)
    m = np.zeros(vel.shape, bool)
    # Several ranges: OR them together.
    for lo, hi in protect_kms:
        m |= (vel >= lo) & (vel <= hi)
    return m


def window_channel_index(vel, protect_kms):
    """Channel indices whose velocity lies inside the protected range(s).

    ``vel`` is a per-channel velocity array (km/s, any order);
    ``protect_kms`` is ``(lo, hi)`` or a list of such ranges (see
    :func:`protect_mask`).  Both edges are inclusive.  Returns an int index
    array (possibly empty), suitable for fancy-indexing a per-channel mask.
    """
    return np.where(protect_mask(vel, protect_kms))[0]


# --------------------------------------------------------------------------
# Ridge / robust polynomial baseline (verbatim numerical bodies from
# postprocess.py)
# --------------------------------------------------------------------------


def ridge_polyfit(x, y, order, lam):
    """Least-squares polynomial fit with L2 (ridge) penalty on the
    coefficients of the non-constant terms.

    ``x`` must be normalised to ~[-1, 1] so the penalty is scale-free.
    ``lam`` is the regularisation strength (0 = ordinary least squares);
    it is multiplied by n_points so results are insensitive to how many
    channels happen to be in the fit.  Penalising the high-order
    coefficients damps exactly the wild extrapolation across the
    protected signal gap that inflates baseline variance.
    Returns coefficients in *increasing* power order.
    """
    # Design matrix A[i, k] = x_i**k, k = 0..order (increasing powers).
    A = np.vander(np.asarray(x, float), int(order) + 1, increasing=True)
    # Penalty matrix: identity on the non-constant coefficients only.
    P = np.eye(int(order) + 1)
    P[0, 0] = 0.0  # never penalise the constant offset
    # Solve the (penalised) normal equations (A^T A + lam N P) c = A^T y.
    # With lam = 0 this is ordinary least squares; x in [-1, 1] keeps A^T A
    # well conditioned up to order ~10.
    lhs = A.T @ A + float(lam) * len(x) * P
    return np.linalg.solve(lhs, A.T @ np.asarray(y, float))


def _polyval_inc(coef, x):
    """Evaluate an increasing-power polynomial (``ridge_polyfit`` output).

    ``coef[k]`` multiplies ``x**k``; ``x`` must be normalised exactly as it
    was for the fit.  Returns an array shaped like ``x``.
    """
    return np.vander(np.asarray(x, float), len(coef), increasing=True) @ coef


def robust_baseline(
    v, y, order, protect_kms, fit_range, exclude=None, l2_lambda=0.0
):
    """Robust polynomial baseline fit OUTSIDE the protected window.

    Fits finite channels inside ``fit_range`` (km/s) but outside
    ``protect_kms`` (one (lo, hi) range or a list, see :func:`protect_mask`),
    iteratively sigma-clipping; ``exclude`` removes known
    RFI channels from the fit.  ``l2_lambda`` > 0 applies an L2 (ridge)
    penalty to the non-constant polynomial coefficients (see
    :func:`ridge_polyfit`), which suppresses spurious curvature inside
    the (unfitted) protected window at high order.
    Returns the baseline array (subtract from ``y`` for the residual).

    ``v`` (km/s) and ``y`` (K) are 1-D arrays of equal length; ``exclude``
    is an optional boolean array aligned to them.  The baseline is
    evaluated on EVERY channel of ``v`` (including the protected window,
    where it is an interpolation across the gap).  Gotcha: if fewer than
    ``order + 5`` channels are usable on the first iteration, no fit is
    made and an all-zero baseline is returned silently.
    """
    niter = 5
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    # Candidate fit channels: finite, outside the science window, inside
    # the fit range, and not excluded as RFI.  The protected window is
    # never fitted, so a broad line there cannot pull the polynomial up.
    inwin = protect_mask(v, protect_kms)
    fit = np.isfinite(y) & ~inwin & (v >= fit_range[0]) & (v <= fit_range[1])
    # Caller-supplied RFI exclusions (True = bad) also drop out of the fit.
    if exclude is not None:
        fit &= ~np.asarray(exclude, bool)

    # Map fit_range onto [-1, 1].  The SAME (cen, halfspan) are used for
    # the fit and for the evaluation below, so there is no normalisation
    # mismatch.
    cen = 0.5 * (fit_range[0] + fit_range[1])
    halfspan = 0.5 * (fit_range[1] - fit_range[0])
    x = (v - cen) / halfspan  # normalised for conditioning + ridge
    good = fit.copy()
    coef = None
    # Iterative 4-sigma clipping.  `good` is always a subset of `fit`, so
    # clipping can only DROP channels; it can never re-admit the
    # protected window or excluded RFI channels.
    for _ in range(niter):
        # Too few points left for a meaningful fit: keep the last coef.
        if good.sum() < order + 5:
            break
        coef = ridge_polyfit(x[good], y[good], order, l2_lambda)
        resid = y - _polyval_inc(coef, x)
        sig = float(mad_sigma(resid[good]))
        # A noiseless (or all-NaN) residual cannot define a clip level.
        if not np.isfinite(sig) or sig == 0:
            break
        # Symmetric clip about the residual median (not zero), so a small
        # overall offset does not bias which side gets clipped.
        good = fit & (np.abs(resid - np.nanmedian(resid[good])) < 4 * sig)

    # No successful fit -> zero baseline (see the docstring gotcha).
    base = _polyval_inc(coef, x) if coef is not None else np.zeros_like(y)
    return base


def flag_rfi_velocity(
    v,
    ysub,
    protect_kms,
    rms=None,
    nsigma=6.0,
    sigma_neg=4.5,
    nsigma_deriv=6.0,
    grow=3,
    grow_neg=8,
    noise_win=15,
    guard_win=69,
    guard_nsigma=4.0,
    flag_neg_in_protect=False,
):
    """RFI channel flagger on a baseline-subtracted spectrum.

    Policy (see Nuclear Wind template for the full rationale): the science
    window is never flagged; narrow positive spikes and derivative jumps are
    flagged only where a broad-emission guard says there is no real wide
    emission; deep narrow negatives (frequency-switched ghosts) are flagged
    everywhere outside the protected window.

    ``flag_neg_in_protect=True`` extends the deep-negative branch INTO the
    protected window: fsw RFI fold ghosts can land at science velocities
    (AGBT19A_484: 12-16 sigma polarized negative spikes at -85..-110 km/s
    in 1612/1665/1720).  Only enable for projects where real negative
    signal (absorption against continuum, anomalous satellite-line CMB
    absorption) can be excluded -- any genuine narrow absorption deeper
    than ``sigma_neg`` would be masked with it.

    Inputs: ``v`` (km/s) and ``ysub`` (K, baseline-subtracted) per channel;
    ``protect_kms`` one (lo, hi) range or a list (see :func:`protect_mask`);
    ``rms`` (K) is the off-line noise used for the negative threshold (default:
    MAD sigma of ``ysub``).  Thresholds are in sigma; ``grow``/``grow_neg``
    dilate the positive/negative flags by that many channels each side;
    ``noise_win``/``guard_win`` are median filter widths in channels.  Returns
    a boolean mask, True = flagged.
    """
    from scipy.ndimage import binary_dilation, median_filter

    ysub = np.asarray(ysub, float)
    v = np.asarray(v, float)
    n = ysub.size
    # Default noise level: robust sigma of all finite channels.
    if rms is None:
        rms = float(mad_sigma(ysub[np.isfinite(ysub)]))

    protected = protect_mask(v, protect_kms)

    # Median filters cannot take NaN: fill masked channels with the
    # spectrum median (~0 after baseline subtraction).
    filled = np.where(np.isfinite(ysub), ysub, np.nanmedian(ysub))
    # Channel-to-channel noise: sigma of the spectrum minus a short
    # (noise_win) running median, i.e. a high-pass that removes broad
    # emission and baseline ripple.  `| 1` forces an odd filter width.
    if noise_win and int(noise_win) > 1 and n > int(noise_win):
        amp_sig = float(
            mad_sigma(
                filled
                - median_filter(filled, int(noise_win) | 1, mode="nearest")
            )
        )
    else:
        amp_sig = float(rms)
    # Broad-emission guard: a long (guard_win = 69 ch ~ 12.8 km/s at 0.185 km/s
    # channels) running median picks out wide real emission.  Where it is
    # significant, positive spikes and derivative jumps are left alone,
    # because the "spikes" are then most likely line structure.
    if guard_win and int(guard_win) > 1 and n > int(guard_win):
        emission = median_filter(filled, int(guard_win) | 1, mode="nearest")
        on_emission = np.abs(emission) > guard_nsigma * amp_sig
    else:
        on_emission = np.zeros(n, bool)

    # Amplitude branches: `general` = |y| outliers against the high-pass
    # noise (vetoed on emission); `negative` = deep dips against the
    # off-line rms (fsw ghosts; never vetoed by the emission guard).
    general = np.zeros(n, bool)
    negative = np.zeros(n, bool)
    # Noise estimate usable (finite, nonzero): flag |y| outliers against it.
    if np.isfinite(amp_sig) and amp_sig > 0:
        general |= np.abs(ysub) > nsigma * amp_sig
    # Off-line rms usable: flag deep negative dips (fsw ghosts) against it.
    if np.isfinite(rms) and rms > 0:
        negative |= ysub < -sigma_neg * rms

    # Derivative branch: a narrow carrier shows as a big channel-to-channel
    # jump even when its amplitude is modest.  NaN -> 0 so a masked gap in
    # a ~0 baseline-subtracted spectrum does not itself look like a jump.
    dy = np.diff(np.nan_to_num(ysub), prepend=0.0)
    dsig = float(mad_sigma(dy))
    # Skip the derivative test if the jump scale is zero or NaN (flat data).
    if np.isfinite(dsig) and dsig > 0:
        general |= np.abs(dy) > nsigma_deriv * dsig

    # Grow the flags to catch the low-level wings of each RFI feature
    # (negatives get a wider grow: fsw ghosts have broad shoulders).
    if grow > 0 and general.any():
        general = binary_dilation(general, iterations=grow)
    # Negatives grow separately, by grow_neg, for the ghosts' broad shoulders.
    if grow_neg > 0 and negative.any():
        negative = binary_dilation(negative, iterations=grow_neg)

    # Combine: positive/derivative flags only off emission; negatives
    # everywhere.  Then apply the window protection last, so a grown flag
    # can never leak into the science window.
    mask = (general & ~on_emission) | negative
    if flag_neg_in_protect:
        # Inside the window keep only the (grown) negative flags.
        return np.where(protected, negative, mask)
    return np.where(protected, False, mask)


def smooth_decimate(v, y, target_kms=1.0):
    """Gaussian-smooth to ``target_kms`` FWHM, resample every ``target_kms``.

    The kernel FWHM is ``target_kms`` in velocity units (~5.4 native
    channels for the 0.185 km/s OH channels, i.e. sigma ~ 2.3 channels);
    the smoothed spectrum is then sampled on a uniform grid with exactly
    ``target_kms`` spacing, so adjacent output channels are separated by
    one FWHM and are statistically (nearly) independent.  NaN-aware:
    RFI-masked channels carry zero weight, and output channels with less
    than 30% effective kernel weight are NaN.

    Inputs: ``v`` (km/s, any order, assumed uniformly spaced) and ``y``
    (K).  Returns ``(grid, yg)``: the ascending output velocity grid
    (km/s), starting at min(v), and the smoothed Ta (K) on it.  Gotcha:
    the last grid point can lie up to 0.5*target_kms past max(v), where
    ``yg`` is the edge value (np.interp clamps).
    """
    from scipy.ndimage import gaussian_filter1d

    # Work in ascending velocity; the median spacing sets the kernel
    # width in channels (FWHM = 2.3548 sigma).
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    order = np.argsort(v)
    v, y = v[order], y[order]
    dv = float(np.median(np.diff(v)))
    sigma_chan = (target_kms / 2.3548) / dv

    # Normalised convolution: smooth the zero-filled data and the 0/1
    # weight separately, then divide, so masked channels contribute
    # nothing instead of pulling the average toward zero.
    good = np.isfinite(y)
    yf = np.where(good, y, 0.0)
    w = good.astype(float)
    ys = gaussian_filter1d(yf, sigma_chan, mode="nearest")
    ws = gaussian_filter1d(w, sigma_chan, mode="nearest")
    ysm = np.where(ws > 0.3, ys / np.where(ws > 0, ws, 1.0), np.nan)

    # Linear interpolation of the smoothed spectrum onto the output grid.
    grid = np.arange(v[0], v[-1] + 0.5 * target_kms, target_kms)
    yg = np.interp(grid, v, np.where(np.isfinite(ysm), ysm, np.nan))
    # Propagate NaN gaps: mark grid points whose native channel at or just
    # above the grid point (searchsorted) is NaN.  NOTE: np.interp already
    # returns NaN when either bracketing sample is NaN, so this re-mask is
    # mostly a belt-and-braces step (the original comment claimed
    # np.interp ignores NaNs; it does not).
    idx = np.clip(np.searchsorted(v, grid), 0, len(v) - 1)
    yg = np.where(np.isfinite(ysm[idx]), yg, np.nan)
    return grid, yg


def local_rebaseline(
    v,
    y,
    center_kms,
    halfwin=40.0,
    order=4,
    mask_halfwidth=None,
    nsigma=3.0,
    niter=3,
):
    """Secondary, LOCAL polynomial baseline around a known line centre.

    The global bandpass fit (``robust_baseline``) spans the whole analysis
    window and can leave residual offset/curvature local to the line.  This
    refits a low-order polynomial over ``|v - center_kms| <= halfwin`` only,
    excluding a line-core mask, and subtracts it there.  Channels outside the
    window are returned untouched, so the refinement is strictly local and
    cannot propagate into the off-line region used for rms estimates.

    ``mask_halfwidth`` defaults to a quarter of ``halfwin`` (clamped to
    [5, 20] km/s), wide enough to protect a typical line at the centre.
    NaN channels stay NaN: a masked channel must never be filled in by a fit.

    Returns a new array; the input is not modified.

    Units: ``v``, ``center_kms``, ``halfwin``, ``mask_halfwidth`` in km/s;
    ``y`` in K.  Gotcha: this function knows nothing about
    ``cfg.protect_kms``; a line much broader than 2*mask_halfwidth WILL be
    partly absorbed by the local polynomial.
    """
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    out = y.copy()

    # Fit region: inside the local window, outside the line core, finite.
    win = np.abs(v - center_kms) <= halfwin
    # No core half-width given: a quarter of the window, kept within 5-20 km/s.
    if mask_halfwidth is None:
        mask_halfwidth = float(np.clip(halfwin / 4.0, 5.0, 20.0))
    core = np.abs(v - center_kms) < mask_halfwidth

    fit = win & ~core & np.isfinite(y)
    # Not enough channels to constrain the polynomial: no-op.
    if int(fit.sum()) < order + 2:
        return out

    # x relative to the line centre; np.polyfit scales its Vandermonde
    # matrix internally, so no explicit [-1, 1] normalisation is needed.
    x = v[fit] - center_kms
    yy = y[fit]
    keep = np.ones(x.size, bool)
    coef = None
    # Iterative nsigma clipping (about zero, not the median).  Points may
    # re-enter on a later iteration because new_keep is recomputed from
    # scratch rather than intersected with keep.
    for _ in range(max(1, int(niter))):
        # Too few points left for a stable fit of this order: keep the last
        # fit.
        if int(keep.sum()) < order + 2:
            break
        coef = np.polyfit(x[keep], yy[keep], order)
        resid = yy - np.polyval(coef, x)
        sig = float(mad_sigma(resid[keep]))
        # Degenerate scatter (zero or NaN) would clip nothing useful: stop
        # here.
        if not np.isfinite(sig) or sig <= 0:
            break
        new_keep = np.abs(resid) < nsigma * sig
        # Converged (same number of kept points): stop; coef is the fit
        # that produced this keep set.
        if new_keep.sum() == keep.sum():
            keep = new_keep
            break
        keep = new_keep
    # The fit never ran (too few channels): return the spectrum unchanged.
    if coef is None:
        return out

    # Subtract over the whole window, core included (the polynomial is
    # interpolated across the core).  NaN - poly stays NaN.
    out[win] = y[win] - np.polyval(coef, v[win] - center_kms)
    return out


def offline_rms(v, y, protect_kms):
    """Robust rms from channels outside the protected window.

    ``v`` in km/s, ``y`` in K, ``protect_kms`` = (lo, hi) or a list of such
    ranges (see :func:`protect_mask`).  Returns the
    MAD-based sigma (K) of the finite off-window channels.  If fewer than
    5 such channels exist it falls back to ALL finite channels (which then
    includes any signal -- an over-estimate, not an error).
    """
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    sel = np.isfinite(y) & ~protect_mask(v, protect_kms)
    # Too few off-window channels: fall back to every finite channel.
    if sel.sum() < 5:
        sel = np.isfinite(y)
    # The package's single robust-noise estimator.
    return float(mad_sigma(y[sel]))


def finalize(
    cfg,
    v,
    y,
    order=None,
    target_kms=1.0,
    l2_lambda=0.0,
    extra_exclude=None,
    protect_kms=None,
    fit_kms=None,
):
    """
    Full post-processing of one pre-baseline spectrum (km/s axis, Ta):
      1. crop to the analysis window,
      2. pass 1: provisional baseline + RFI flags,
      3. pass 2: refit excluding RFI, mask RFI channels,
      4. Gaussian-smooth to target_kms FWHM, resample at target_kms
         (independent 1 km/s channels by default).

    ``extra_exclude`` is an optional boolean RFI mask aligned to the INPUT
    ``v``/``y`` arrays (e.g. an upstream Minter-style 1612 derivative
    mask): those channels are excluded from both baseline passes and
    NaN-masked in the clean spectrum, in addition to whatever the
    built-in flagger finds.

    Uses ``cfg.protect_kms`` (unless ``protect_kms`` is given: one (lo, hi)
    range or a list, e.g. ``cfg.protect_ranges(window, line)`` for a window
    with per-line ranges), ``cfg.analysis_kms``, ``cfg.baseline_order``
    (unless ``order`` is given) and ``cfg.flag_neg_in_protect``.

    ``fit_kms`` (vlo, vhi) [km/s], default None, fits the baseline (and
    flags RFI, both passes) over that span instead of ``analysis_kms``,
    e.g. a whole frequency-switched band minus its edges
    (``cfg.fit_band_kms``); channels outside it are dropped entirely.  The
    products are then cropped to ``analysis_kms``, which must lie inside
    ``fit_kms`` (ValueError otherwise: the baseline would be extrapolated),
    and the returned rms values are measured on that cropped span.  With
    None the function is exactly the historical one.

    Returns a dict.  Native-resolution arrays, sorted by ascending
    velocity and cropped to analysis_kms (so NOT aligned with the input):
    ``v`` (km/s), ``ysub`` (K, baseline-subtracted), ``yclean`` (K, ysub
    with flagged channels NaN), ``baseline`` (K), ``mask`` (bool, final
    flags incl. extra_exclude).  Scalars: ``rms_native`` (K), ``rms1`` (K,
    on the smoothed grid), ``n_flagged`` (int).  Smoothed: ``v1``, ``y1``.
    """
    protect_kms = cfg.protect_kms if protect_kms is None else protect_kms
    analysis_kms = cfg.analysis_kms
    order = cfg.baseline_order if order is None else order

    # Sort everything by velocity (the GBT axis is usually descending),
    # carrying the optional upstream mask along so it stays aligned,
    # then crop to the analysis window.
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    extra = (
        np.zeros(v.size, bool)
        if extra_exclude is None
        else np.asarray(extra_exclude, bool)
    )
    srt = np.argsort(v)
    v, y, extra = v[srt], y[srt], extra[srt]
    # Whole-band fit: validate the span; the fit and the flags run on it,
    # and the products are cropped to analysis_kms at the end.
    if fit_kms is not None:
        fit_range = (float(min(fit_kms)), float(max(fit_kms)))
        if not (
            fit_range[0] <= analysis_kms[0] and analysis_kms[1] <= fit_range[1]
        ):
            raise ValueError(
                f"fit_kms {fit_range} must contain analysis_kms "
                f"{tuple(analysis_kms)}"
            )
    else:
        fit_range = analysis_kms
    keep = (v >= fit_range[0]) & (v <= fit_range[1])
    v, y, extra = v[keep], y[keep], extra[keep]

    # Pass 1: provisional baseline (RFI still in the data, but robust
    # clipping limits its pull), then flag RFI on that residual.
    base0 = robust_baseline(
        v, y, order, protect_kms, fit_range, exclude=extra, l2_lambda=l2_lambda
    )
    ysub0 = y - base0
    rms0 = offline_rms(v, ysub0, protect_kms)
    rfi0 = flag_rfi_velocity(
        v,
        ysub0,
        protect_kms,
        rms=rms0,
        flag_neg_in_protect=cfg.flag_neg_in_protect,
    )

    # Pass 2: refit with the pass-1 RFI removed, re-flag on the cleaner
    # residual.  The FINAL mask is the pass-2 flags plus the upstream mask
    # (pass-1 flags are used only to exclude channels from this refit).
    base = robust_baseline(
        v,
        y,
        order,
        protect_kms,
        fit_range,
        exclude=rfi0 | extra,
        l2_lambda=l2_lambda,
    )
    ysub = y - base
    rms_native = offline_rms(v, ysub, protect_kms)
    mask = flag_rfi_velocity(
        v,
        ysub,
        protect_kms,
        rms=rms_native,
        flag_neg_in_protect=cfg.flag_neg_in_protect,
    )
    mask = mask | extra
    # Whole-band fit: crop everything to the product span now, and measure
    # the native rms there (as for a fit over analysis_kms).
    if fit_kms is not None:
        keep = (v >= analysis_kms[0]) & (v <= analysis_kms[1])
        v, y, base, ysub, mask = (
            v[keep],
            y[keep],
            base[keep],
            ysub[keep],
            mask[keep],
        )
        rms_native = offline_rms(v, ysub, protect_kms)
    yclean = ysub.copy()
    yclean[mask] = np.nan

    # Smoothed/decimated product and its off-line rms.
    v1, y1 = smooth_decimate(v, yclean, target_kms=target_kms)
    rms1 = offline_rms(v1, y1, protect_kms)

    return dict(
        v=v,
        ysub=ysub,
        yclean=yclean,
        baseline=base,
        mask=mask,
        rms_native=rms_native,
        v1=v1,
        y1=y1,
        rms1=rms1,
        n_flagged=int(mask.sum()),
    )


# --------------------------------------------------------------------------
# Stage 2 -- channel masking on the final average (verbatim policy)
# --------------------------------------------------------------------------


def stage2_channel_mask(
    cfg,
    spec,
    line_restfreqs,
    baseline_size=151,
    nsigma=6.0,
    nsigma_deriv=6.0,
    grow=2,
    sigma_neg=4.5,
    grow_neg=8,
    line_protect=None,
    nan_fill="median",
):
    """Mask persistent narrow RFI on a combined (pre-baseline) spectrum.

    Works per channel on ``spec`` (a dysh Spectrum, Ta in K, LSRK axis)
    against a running-median baseline of ``baseline_size`` channels.
    Positive/negative amplitude outliers and derivative jumps are flagged
    and grown.  ``line_restfreqs`` (Hz) are the lines recorded in this
    window: channels inside ``cfg.protect_kms`` for ANY of them are
    protected, and NO flag of any kind (negatives included) is set there.
    ``line_protect`` optionally gives one (lo, hi) range per entry of
    ``line_restfreqs``, each in that line's own velocity frame (a window
    with per-line ranges, ``cfg.line_protect_kms``); None = cfg.protect_kms
    for every line.
    ``nan_fill`` says how NaN channels are filled for the running median:
    ``"median"`` (the default, historical) uses the spectrum's global median,
    which on an unbaselined spectrum sits far from the local level, drags
    the baseline beside every masked run and flags its neighbours (review
    B-5: ~3x over-masking of line-free channels on AGBT25A_129 and
    AGBT24B_320); ``"interp"`` interpolates linearly across each run, as
    :func:`ohreduce.staged_flagging._highpass` does.  Raises ValueError for
    any other value.
    Note: unlike :func:`flag_rfi_velocity`, this function ignores
    ``cfg.flag_neg_in_protect`` (an earlier version of this docstring said
    deep negatives were flagged everywhere; the code never did that).

    Returns ``(y_masked, mask, protected)``: the flux (K) with flagged
    channels set to NaN, and two boolean per-channel arrays, all in the
    spectrum's own channel order.
    """
    from scipy.ndimage import median_filter, binary_dilation

    protect_kms = cfg.protect_kms
    y = np.asarray(spec.flux.value, float)
    nchan = y.size

    # Union of the protect windows of every line in this IF (e.g. the 1666
    # window protects both the 1665 and the 1667 science ranges).
    protected = np.zeros(nchan, bool)
    # Protect each line's window, in that line's own velocity frame.
    ranges = (
        [protect_kms] * len(line_restfreqs)
        if line_protect is None
        else list(line_protect)
    )
    # One range per line, or zip would silently drop lines.
    if len(ranges) != len(line_restfreqs):
        raise ValueError(
            "line_protect needs one (lo, hi) per line_restfreqs entry"
        )
    for rf, rng in zip(line_restfreqs, ranges):
        vel = velocity_kms(spec, rf)
        protected[window_channel_index(vel, rng)] = True

    # Running-median baseline (median_filter cannot take NaN, so masked runs
    # are filled first); residual statistics are robust.
    ok = np.isfinite(y)
    if nan_fill == "median":
        fill = np.nan_to_num(y, nan=np.nanmedian(y))
    elif nan_fill == "interp":
        # Linear across each masked run, from its finite neighbours.
        idx = np.arange(nchan)
        fill = np.interp(idx, idx[ok], y[ok]) if ok.any() else np.zeros(nchan)
    else:
        raise ValueError(
            f"nan_fill must be 'median' or 'interp', got {nan_fill!r}"
        )
    baseline = median_filter(fill, size=baseline_size, mode="nearest")
    resid = y - baseline
    rmed = np.nanmedian(resid)
    sig = float(mad_sigma(resid))

    # Amplitude flags about the residual median.
    general = np.zeros(nchan, bool)
    negative = np.zeros(nchan, bool)
    # Usable residual scatter: flag outliers both ways and deep negatives.
    if np.isfinite(sig) and sig > 0:
        general |= np.abs(resid - rmed) > nsigma * sig
        negative |= (resid - rmed) < -sigma_neg * sig

    # Derivative flags (narrow carriers): NaN residuals give NaN dy, which
    # simply never compares True.
    dy = np.diff(resid, prepend=resid[0])
    dsig = float(mad_sigma(dy))
    # Skip the derivative test if the jump scale is zero or NaN (flat data).
    if np.isfinite(dsig) and dsig > 0:
        general |= np.abs(dy - np.nanmedian(dy)) > nsigma_deriv * dsig

    # Grow both flag sets to cover the wings of each feature.
    if grow > 0 and general.any():
        general = binary_dilation(general, iterations=grow)
    # Negatives grow by their own (wider) grow_neg, as in the per-scan flagger.
    if grow_neg > 0 and negative.any():
        negative = binary_dilation(negative, iterations=grow_neg)

    # Window protection last, so grown flags cannot leak into it.
    mask = np.where(protected, False, general | negative)
    y_masked = y.copy()
    y_masked[mask] = np.nan
    return y_masked, mask, protected
