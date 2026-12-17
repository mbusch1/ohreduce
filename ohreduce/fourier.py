"""
Fourier (delay-space) ripple diagnostic and signal-protected filter.

Usage::

    from ohreduce import fourier

    table = fourier.survey(cfg)            # every position; also writes
                                           # reduced_dir/fourier_ripple_survey.csv
    tau_us, amp, resid, mask, f_hz = fourier.delay_spectrum(cfg, "148+3")
    frac = fourier.injection_test(cfg, name="148+3")   # ~1.0 = filter is safe

The GBT L-band bandpass can carry a quasi-sinusoidal ripple with
~1.4 MHz period from multipath scattering (reflection delay ~0.71 us);
long integrations with changing telescope attitude may partially
average it out.  This module answers: did any periodic ripple survive
the ~10-hr averages, and if so, remove it safely.

Method
------
* Diagnostic: robust low-order polynomial is removed from the FULL
  usable band (in frequency), the science velocity window of BOTH main
  lines is masked, and a Lomb-Scargle periodogram of the line-free
  residual is computed vs. delay (us) -- LS handles the masked gaps
  without filling.  Peaks are compared to the noise floor.
* Filter: instead of zeroing FFT bins (which leaks the masked signal
  window), sinusoid pairs (cos+sin) at the identified ripple delays are
  fit by least squares to the LINE-FREE channels ONLY, simultaneously
  with the polynomial, and the sinusoid model is subtracted everywhere.
  This is an exact projection of the targeted Fourier modes ("zeroing"
  them) that can never absorb power from the protected window --
  the same protection philosophy as the polynomial baseline.
  (Review note: the implementation in ``harmonic_filter`` fits the
  sinusoids SEQUENTIALLY, to the residual of a polynomial fitted first,
  not simultaneously with it; its own docstring is the accurate one.)
* Safety: an injection test adds a broad Gaussian (5 mK, 60 km/s FWHM)
  and verifies the filter does not eat it (its velocity width maps to
  a ripple period of ~0.33 MHz -- well separated from 1.4 MHz).

Delay/frequency units: a ripple cos(2 pi tau f) with tau in microseconds
and f in MHz has period 1/tau MHz, so tau = 0.714 us <-> 1.4 MHz period.
Internally all math runs on an MHz axis so the delay grid is in us.

Extracted from the AGBT19A_484 project's ``reduction/fourier_filter.py``.
The numerical bodies (``_detrend``, the Lomb-Scargle periodogram,
``find_ripples``, ``harmonic_filter``) are unchanged; only the frequency
argument's unit at the public boundary changed from MHz to Hz (see the
``delay_spectrum_arrays``/``harmonic_filter`` docstrings) and I/O has been
split out into thin ``cfg``-parameterised wrappers (no module-level
project state -- every public function takes ``cfg: ProjectConfig`` as
its first argument, except the pure array-level math functions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import mad_sigma

# Speed of light, km/s (radio-convention velocity v = c (f0 - f) / f0).
C_KMS = 299792.458
# Fraction of channels trimmed from EACH end of the band (receiver/filter
# roll-off) before any fitting.
EDGE_FRAC = 0.06
# Shortest delay (us) harmonic_filter will notch: 0.4 us <-> 2.5 MHz
# period.  Slower ripples are degenerate with the polynomial baseline.
MIN_NOTCH_DELAY_US = 0.4


# --------------------------------------------------------------------------
# Pure math (verbatim numerical bodies, array-level API)
# --------------------------------------------------------------------------


def _detrend(f, y, mask, order=5):
    """Robust poly over the full band on line-free channels. (verbatim)

    Fits a degree-``order`` polynomial to ``y`` on the channels where
    ``mask`` is True, with 4 iterations of 4-sigma (MAD) clipping, and
    returns the residual ``y - poly`` on ALL channels.

    Parameters: ``f`` frequency axis (any unit -- it is normalised to
    [-1, 1] first, so Hz and MHz give identical results), ``y`` spectrum
    (K), ``mask`` boolean line-free selection (True = usable; must not
    select NaN channels or polyfit returns NaN), all shape (nchan,).
    Returns the residual, shape (nchan,), same unit as ``y``.
    """
    # Map the frequency axis to [-1, 1] so the polynomial is well
    # conditioned regardless of the absolute frequency (~1.67e9 Hz).
    x = (f - f.mean()) / (0.5 * (f.max() - f.min()))
    good = mask.copy()
    # Iterative sigma clipping: refit, then drop line-free channels more
    # than 4 robust sigma from the fit (RFI spikes, residual ripple peaks).
    # Clipping restarts from the full mask each pass so a channel dropped
    # early can come back once the fit improves.
    for _ in range(4):
        coef = np.polyfit(x[good], y[good], order)
        r = y - np.polyval(coef, x)
        sig = float(mad_sigma(r[good]))
        good = mask & (np.abs(r) < 4 * sig)
    # Residual of the last fit, evaluated everywhere (including the
    # protected line window, which never influenced the fit).
    return y - np.polyval(coef, x)


def delay_spectrum_arrays(f_hz, y, mask, max_delay_us=3.0, n_grid=1200):
    """Lomb-Scargle amplitude (mK) of line-free residual vs delay (us).

    ``f_hz`` is frequency in Hz.  Internally converted to MHz so that the
    delay grid (us) plays the same role as the original body's frequency
    argument (MHz): delay(us) x frequency(MHz) is the same dimensionless
    cycle count as delay(s) x frequency(Hz), so this rescaling is exact,
    not an approximation.

    Parameters: ``f_hz`` (nchan,) Hz; ``y`` (nchan,) antenna temperature
    in K; ``mask`` (nchan,) bool, True = line-free and finite;
    ``max_delay_us`` upper end of the delay grid (us), which starts at
    0.05 us; ``n_grid`` number of grid points.

    Returns ``(tau, amp)``: ``tau`` (n_grid,) delay in us, ``amp``
    (n_grid,) equivalent sinusoid semi-amplitude in the unit of ``y``
    (K when ``y`` is in K -- the "mK" in the summary line refers to the
    callers multiplying by 1e3).  A pure ripple A cos(2 pi tau0 f) gives
    amp ~ A at tau = tau0 (verified to ~1% in tests).
    """
    from astropy.timeseries import LombScargle

    # Hz -> MHz so the conjugate (delay) axis comes out in microseconds.
    f_mhz = np.asarray(f_hz, float) / 1e6
    resid = _detrend(f_mhz, y, mask)
    # Delay grid, us.  Lower bound 0.05 us (20 MHz period) is already
    # slower than the band; anything that slow is baseline, not ripple.
    tau = np.linspace(0.05, max_delay_us, n_grid)  # us <-> 1/MHz
    # Lomb-Scargle on the line-free channels only: the masked science
    # window is a gap, not zero-filled, so no line power leaks in.
    ls = LombScargle(f_mhz[mask], resid[mask])
    power = ls.power(tau, normalization="psd")
    # convert PSD to equivalent sinusoid amplitude
    # (astropy "psd" normalisation gives P ~ N A^2 / 4 for a sinusoid of
    # semi-amplitude A sampled at N points, hence A = sqrt(4 P / N)).
    amp = np.sqrt(4.0 * power / mask.sum())
    return tau, amp


def find_ripples(tau, amp, nsigma=5.0):
    """Delays whose amplitude exceeds nsigma x the periodogram floor.

    Returns a list of ``(tau_us, amp)`` tuples (one per contiguous
    above-threshold run, at its local maximum), verbatim from the source.

    The floor is the median of ``amp`` and the scatter is its MAD-based
    sigma, so the threshold is median + nsigma * sigma_MAD.  ``tau`` and
    ``amp`` are the (n_grid,) arrays from ``delay_spectrum_arrays`` (us,
    and the unit of the input spectrum).  Returns ``[]`` if nothing is
    above threshold.
    """
    # Robust noise floor of the periodogram itself.
    floor = np.median(amp)
    sig = mad_sigma(amp)
    peaks = []
    above = amp > floor + nsigma * sig
    i = 0
    # Walk the delay grid, collapsing each contiguous above-threshold run
    # into ONE peak (a single ripple is several grid points wide).
    while i < len(tau):
        if above[i]:
            # Extend j to the last index of this run.
            j = i
            # Advance while the next grid point is still above threshold.
            while j + 1 < len(tau) and above[j + 1]:
                j += 1
            # Report the run's maximum (best delay estimate).
            k = i + int(np.argmax(amp[i : j + 1]))
            peaks.append((float(tau[k]), float(amp[k])))
            i = j + 1
        else:
            i += 1
    return peaks


def harmonic_filter(
    f_hz, y, mask, delays_us, poly_order=5, min_delay_us=MIN_NOTCH_DELAY_US
):
    """
    Sequential, signal-protected ripple removal.

    A robust polynomial is removed first (line-free channels); cos/sin
    pairs at each delay are then fit to the line-free RESIDUAL and
    subtracted from the original spectrum.  Fitting sequentially -- and
    refusing delays below ``min_delay_us`` (periods > 2.5 MHz, i.e.
    fewer than ~2.5 cycles in the analysis window) -- avoids the
    poly/sinusoid collinearity that otherwise explodes the coefficients
    when only part of a degenerate basis is subtracted.  Slow ripples
    rejected here are handled by the ordinary baseline polynomial.

    ``f_hz`` is frequency in Hz (see ``delay_spectrum_arrays`` for why the
    MHz rescaling used internally is numerically exact).
    Returns (y_filtered, model_sinusoid, used_delays).

    Shapes/units: ``f_hz``, ``y``, ``mask`` are (nchan,) (Hz, K, bool with
    True = line-free); ``delays_us`` is an iterable of delays in us.
    ``y_filtered`` and ``model_sinusoid`` are (nchan,) in K; only the
    sinusoid model is subtracted (the polynomial is NOT removed from
    ``y_filtered``; the regular baseline step does that later).
    ``used_delays`` lists the delays actually notched.  The "2.5 cycles"
    figure above assumes a ~6 MHz analysis window; a wider band holds
    proportionally more cycles.
    """
    f_mhz = np.asarray(f_hz, float) / 1e6
    # Drop delays too slow to separate from the polynomial baseline.
    delays = [t for t in delays_us if t >= min_delay_us]
    # Nothing to notch: return an untouched copy and a zero model.
    if not delays:
        return y.copy(), np.zeros_like(y), []
    resid = _detrend(f_mhz, y, mask, order=poly_order)
    # Design matrix: one cos and one sin column per delay, so each
    # sinusoid is fit with a free amplitude AND phase.
    cols = []
    # Both quadratures per delay so the fit is free in amplitude and phase.
    for tau in delays:
        cols.append(np.cos(2 * np.pi * tau * f_mhz))
        cols.append(np.sin(2 * np.pi * tau * f_mhz))
    A = np.vstack(cols).T
    # Least squares on line-free, finite channels only -- the protected
    # line window never informs the ripple model -- then evaluate the
    # model on every channel and subtract it.
    good = mask & np.isfinite(resid)
    coef, *_ = np.linalg.lstsq(A[good], resid[good], rcond=None)
    ripple = A @ coef
    return y - ripple, ripple, delays


# --------------------------------------------------------------------------
# Project-level wrappers (cfg-parameterised I/O; no module-level state)
# --------------------------------------------------------------------------


def _load_band(cfg, name, pol="II", line="OH1667"):
    """Full-band pre-baseline spectrum of one product vs frequency (Hz).

    Reads ``cfg.pre_dir/{name}_{line}_{pol}.csv`` (default: the 1666
    window's OH 1667 product) with the historical edge-trim / line-window
    masking.  Returns (f_hz, y, linefree_mask): mask excludes non-finite
    channels, the protected velocity window (``cfg.protect_kms``) of both
    main OH lines (1665/1667, when present in ``cfg.restfreqs``), and every
    line of ``line``'s window with its own range (``cfg.line_protect_kms``;
    e.g. H, He and C of an RRL window).

    The CSV must have columns ``freq_Hz`` and ``Ta_K``.  All three
    returned arrays are already trimmed by ``EDGE_FRAC`` at each end, so
    they share one shape (nchan_kept,).  Called by ``delay_spectrum`` and
    ``injection_test``.
    """
    df = pd.read_csv(cfg.pre_dir / f"{name}_{line}_{pol}.csv")
    f = df["freq_Hz"].values
    y = df["Ta_K"].values
    n = len(f)
    # Trim EDGE_FRAC of the band at each end (bandpass roll-off).
    lo, hi = int(EDGE_FRAC * n), int((1 - EDGE_FRAC) * n)
    keep = np.zeros(n, bool)
    keep[lo:hi] = True
    linefree = keep & np.isfinite(y)
    # Both main lines share this IF window; mask the protected velocity
    # range of EACH so neither line's emission enters the ripple fit.
    # Velocity is radio convention relative to that line's rest frequency.
    for oh in ("OH1665", "OH1667"):
        rf = cfg.restfreqs.get(oh)
        # Line not configured (no rest frequency): nothing to protect for it.
        if rf is None:
            continue
        v = (rf - f) / rf * C_KMS
        linefree &= ~((v >= cfg.protect_kms[0]) & (v <= cfg.protect_kms[1]))
    # Every line of this product's window, each with its own range.
    try:
        wname = cfg.line_window(line)
    except KeyError:
        wname = None
    # Window found: mask each of its lines in that line's own frame.
    if wname is not None:
        for ln in cfg.windows[wname]["lines"]:
            rf = cfg.restfreqs[ln]
            lo, hi = cfg.line_protect_kms(wname, ln)
            v = (rf - f) / rf * C_KMS
            linefree &= ~((v >= lo) & (v <= hi))
    return f[keep], y[keep], linefree[keep]


def delay_spectrum(
    cfg, name, pol="II", max_delay_us=3.0, n_grid=1200, line="OH1667"
):
    """Project-level wrapper: read one position's pre-baseline band from
    ``cfg.pre_dir`` (product of ``line``) and compute its delay-space
    periodogram.

    Returns (tau_us, amp, resid, mask, f_hz).

    ``amp`` is in K (see ``delay_spectrum_arrays``); ``resid`` is the
    detrended band in K and ``mask`` the line-free selection, both on the
    edge-trimmed axis ``f_hz`` (Hz).
    """
    f, y, mask = _load_band(cfg, name, pol, line=line)
    # Residual for the caller's rms/plots.  (Detrending on the Hz axis is
    # identical to the MHz one used inside delay_spectrum_arrays because
    # _detrend normalises the axis; this second call is only extra work.)
    resid = _detrend(f, y, mask)
    tau, amp = delay_spectrum_arrays(f, y, mask, max_delay_us, n_grid)
    return tau, amp, resid, mask, f


def survey(
    cfg, positions=None, pol="II", nsigma=5.0, verbose=True, line="OH1667"
):
    """Ripple diagnostic for every position; returns a summary table.

    ``line`` picks the product (default OH 1667, the 1666 window).

    For each name in ``positions`` (default ``cfg.positions``) computes
    the delay spectrum and its significant peaks.  Columns:
    ``rms_linefree_mK`` (MAD rms of the detrended line-free band, mK),
    ``amp_at_1p4MHz_mK`` (periodogram amplitude at the documented
    0.714 us multipath delay, mK), ``floor_mK`` (median amplitude, mK),
    ``n_peaks``, ``peaks_us``, ``peaks_amp_mK``.  Also writes
    ``cfg.reduced_dir/fourier_ripple_survey.csv`` (OH 1667) or
    ``fourier_ripple_survey_{line}.csv`` (any other line).
    """
    # No list given: survey every configured position.
    if positions is None:
        positions = cfg.positions
    rows = []
    # One row per position.
    for name in positions:
        tau, amp, resid, mask, f = delay_spectrum(cfg, name, pol, line=line)
        peaks = find_ripples(tau, amp, nsigma=nsigma)
        rms0 = 1e3 * float(mad_sigma(resid[mask]))
        # amplitude specifically at the documented 1.4 MHz (0.714 us)
        i14 = np.argmin(np.abs(tau - 1.0 / 1.4))
        rows.append(
            dict(
                name=name,
                rms_linefree_mK=rms0,
                amp_at_1p4MHz_mK=1e3 * float(amp[i14]),
                floor_mK=1e3 * float(np.median(amp)),
                n_peaks=len(peaks),
                peaks_us=[round(p[0], 3) for p in peaks],
                peaks_amp_mK=[round(1e3 * p[1], 2) for p in peaks],
            )
        )
        # Progress line per position.
        if verbose:
            print(
                f"  {name}: line-free rms {rms0:.2f} mK, "
                f"A(1.4 MHz) = {1e3*amp[i14]:.2f} mK, "
                f"{len(peaks)} peaks {rows[-1]['peaks_us']}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    suffix = "" if line == "OH1667" else f"_{line}"
    df.to_csv(
        cfg.reduced_dir / f"fourier_ripple_survey{suffix}.csv", index=False
    )
    return df


def injection_test(
    cfg,
    name="148+3",
    delays_us=(0.714,),
    amp_k=0.005,
    fwhm_kms=60.0,
    v0_kms=-70.0,
    pol="II",
    line="OH1667",
):
    """Verify the harmonic filter does not absorb a broad injected line.

    Adds a Gaussian of peak ``amp_k`` (K), FWHM ``fwhm_kms`` and centre
    ``v0_kms`` (km/s, relative to ``line``, default OH 1667) to the real
    band of ``name`` (that line's product),
    runs ``harmonic_filter`` at ``delays_us`` with and without the
    injection, and integrates the difference over v0 +/- 2 FWHM.

    Returns the recovered fraction W_rec / W_true (1.0 = nothing eaten),
    where W_true = amp sigma sqrt(2 pi) is the analytic Gaussian area
    (K km/s).  The +/-2 FWHM window holds essentially all the flux, so
    a perfect filter returns ~1.0.
    """
    f, y, mask = _load_band(cfg, name, pol, line=line)
    # Velocity axis relative to the line's rest frequency (radio convention).
    rf = cfg.restfreqs[line]
    v = (rf - f) / rf * C_KMS
    # Injected Gaussian and its analytic integral (FWHM = 2.3548 sigma).
    sig = fwhm_kms / 2.3548
    gauss = amp_k * np.exp(-0.5 * ((v - v0_kms) / sig) ** 2)
    w_true = amp_k * sig * np.sqrt(2 * np.pi)

    # Filter with and without the injection; the difference isolates
    # what survives of the injected line (the real data cancels).
    y0, _, _ = harmonic_filter(f, y, mask, delays_us)
    y1, _, _ = harmonic_filter(f, y + gauss, mask, delays_us)
    # Integrate over +/-2 FWHM; |dv| because v decreases with frequency.
    sel = (v >= v0_kms - 2 * fwhm_kms) & (v <= v0_kms + 2 * fwhm_kms)
    dv = np.abs(np.median(np.diff(v)))
    w_rec = np.nansum((y1 - y0)[sel]) * dv
    return w_rec / w_true
