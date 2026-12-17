"""Workarounds for dysh behavior bugs.  The ONLY module allowed to touch
dysh private attributes.

Usage::

    from ohreduce.dysh_compat import frame_aware_average

    # nan_policy="any": a channel masked in any input becomes NaN
    avg = frame_aware_average([spec_a, spec_b], weights="tsys",
                              nan_policy="skip")

dysh 1.0.1: Spectrum.average() rebuilds the output spectral axis from the
(topocentric) SDFITS meta, silently discarding set_frame() conversions while
_velocity_frame still claims the converted frame, so a repeat set_frame() is
a no-op.  With align=True the flux is aligned to specs[0], whose axis is
genuinely converted -- restoring that axis is exact.

Pipeline position: ``combine.combine_position`` averages through
:func:`frame_aware_average`; :func:`checked_average` is the older
behavior-checked wrapper (still exported from ``ohreduce``).
"""

import warnings

import astropy.units as u

# dysh versions whose average() behavior these workarounds were checked on.
DYSH_TESTED = ("1.0.1",)
# Max allowed mid-channel disagreement (Hz) between an average's axis and
# its reference before checked_average decides the axis was rebuilt.
AXIS_TOL_HZ = 1.0
# Warn about an untested dysh version once per process, not per call.
_version_warned = False


def _warn_untested_version():
    """Warn once per process if the installed dysh is not in DYSH_TESTED.

    Silent if dysh cannot be imported (the fakes in the tests do not need
    it).  Note: only ImportError is caught.
    """
    global _version_warned
    # Already checked (or warned) in this process: say nothing more.
    if _version_warned:
        return
    _version_warned = True
    # Import lazily so a missing dysh (test fakes) is silent, not an error.
    try:
        import dysh

        # An untested dysh may rebuild the axis differently: warn, do not fail.
        if dysh.__version__ not in DYSH_TESTED:
            warnings.warn(
                f"ohreduce.dysh_compat tested against dysh {DYSH_TESTED}, "
                f"found {dysh.__version__}: verify average() frame behavior",
                stacklevel=3,
            )
    except ImportError:
        pass


def restore_lsrk_axis(avg, ref_spec):
    """Put ref_spec's (frame-converted) spectral axis back on an average()
    result whose axis dysh rebuilt from topocentric meta.

    Overwrites ``avg``'s private ``_spectral_axis`` and ``_observer`` in
    place (no copy) and returns ``avg``.  Only exact when ``avg``'s flux is
    on ``ref_spec``'s channel grid (align=True to ref_spec).
    """
    avg._spectral_axis = ref_spec.spectral_axis
    avg._observer = ref_spec.observer
    return avg


def frame_aware_average(specs, weights="tsys", nan_policy="skip"):
    """Radiometer-weighted average aligned on the inputs' OWN stored axes.

    dysh 1.0.1's ``average(align=True)`` computes its alignment shifts
    after rebuilding every input's spectral axis from the (topocentric)
    SDFITS meta, so spectra whose true frame-converted axes differ --
    different sessions, or worse, a mispointed scan -- are aligned
    topocentrically.  Narrow features then land displaced by the VFRAME
    difference in the output (AGBT21A_088: a slewing scan's ~2 K maser
    was shifted -23 km/s into a convincing fake "-73.3 km/s maser", and
    same-source sessions were smeared by their 1-4 km/s seasonal VFRAME
    spread).  Here each input's flux is interpolated from its own stored
    (genuinely converted) ``spectral_axis`` onto ``specs[0]``'s axis and
    averaged with radiometer weights w = EXPOSURE/TSYS**2 (the delta-nu
    factor is common to all inputs); dysh's ``average`` is still called
    for the meta/exposure bookkeeping, but its flux and axis are both
    replaced.  NaN channels carry zero weight per channel.

    ``nan_policy="any"`` instead makes a channel NaN in the output when it is
    NaN (after interpolation) in ANY input.  Use it whenever inputs are masked
    differently and still carry their pre-baseline offsets: with ``"skip"`` a
    channel masked in one input takes the surviving inputs alone, and the
    offset difference becomes a narrow step that baseline subtraction turns
    into a fake line (Eos 36+45 OH1667, +174 mK, 2026-09-16).

    ``specs`` is a non-empty list of dysh Spectra (flux in K, axes in any
    frequency unit); ``weights`` is "tsys" or anything else for equal
    weights.  An input missing a finite TSYS/EXPOSURE falls back to
    w = 1.0, which is NOT on the EXPOSURE/TSYS**2 scale.  Returns a new
    Spectrum on ``specs[0]``'s axis, or ``specs[0]`` itself (not a copy)
    for a single input.

    The result's data, mask (True exactly where the frame-aware flux is
    NaN) and per-channel weights (the sum of each input's own dysh weights,
    interpolated in the true frame, over the inputs finite there) are all
    frame-aware; only the metadata (EXPOSURE, TSYS, pointing, history) is
    dysh's.  Before 2026-11-24 the mask and weights were dysh's
    topocentric ones, so ``.flux`` NaN'd good channels (review C-B1).
    """
    import numpy as np

    _warn_untested_version()
    # Argument checks; a single spectrum needs no averaging at all.
    if len(specs) == 0:
        raise ValueError("frame_aware_average requires at least one spectrum")
    # Only two policies exist; reject typos rather than silently skipping.
    if nan_policy not in ("skip", "any"):
        raise ValueError(
            f"nan_policy must be 'skip' or 'any', not {nan_policy!r}"
        )
    # One input: nothing to average, return it as-is.
    if len(specs) == 1:
        return specs[0]
    # Accumulators on the reference (specs[0]) frequency grid, in Hz:
    # weighted sum, weight sum, and "NaN in some input" per channel.
    ref = specs[0]
    ref_hz = ref.spectral_axis.to_value(u.Hz)
    num = np.zeros(ref_hz.size)
    den = np.zeros(ref_hz.size)
    anybad = np.zeros(ref_hz.size, bool)
    wsum = np.zeros(ref_hz.size)  # dysh-scale channel weights, summed
    for s in specs:
        # Interpolate this input from its own stored axis (sorted, since
        # np.interp needs ascending x; GBT axes are often descending) onto
        # the reference grid.  Outside its range -> NaN, never clamped.
        # NaN inputs propagate to the neighbouring interpolated channels.
        x = s.spectral_axis.to_value(u.Hz)
        y = np.asarray(s.flux.value, float)
        order = np.argsort(x)
        yi = np.interp(ref_hz, x[order], y[order], left=np.nan, right=np.nan)
        # One scalar radiometer weight per input (delta-nu is common, so
        # it cancels); a missing/invalid TSYS or EXPOSURE gives w = 1.
        if weights == "tsys":
            tsys = float(s.meta.get("TSYS", np.nan))
            expo = float(s.meta.get("EXPOSURE", np.nan))
            w = (
                expo / tsys**2
                if np.isfinite(tsys) and tsys > 0 and np.isfinite(expo)
                else 1.0
            )
        else:
            w = 1.0
        # Accumulate only finite channels (NaN = zero weight there).
        good = np.isfinite(yi)
        anybad |= ~good
        num[good] += w * yi[good]
        den[good] += w
        # The input's own per-channel weights (dysh's scale), moved to the
        # reference grid the same way; no weights -> the scalar w.
        sw = getattr(s, "weights", None)
        swi = (
            np.interp(
                ref_hz, x[order], np.asarray(np.ma.getdata(sw), float)[order]
            )
            if sw is not None and np.size(sw) == x.size
            else np.full(ref_hz.size, w)
        )
        wsum[good] += swi[good]
    # Weighted mean; channels with no finite input are NaN.
    with np.errstate(invalid="ignore"):
        flux = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    # "any": a channel NaN in ANY input stays NaN (staged-flagging masks).
    if nan_policy == "any":
        flux = np.where(anybad, np.nan, flux)
    # Let dysh build the output Spectrum (summed EXPOSURE, weighted TSYS
    # and pointing, CRVAL4 pol code, history), then replace its axis with
    # the reference's LSRK axis and its data with the frame-aware flux.
    avg = ref.average(list(specs[1:]), weights=weights, align=True)
    avg = restore_lsrk_axis(avg, ref)
    avg._data[...] = flux
    # Replace dysh's topocentrically aligned mask and weights with the
    # frame-aware ones, else .flux NaNs channels the average filled (C-B1).
    bad = ~np.isfinite(flux)
    avg._mask = bad.copy()
    avg._weights = np.ma.masked_array(np.where(bad, 0.0, wsum), mask=bad)
    return avg


def checked_average(specs, weights="tsys", align=True):
    """specs[0].average(specs[1:]) that survives the dysh frame bug.

    Compares the result's axis to specs[0]'s (the align reference) and
    restores it only when they disagree, so a future fixed dysh is not
    double-corrected.

    Unlike :func:`frame_aware_average`, the flux is dysh's own, i.e.
    aligned with the TOPOCENTRIC shifts, so it smears or displaces narrow
    features between inputs with different VFRAME.  Returns ``specs[0]``
    itself for a single input; raises ValueError for none.
    """
    _warn_untested_version()
    # Argument checks and single-input passthrough.
    if len(specs) == 0:
        raise ValueError("checked_average requires at least one spectrum")
    # One input: nothing to average, return it as-is.
    if len(specs) == 1:
        return specs[0]
    ref = specs[0]
    avg = ref.average(list(specs[1:]), weights=weights, align=align)
    # Behavior check on the middle channel: a rebuilt (topocentric) axis
    # differs from the LSRK reference by ~VFRAME/c * nu, i.e. tens of kHz,
    # far above AXIS_TOL_HZ.
    ref_hz = ref.spectral_axis.to_value(u.Hz)
    avg_hz = avg.spectral_axis.to_value(u.Hz)
    mid = len(ref_hz) // 2
    # dysh rebuilt the axis (topocentric): put the LSRK reference axis back.
    if abs(avg_hz[mid] - ref_hz[mid]) > AXIS_TOL_HZ:
        avg = restore_lsrk_axis(avg, ref)
    return avg


def with_restfreq(spec, restfreq_hz):
    """Copy of a dysh Spectrum re-labelled with a line's rest frequency.

    The SDFITS RESTFREQ of a GBT spectrum is the frequency the IF was TUNED
    to, which need not be a line: AGBT19A_484 tuned the 1612 IF to 1617.4
    MHz (band shifted to keep GLONASS out) and the main-line IF to 1666.4
    MHz (both 1665 and 1667 in one IF).  dysh computes velocities against
    that value.  This sets the copy's rest frequency (dysh ``rest_value``:
    the axis ``doppler_rest`` and meta RESTFREQ/RESTFRQ) to
    ``restfreq_hz`` [Hz], so its dysh velocity axis and FITS header belong
    to the line.  Flux, mask and the frequency axis are unchanged; the
    input is not modified.  ``spec._copy()`` is dysh's deep copy (it keeps
    the frame-converted axis, unlike rebuilding from meta).
    """
    out = spec._copy()
    out.rest_value = restfreq_hz * u.Hz
    return out
