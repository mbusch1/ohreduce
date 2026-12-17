"""Terminal-velocity extraction for OH and HI spectra.

Usage::

    from ohreduce.analysis.terminal import terminal_velocities

    def load_hi(name):                 # -> DataFrame with v_lsr_kms, Tb_K
        ...
    v_oh, v_hi = terminal_velocities(cfg, "108+1", load_hi)   # km/s

Caution: the OH value is the most negative channel above 3 sigma anywhere
in ``vsearch``, so one marginal excursion can set it; inspect the spectrum
before quoting it (see the review doc follow-up, 2026-11-24).

Extracted from the AGBT19A_484 project's ``reduction/inspect_utils.py``
(``boxsmooth``, ``terminal_velocities``); arithmetic unchanged.  The
``load()``/``vt()`` internal OH read becomes ``products.read_post`` (same
native-resolution postbaseline product, ``kms1=False``, that ``vt(load(...))``
returned); the HI read becomes an injected ``hi_loader(name) ->
DataFrame[v_lsr_kms, Tb_K]`` since HI4PI extraction is per-project I/O.
"""
from __future__ import annotations

import numpy as np

from .. import products
from ..baseline import mad_sigma
from . import default_off_kms


def boxsmooth(y, width):
    """NaN-aware boxcar.

    Running mean of ``y`` over ``width`` channels (int; <= 1 returns ``y``
    itself, not a copy), ignoring NaNs: each output is the mean of the
    finite channels in its window, NaN only if none are finite.  Same
    shape and unit as ``y``.  ``mode="same"`` with an EVEN width centres
    the window half a channel off (review nit D-N4).
    """
    # Nothing to smooth.
    if width <= 1:
        return y
    # Convolve the zero-filled data and the finite-channel indicator with
    # the same kernel; their ratio is the mean over finite channels only.
    good = np.isfinite(y).astype(float)
    yf = np.where(np.isfinite(y), y, 0.0)
    k = np.ones(int(width))
    den = np.convolve(good, k, mode="same")
    return np.where(den > 0, np.convolve(yf, k, mode="same") / den, np.nan)


def terminal_velocities(cfg, name, hi_loader, oh_line="OH1667", oh_smooth=54,
                        hi_thresh=1.0, oh_nsigma=3.0, vsearch=(-160.0, -5.0),
                        off_kms=None):
    """
    Most negative velocity with detected emission ("terminal velocity").

    HI: last channel (going negative) with Tb > hi_thresh K.
    OH: last channel with the oh_smooth-boxcar (default ~10 km/s) spectrum
        above oh_nsigma x its off-window rms.  The off (emission-free)
        region defaults to ``default_off_kms(cfg)`` -- ``cfg.protect_kms``
        plus a guard band -- and can be overridden via ``off_kms``.
    Returns (v_term_oh, v_term_hi) in km/s (NaN if none).

    "Terminal" here means the most negative velocity with emission (the
    outer-Galaxy edge for second-quadrant sightlines, where gas further
    out has more negative v); it is the minimum over ALL qualifying
    channels in ``vsearch``, not the end of a contiguous run, so one
    isolated spike sets it.  ``vsearch`` (km/s) must be changed for
    sightlines with l > 180 deg, whose outer-Galaxy gas is at v > 0.
    ``hi_loader(name)`` returns a DataFrame with ``v_lsr_kms`` (km/s) and
    ``Tb_K`` (K); ``hi_thresh`` is in K.
    """
    # HI: most negative velocity in the search range above the fixed
    # brightness threshold.
    hi = hi_loader(name)
    vh, th = hi["v_lsr_kms"].values, hi["Tb_K"].values
    m = (vh >= vsearch[0]) & (vh <= vsearch[1]) & (th > hi_thresh)
    v_hi = float(np.min(vh[m])) if m.any() else np.nan

    # OH: native-resolution postbaseline spectrum, boxcar-smoothed to
    # ~10 km/s so broad faint emission rises above the noise.
    v, y = products.read_post(cfg, name, oh_line, "II", kms1=False)
    ys = boxsmooth(y, oh_smooth)
    # Default emission-free region: cfg.protect_kms plus a guard band.
    if off_kms is None:
        off_kms = default_off_kms(cfg)
    # Robust (MAD) rms of the SMOOTHED spectrum in the emission-free
    # region, so the threshold matches the smoothed noise level.
    off = (v < off_kms[0]) | (v > off_kms[1])
    rms = float(mad_sigma(ys[off]))
    # Most negative channel in the search range above oh_nsigma * rms.
    m = (v >= vsearch[0]) & (v <= vsearch[1]) & (ys > oh_nsigma * rms)
    v_oh = float(np.min(v[m])) if m.any() else np.nan
    return v_oh, v_hi
