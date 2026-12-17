"""Secondary, local polynomial baseline (post-processing refinement).

The global bandpass fit leaves residual offset/curvature local to the line on
some sightlines.  ``local_rebaseline`` refits a low-order polynomial over a
narrow window around a known line centre, excluding the line core, and
subtracts it.  It must remove local structure WITHOUT eating the line.
"""
import numpy as np
import pytest

from ohreduce.baseline import local_rebaseline

# ~0.185 km/s channels over +-200 km/s (OH-like resolution).
RNG = np.random.default_rng(7)
V = np.linspace(-200.0, 200.0, 2161)


def gauss(v, amp, v0, fwhm):
    """Gaussian line of peak ``amp`` (K) at ``v0`` with ``fwhm`` (km/s)."""
    s = fwhm / 2.355
    return amp * np.exp(-((v - v0) ** 2) / (2 * s * s))


def test_removes_local_offset_and_slope():
    """A residual offset+slope local to the line is removed to <10% of itself."""
    # Setup: 20 mK offset with a slope, plus 2 mK noise.
    resid = 0.020 - 0.0004 * (V - 5.0)
    y = resid + RNG.normal(0, 0.002, V.size)
    # Action.
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=40.0, order=4)
    # Assert: mean inside the window is <10% of the injected mean.
    w = np.abs(V - 5.0) <= 40.0
    assert np.abs(np.mean(out[w])) < 0.1 * np.abs(np.mean(resid[w]))


def test_preserves_line_amplitude():
    """A real line inside the mask keeps >=90% of its peak amplitude."""
    # Setup: 100 mK, 3 km/s line on a 15 mK offset.
    line = gauss(V, 0.100, 5.0, 3.0)
    y = 0.015 + line + RNG.normal(0, 0.002, V.size)
    # Action: explicit 9 km/s core mask.
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=40.0, order=4,
                           mask_halfwidth=9.0)
    # Assert: peak channel still >= 90 mK.
    assert out[np.argmin(np.abs(V - 5.0))] > 0.90 * 0.100


def test_leaves_channels_outside_the_window_untouched():
    """Channels beyond |v - centre| > halfwin are returned bit-for-bit."""
    y = 0.01 + RNG.normal(0, 0.002, V.size)
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=40.0, order=4)
    outside = np.abs(V - 5.0) > 40.0
    assert np.allclose(out[outside], y[outside], equal_nan=True)


def test_nan_channels_survive_as_nan():
    """Masked (NaN) channels must not be filled in by the refit."""
    y = 0.01 + RNG.normal(0, 0.002, V.size)
    y[100:105] = np.nan
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=40.0, order=4)
    assert np.all(np.isnan(out[100:105]))


def test_too_few_points_returns_input_unchanged():
    """A window with no usable fit region must be a no-op, not an exception."""
    y = RNG.normal(0, 0.002, V.size)
    # halfwin = 0.05 km/s holds < order + 2 channels.
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=0.05, order=4)
    assert np.allclose(out, y, equal_nan=True)


def test_mask_halfwidth_defaults_from_the_window():
    """Default masking must still protect a line at the centre."""
    # Default mask_halfwidth = clip(40/4, 5, 20) = 10 km/s.
    line = gauss(V, 0.100, 5.0, 3.0)
    y = line + RNG.normal(0, 0.002, V.size)
    out = local_rebaseline(V, y, center_kms=5.0, halfwin=40.0, order=4)
    assert out[np.argmin(np.abs(V - 5.0))] > 0.85 * 0.100
