"""Unit tests for the flat-rotation-curve kinematics.

Pins down: v = 0 maps to the solar circle; a known Perseus-arm velocity
toward l = 108 gives the published R_gal; rgal_of_v and v_of_rgal are
exact inverses on second-quadrant outer-Galaxy velocities; and the
outer-Galaxy distance root is positive.
"""

import numpy as np
from ohreduce.analysis.kinematics import rgal_of_v, dist_of_rgal, v_of_rgal


def test_zero_velocity_is_solar_circle():
    """v_LSR = 0 means R = R0 (8.178 kpc default) for a flat curve."""
    R = rgal_of_v(np.array([0.0]), 108.0, 1.0)
    assert np.allclose(R, 8.178, atol=1e-6)


def test_known_value_perseus_108():
    """Perseus-arm velocity toward (108, +1) maps to R_gal ~ 11.2 kpc."""
    # v=-55.8 toward (108,+1): R_gal ~ 11.2 kpc (checked against the paper)
    R = rgal_of_v(np.array([-55.8]), 108.0, 1.0)
    assert 11.0 < R[0] < 11.4


def test_roundtrip_v_R_v():
    """v -> R -> v round-trips to 1e-9 km/s toward (128, +3)."""
    # Setup: outer-Galaxy velocities (negative in the second quadrant).
    v = np.linspace(-110.0, -5.0, 30)
    # Action: forward then inverse mapping; assert identity.
    R = rgal_of_v(v, 128.0, 3.0)
    v2 = v_of_rgal(R, 128.0, 3.0)
    assert np.allclose(v, v2, atol=1e-9)


def test_distance_positive_outer_galaxy():
    """An outer-Galaxy velocity yields a positive heliocentric distance."""
    R = rgal_of_v(np.array([-60.0]), 108.0, 1.0)
    d = dist_of_rgal(R, 108.0, 1.0)
    assert d[0] > 0
