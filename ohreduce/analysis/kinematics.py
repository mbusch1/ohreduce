"""Kinematic v <-> R_gal <-> distance mapping
(flat rotation curve, outer Galaxy => unique distances).

Usage::

    import numpy as np
    from ohreduce.analysis import kinematics as K

    v = np.array([-80.0, -40.0, 0.0])                  # LSR km/s
    R = K.rgal_of_v(v, 108.0, 1.0)                     # kpc (NaN if unreachable)
    d = K.dist_of_rgal(R, 108.0, 1.0)                  # kpc (NaN if unreachable)
    v_back = K.v_of_rgal(R, 108.0, 1.0)
    K.kappa_of_r(12.0), K.oort_a(12.0)                 # km/s/kpc, flat curve

Flat rotation curve V(R) = V0 everywhere, Sun at R0, LSR velocities.
The projected line-of-sight velocity of gas at galactocentric radius R
(in-plane, cylindrical) seen toward (l, b) is

    v = V0 sin(l) cos(b) (R0/R - 1)                          [km/s]

so R = R0 V0 sin(l) cos(b) / (V0 sin(l) cos(b) + v).  Heliocentric
in-plane distance follows from the cosine rule
R^2 = R0^2 + d_p^2 - 2 R0 d_p cos(l), with d = d_p / cos(b).

Units: velocities km/s, R and d kpc, angles deg; R0 default 8.178 kpc
(GRAVITY 2019), V0 default 220 km/s.

``rgal_of_v`` is valid at every longitude (R > 0 iff s and V0 s + v have
the same sign), and ``dist_of_rgal`` returns NaN, never a negative
distance, where the sightline cannot reach R (review findings D-B1/D-B2,
fixed 2026-11-24).
"""

import numpy as np


def rgal_of_v(v_kms, l_deg, b_deg, r0=8.178, v0=220.0):
    """Galactocentric radius (kpc) for LSR velocity v along (l, b), flat curve.

    R = R0 V0 s / (V0 s + v) with s = sin(l) cos(b).  ``v_kms`` may be a
    scalar or array (km/s); returns an array of the same shape in kpc,
    NaN where no positive R solves it (s and V0 s + v of opposite sign,
    or s = 0).  Valid in all four quadrants: for 180 < l < 360 deg both s
    and the denominator of a physical solution are negative.
    """
    # s is the projection factor of the circular velocity onto the LOS.
    s = np.sin(np.radians(l_deg)) * np.cos(np.radians(b_deg))
    denom = v0 * s + np.asarray(v_kms, float)
    # R > 0 exactly when s and denom share a sign; other channels (e.g.
    # v < -V0 s for s > 0, beyond any circular orbit) become NaN.
    ok = s * denom > 0
    R = np.where(ok, r0 * v0 * s / np.where(ok, denom, 1.0), np.nan)
    return R


def dist_of_rgal(R, l_deg, b_deg, r0=8.178):
    """Heliocentric distance (kpc, outer-galaxy root) for galactocentric R.

    Solves R^2 = R0^2 + d_p^2 - 2 R0 d_p cos(l) for the in-plane distance
    d_p = R0 cos(l) + sqrt(R^2 - R0^2 sin^2 l) (the FAR / outer root) and
    returns d = d_p / cos(b), in kpc, same shape as ``R``.  NaN when
    R < R0 |sin l| (no intersection; the exact tangent point is also NaN)
    and NaN when even the far root is behind the observer (90 < l < 270
    deg with R < R0: e.g. positive velocities toward the 2nd quadrant).
    R = R0 there gives d = 0.  Inner-Galaxy users (l < 90, R < R0) always
    get the far distance.
    """
    lr = np.radians(l_deg)
    # Discriminant of the cosine-rule quadratic in d_p.
    disc = np.asarray(R, float) ** 2 - (r0 * np.sin(lr)) ** 2
    # Take the + root; non-positive discriminants map to NaN.
    d_plane = r0 * np.cos(lr) + np.sqrt(np.where(disc > 0, disc, np.nan))
    # A negative far root means the circle R lies wholly behind the Sun
    # along this sightline: no physical distance.  Rounding at R = R0
    # (d = 0) can give -1e-16, so allow a tiny tolerance and clip to 0.
    tol = 1e-9 * r0
    d_plane = np.where(d_plane < -tol, np.nan, np.maximum(d_plane, 0.0))
    # In-plane -> along-the-sightline distance.
    return d_plane / np.cos(np.radians(b_deg))


def v_of_rgal(R_kpc, l_deg, b_deg, r0=8.178, v0=220.0):
    """Inverse of rgal_of_v: LSR velocity at galactocentric radius R.

    v = V0 sin(l) cos(b) (R0/R - 1), km/s; ``R_kpc`` scalar or array in
    kpc.  Valid for every l (no branch), unlike ``rgal_of_v``.
    """
    # s here already includes V0: s = V0 sin(l) cos(b), km/s.
    s = v0 * np.sin(np.radians(l_deg)) * np.cos(np.radians(b_deg))
    return r0 * s / np.asarray(R_kpc) - s


def omega_of_r(R_kpc, v0=220.0):
    """Angular frequency Omega = V/R, km/s/kpc, for the same flat curve.

    ``R_kpc`` scalar or array (kpc); returns the same shape.  V is the
    constant ``v0`` (km/s) even where callers of ``kappa_of_r`` assume a
    non-zero local slope.
    """
    return v0 / np.asarray(R_kpc, float)


def kappa_of_r(R_kpc, v0=220.0, dvdr=0.0):
    """Epicyclic frequency kappa = Omega sqrt(2 + 2 (R/V) dV/dR), km/s/kpc.

    ``dvdr`` in km/s/kpc; the default 0.0 is the flat curve assumed by
    ``rgal_of_v``, for which kappa = sqrt(2) Omega.  Pass e.g. -1.7
    (Eilers et al. 2019) to test the sensitivity to a gently falling curve.

    From kappa^2 = 2 (V/R) (V/R + dV/dR); solid-body rotation (dV/dR =
    V/R) gives 2 Omega.  (Before 2026-11-24 the factor 2 on the slope term
    was missing, review finding D-B3; the default dvdr = 0 was unaffected.)
    """
    R = np.asarray(R_kpc, float)
    omega = omega_of_r(R, v0)
    # Clip the radicand at 0 so a steeply falling curve gives kappa = 0
    # instead of NaN.
    return omega * np.sqrt(np.maximum(2.0 + 2.0 * (R / v0) * dvdr, 0.0))


def oort_a(R_kpc, v0=220.0, dvdr=0.0):
    """Oort A = 0.5 (V/R - dV/dR), km/s/kpc.

    ``R_kpc`` in kpc, ``v0`` km/s, ``dvdr`` km/s/kpc; for the flat curve
    A = Omega / 2.  Measures local shear.
    """
    return 0.5 * (omega_of_r(R_kpc, v0) - dvdr)
