"""OH scale height from a latitude slice.

Usage::

    from ohreduce.analysis import scaleheight

    res = scaleheight.run(cfg, load_hi, name_to_galactic,
                          positions=["108+1", "108+2", "108+4", "108+5"])
    per = res["Perseus arm"]          # one dict per velocity window
    per["z"], per["W"], per["eW"]     # height (pc), W(OH) and error (K km/s)
    if per["monotonic"]:              # h, eh exist only when W(z) falls with z
        print(per["h"], per["eh"])    # scale height (pc)

Extracted from the AGBT19A_484 project's ``reduction/scaleheight.py``;
arithmetic unchanged, matplotlib figure code dropped (plotting stays
per-project -- this module returns the numbers).  W(OH 1667) and W(HI) are
integrated in two kinematic windows on the LSRK axis; each window maps to a
characteristic distance (flat rotation curve), so positions at different
latitudes along one sightline sample heights z = d sin(b).  An exponential
W(z) = W0 exp(-z/h) is fit where the run is monotonic.

Two things that were module-level project state in the source become
explicit parameters here:

  * ``positions``: the source hardcoded ``POSITIONS = C.LAT_CUT``, the
    l=108 latitude slice (b = +1, +2, +4, +5) -- the only subsample along a
    single sightline direction, which is what makes z = d sin(b) a
    physically meaningful single-arm cut.  That subsample is a project
    extra (like ``LAT_CUT`` itself), not a ``ProjectConfig`` field, so
    ``run`` accepts an explicit ``positions`` list and defaults to
    ``cfg.positions`` (all positions) only when the caller doesn't specify
    one -- callers wanting the original AGBT19A_484 fit must pass the
    latitude-cut subsample explicitly.
  * ``name_to_galactic``: callable ``name -> (l_deg, b_deg)``, same
    injection as in columns.py/ratios.py (only ``b`` is used here, exactly
    as in the source).
  * ``hi_loader``: callable ``name -> DataFrame[v_lsr_kms, Tb_K]``,
    replacing the source's direct HI4PI CSV read.
"""

import numpy as np
from scipy.optimize import curve_fit

from .. import products
from ..baseline import mad_sigma
from . import default_off_kms
from .kinematics import rgal_of_v, dist_of_rgal

# LSR velocity windows (km/s) toward l = 108 deg: each maps (flat curve)
# to one characteristic distance, so latitude b -> height z = d sin(b).
WINDOWS = {
    "Perseus arm": (-50.0, -25.0),
    "outer disk": (-100.0, -60.0),
}


def window_distance(cfg, vlo, vhi, l=108.0, b=3.0):  # noqa: E741
    """Kinematic distance (kpc) and R_gal (kpc) of a window's mid-velocity.

    Uses the flat curve at the window centre 0.5 (vlo + vhi) km/s toward
    (l, b) deg; ``b`` is a representative latitude for the slice (the
    1/cos b factor is ~1 at these latitudes).  Returns (d_kpc, R_kpc).  A
    window centred at v > 0 in the second quadrant gives R < R0 and
    d = NaN (no physical distance; negative before the 2026-11-24 D-B2 fix).
    """
    vmid = 0.5 * (vlo + vhi)
    R = float(rgal_of_v(np.array([vmid]), l, b, cfg.r0_kpc, cfg.v0_kms)[0])
    return float(dist_of_rgal(np.array([R]), l, b, cfg.r0_kpc)[0]), R


def integrals(
    cfg, hi_loader, name_to_galactic, vlo, vhi, positions, off_kms=None
):
    """W(OH 1667), its error and W(HI) in [vlo, vhi] for each position.

    W = sum(T) dv over the window (K km/s, NaN channels skipped) on the
    native-resolution 1667 II postbaseline spectrum; eW = rms dv sqrt(n)
    with rms = :func:`ohreduce.baseline.mad_sigma` (1.4826 x MAD, about
    the off-window median) over the off window (``off_kms``, default
    ``default_off_kms(cfg)``); n counts NaN channels too.  (Until
    2026-10-15 the rms was 1.4826 median|y|, i.e. about ZERO, which a
    residual baseline offset inflated -- nit D-N6.)
    W_hi uses the HI spectrum from ``hi_loader(name)`` (columns
    ``v_lsr_kms``, ``Tb_K``).  Returns a list of dicts with keys b (deg),
    W, eW, W_hi, one per position in input order.
    """
    # Default emission-free region follows cfg.protect_kms.
    if off_kms is None:
        off_kms = default_off_kms(cfg)
    rows = []
    for name in positions:
        # Only the latitude matters here (the slice shares one l).
        _, b = name_to_galactic(name)
        v, y = products.read_post(cfg, name, "OH1667", "II", kms1=False)
        dv = float(np.median(np.diff(np.sort(v))))
        m = (v >= vlo) & (v <= vhi)
        # Robust noise (MAD about the median) from the emission-free channels.
        rms = float(mad_sigma(y[(v < off_kms[0]) | (v > off_kms[1])]))
        # Integrated intensity and its thermal-noise error.
        W = float(np.nansum(y[m]) * dv)
        eW = float(rms * dv * np.sqrt(m.sum()))
        # Same window on the HI spectrum (reference tracer, no error).
        hi = hi_loader(name)
        vh, th = hi["v_lsr_kms"].values, hi["Tb_K"].values
        mh = (vh >= vlo) & (vh <= vhi)
        dvh = float(np.abs(np.median(np.diff(vh))))
        rows.append(dict(b=b, W=W, eW=eW, W_hi=float(np.nansum(th[mh]) * dvh)))
    return rows


def fit_h(z_pc, W, eW):
    """Weighted fit of W(z) = W0 exp(-z / h).

    ``z_pc`` heights (pc), ``W`` integrated intensities and ``eW`` their
    1-sigma errors (same unit; used as absolute sigmas).  Starts from
    W0 = max(W), h = 300 pc.  Returns (h_pc, sigma_h_pc, W0).  Raises if
    fewer than two points are given or an eW is zero.
    """

    def f(z, W0, h):
        return W0 * np.exp(-z / h)

    p, cov = curve_fit(
        f,
        z_pc,
        W,
        p0=[max(W), 300.0],
        sigma=eW,
        absolute_sigma=True,
        maxfev=10000,
    )
    return p[1], float(np.sqrt(cov[1, 1])), p[0]


def run(
    cfg,
    hi_loader,
    name_to_galactic,
    windows=None,
    positions=None,
    l=108.0,
    b=3.0,
    off_kms=None,
):
    """Fit OH (and, for reference, HI) scale heights in each velocity window.

    Returns a dict keyed by window label, each value a dict with keys
    d, R, z, W, eW, Whi, monotonic, and (when the OH run is monotonic in z)
    h, eh, W0, and (when the HI fit succeeds) h_hi, eh_hi.

    Geometry: z = d sin(b) in pc with the single window distance d (kpc)
    from ``window_distance`` at the representative (``l``, ``b``) deg.
    Gotchas (review findings D-R4-R6): "monotonic" means W strictly falls
    with SIGNED z, so slices that include b < 0 need care; with a single
    position the test is vacuously True and the fit then raises; HI fit
    failures are silently skipped (no h_hi key).
    """
    # No windows given: use the module's default velocity windows.
    if windows is None:
        windows = WINDOWS
    # No positions given: use every configured position.
    if positions is None:
        positions = cfg.positions
    results = {}
    # Each window is an independent distance -> independent fit.
    for label, (vlo, vhi) in windows.items():
        d, R = window_distance(cfg, vlo, vhi, l, b)
        rows = integrals(
            cfg,
            hi_loader,
            name_to_galactic,
            vlo,
            vhi,
            positions,
            off_kms=off_kms,
        )
        # Heights above the plane, pc (d is the heliocentric distance).
        b_arr = np.array([r["b"] for r in rows])
        z = d * 1e3 * np.sin(np.radians(b_arr))
        W = np.array([r["W"] for r in rows])
        eW = np.array([r["eW"] for r in rows])
        Whi = np.array([r["W_hi"] for r in rows])
        # Fit the OH exponential only if W falls strictly with z; a
        # non-monotonic run (clumps, arms) has no meaningful scale height.
        monotonic = bool(np.all(np.diff(W[np.argsort(z)]) < 0))
        res = dict(d=d, R=R, z=z, W=W, eW=eW, Whi=Whi, monotonic=monotonic)
        # Only a strictly falling W(z) gets an OH scale-height fit.
        if monotonic:
            h, eh, W0 = fit_h(z, W, eW)
            res.update(h=h, eh=eh, W0=W0)
        # HI reference fit with a nominal 5% error; any failure is
        # swallowed and simply leaves h_hi/eh_hi out of the result.
        try:
            hh, ehh, _ = fit_h(z, Whi, 0.05 * Whi)
            res.update(h_hi=hh, eh_hi=ehh)
        except Exception:
            pass
        results[label] = res
    return results
