"""OH line ratios: peak-velocity ratios per position and W(1667)/W(1665) vs
R_gal.

Usage::

    from ohreduce.analysis import ratios

    peaks = ratios.peak_ratios(cfg)                         # writes line_ratios.csv
    radial = ratios.ratio_vs_rgal(cfg, name_to_galactic)    # writes ratio_vs_Rgal.csv
    # both write into cfg.reduced_dir; LTE: 1665/1667 = 5/9, 1720/1667 = 1/9

Extracted from the AGBT19A_484 project's ``reduction/line_ratios.py``.  The
matplotlib ``figure()`` helper is dropped -- plotting stays per-project --
but the two CSV writers are otherwise verbatim (arithmetic unchanged):

  line_ratios.csv    one row per position: vpk = velocity of the smoothed
                     1667 II peak in the science window; r_65_67 and r_20_67
                     = T(1665)/T(1667) and T(1720)/T(1667) at vpk, errors
                     from the off-window rms of each smoothed spectrum.
  ratio_vs_Rgal.csv  channels of every position mapped v -> R_gal
                     (kinematics.rgal_of_v, same rotation curve as the
                     paper), W = sum T dv per 1.5 kpc bin summed over
                     positions; ratio = W67/W65 where 1665 is detected
                     (>2 sigma), else a 2-sigma lower limit W67/(2 e65).
                     LTE expectation 9/5.

``name_to_galactic`` is a callable ``name -> (l_deg, b_deg)``; it stays a
project extra (not a ``ProjectConfig`` field, see columns.py) so callers
inject their own.
"""

import numpy as np
import pandas as pd

from .. import products
from ..baseline import mad_sigma
from .kinematics import rgal_of_v

SMOOTH_KMS = 5  # boxcar for the peak-ratio measurement
# R_gal bin edges, kpc: 8.5, 10.0, ..., 19.0 (7 bins of 1.5 kpc).
RBIN_EDGES = np.arange(8.5, 20.0, 1.5)
# Optically thin LTE intensities 1612:1665:1667:1720 = 1:5:9:1, so
# W(1667)/W(1665) = 9/5 = 1.8 and T(1720)/T(1667) = 1/9.
LTE_RATIO = 9.0 / 5.0  # W(1667)/W(1665) in LTE


def _smooth(y, w):
    """Normalised ``w``-channel boxcar of ``y`` (same shape and unit).

    NaNs are replaced by 0 BEFORE smoothing, so every output within w/2
    channels of a flagged channel is biased toward zero (review finding
    D-R7; terminal.boxsmooth is the NaN-aware alternative).
    """
    k = np.ones(int(w)) / int(w)
    return np.convolve(np.nan_to_num(y), k, mode="same")


def _off_rms(v, y, win):
    """Robust (1.4826 MAD) rms of ``y`` outside the padded window ``win``.

    The emission-free region is v < win[0] - 20 or v > win[1] + 25 (km/s);
    note the low-side pad is 20 km/s here but 30 km/s in
    ``analysis.default_off_kms`` (review nit D-N5).  Returns K.
    """
    # Emission-free channels only, then the package's robust sigma.
    off = (v < win[0] - 20) | (v > win[1] + 25)
    return float(mad_sigma(y[off]))


def peak_ratios(cfg):
    """Per-position T(1665)/T(1667) and T(1720)/T(1667) at the 1667 peak.

    For each position: smooth the 1 km/s 1667 II spectrum with a
    ``SMOOTH_KMS`` boxcar, take vpk = velocity of its maximum inside
    ``cfg.protect_kms``, then read the equally smoothed 1665 and 1720
    spectra at vpk (linear interpolation; ``v`` must be ascending).
    Errors propagate the off-window rms of each smoothed spectrum in
    quadrature, floored at e_line / |T67|.  LTE (thin) expectations are
    5/9 = 0.56 and 1/9 = 0.11.  Writes ``cfg.reduced_dir/line_ratios.csv``
    with columns name, vpk, r_65_67, e65, r_20_67, e20 (rounded to 0.01).
    """
    win = cfg.protect_kms
    rows = []
    for name in cfg.positions:
        # Reference line: smoothed 1667 and its peak in the window.
        v67, y67 = products.read_post(cfg, name, "OH1667")
        dv = float(np.median(np.diff(v67)))
        # Boxcar width in channels (at least 1).
        w = max(1, int(round(SMOOTH_KMS / dv)))
        s67 = _smooth(y67, w)
        m = (v67 >= win[0]) & (v67 <= win[1])
        vpk = float(v67[m][np.nanargmax(s67[m])])
        t67 = float(np.interp(vpk, v67, s67))
        e67 = _off_rms(v67, s67, win)
        row = dict(name=name, vpk=vpk)
        # Satellite (1720) and the other main line (1665) at vpk.
        for key, line in (("65", "OH1665"), ("20", "OH1720")):
            vl, yl = products.read_post(cfg, name, line)
            sl = _smooth(yl, w)
            tl = float(np.interp(vpk, vl, sl))
            el = _off_rms(vl, sl, win)
            # Ratio and its quadrature error; if the line is exactly 0 the
            # relative-error form is undefined, so fall back to e_l / T67.
            r = tl / t67
            er = (
                abs(r) * np.sqrt((el / tl) ** 2 + (e67 / t67) ** 2)
                if tl != 0
                else el / t67
            )
            # Floor the error at e_l / |T67| (the 1-sigma ratio error
            # for a non-detection of the weaker line).
            row[f"r_{key}_67"] = round(r, 2)
            row[f"e{key}"] = round(max(er, el / abs(t67)), 2)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.reduced_dir / "line_ratios.csv", index=False)
    return df


def _binned_w(cfg, line, name_to_galactic):
    """W (K km/s) and error per R_gal bin, summed over all positions.

    Each channel of each position inside ``cfg.protect_kms`` is mapped to
    R_gal with ``rgal_of_v`` and binned on ``RBIN_EDGES`` (kpc); W[i] is
    the NaN-skipping sum of T dv over all positions, var[i] adds
    (rms dv)^2 per channel (independent channels).  Returns (W, eW), each
    shape (len(RBIN_EDGES) - 1,), in K km/s.
    """
    win = cfg.protect_kms
    nb = len(RBIN_EDGES) - 1
    W = np.zeros(nb)
    var = np.zeros(nb)
    # Sum every position's window into the shared R_gal bins.
    for name in cfg.positions:
        l, b = name_to_galactic(name)
        v, y = products.read_post(cfg, name, line)
        dv = float(np.median(np.diff(v)))
        rms = _off_rms(v, y, win)
        # Science-window channels only, mapped to galactocentric radius.
        m = (v >= win[0]) & (v <= win[1])
        R = rgal_of_v(v[m], l, b, cfg.r0_kpc, cfg.v0_kms)
        # NaN / out-of-range R gets an index outside 0..nb-1 and is skipped.
        idx = np.digitize(R, RBIN_EDGES) - 1
        # Accumulate this position's channels into each R_gal bin.
        for i in range(nb):
            k = idx == i
            # Bin has channels here: add their area and their noise variance.
            if k.any():
                W[i] += np.nansum(y[m][k]) * dv
                var[i] += (rms * dv) ** 2 * k.sum()
    return W, np.sqrt(var)


def ratio_vs_rgal(cfg, name_to_galactic):
    """W(1667)/W(1665) per R_gal bin (LTE thin value 9/5).

    Bins where W67 > 3 e67 are kept.  Where 1665 is detected
    (W65 > 2 e65) ``ratio`` = W67/W65 with quadrature error ``eratio``;
    otherwise ``ratio_lower_limit`` = W67 / (2 e65).  Writes
    ``cfg.reduced_dir/ratio_vs_Rgal.csv`` and returns it (columns R_mid
    kpc, W67, e67, W65, e65 in K km/s, ratio, eratio, ratio_lower_limit).
    """
    W67, e67 = _binned_w(cfg, "OH1667", name_to_galactic)
    W65, e65 = _binned_w(cfg, "OH1665", name_to_galactic)
    mid = 0.5 * (RBIN_EDGES[:-1] + RBIN_EDGES[1:])
    # Only bins with a >3-sigma 1667 detection are reported.
    keep = W67 > 3 * e67
    rows = []
    for i in np.where(keep)[0]:
        # 2-sigma 1665 detection -> measured ratio, else a lower limit.
        det65 = W65[i] > 2 * e65[i]
        rows.append(
            dict(
                R_mid=mid[i],
                W67=W67[i],
                e67=e67[i],
                W65=W65[i],
                e65=e65[i],
                ratio=W67[i] / W65[i] if det65 else np.nan,
                eratio=(
                    (W67[i] / W65[i])
                    * np.sqrt((e67[i] / W67[i]) ** 2 + (e65[i] / W65[i]) ** 2)
                    if det65
                    else np.nan
                ),
                ratio_lower_limit=np.nan if det65 else W67[i] / (2 * e65[i]),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(cfg.reduced_dir / "ratio_vs_Rgal.csv", index=False)
    return df
