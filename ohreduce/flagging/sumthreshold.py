"""SumThreshold RFI flagging of one time-frequency array.

Usage::

    from ohreduce.flagging import sumthreshold

    mask, rms = sumthreshold.st_flag2d(data, sigma=6.0, bgwidth=128)

``data`` is [integration, channel] (the transpose of the IDL code); NaN = no
data.  The bandpass, the per-integration gain and (``bgwidth``) a smooth
per-integration background are removed first, then windows of 1, 2, 4, ...
samples are tested along frequency and along time (Offringa et al. 2010,
MNRAS 405, 155).  Targets time-variable RFI.

Port of ``sumthreshold.pro``.  Works on plain arrays; ``flagging.rfi_clean``
applies it to GBT data.
"""

from __future__ import annotations

import numpy as np

from ..baseline import mad_sigma

try:  # optional accelerators (same results)
    import bottleneck as _bn
except ImportError:  # pragma: no cover
    _bn = None
try:
    import numba as _numba
except ImportError:  # pragma: no cover
    _numba = None

#: SumThreshold defaults (sumthreshold.pro; bgwidth as used in reduceM33.pro).
ST_DEFAULTS = dict(
    sigma=6.0,
    maxmf=64,
    maxmt=32,
    rho=1.5,
    niter=2,
    grow=0,
    chanfrac=0.6,
    intfrac=0.6,
    bgwidth=128,
    minexp=0.5,
)


def _nanmedian(a, axis):
    """``np.nanmedian`` (bottleneck's when installed: same values, ~5x faster);
    all-NaN slices give NaN without a warning."""
    if _bn is not None:
        return _bn.nanmedian(a, axis=axis)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _masked_median(data, mask, axis):
    """Median of the unmasked finite values along ``axis`` (NaN if none)."""
    return _nanmedian(np.where(mask | ~np.isfinite(data), np.nan, data), axis)


def robust_sigma(r, mask):
    """1.4826 * MAD of the unmasked finite values; NaN with fewer than 10."""
    v = r[(~mask) & np.isfinite(r)]
    if v.size < 10:
        return np.nan
    return float(mad_sigma(v))


def _interpol_extrap(xc, yc, x):
    """Linear interpolation that extrapolates beyond the end points (IDL
    INTERPOL)."""
    y = np.interp(x, xc, yc)
    if xc.size >= 2:
        lo, hi = x < xc[0], x > xc[-1]
        y[lo] = yc[0] + (yc[1] - yc[0]) * (x[lo] - xc[0]) / (xc[1] - xc[0])
        y[hi] = yc[-1] + (yc[-1] - yc[-2]) * (x[hi] - xc[-1]) / (
            xc[-1] - xc[-2]
        )
    return y


def st_background(r, mask, bw):
    """Smooth background along frequency per integration: medians of the
    unmasked residuals in blocks of ``bw`` channels (the last block also
    takes the remainder; at least ``bw // 2`` good channels), linearly
    interpolated between block centres and extrapolated beyond them."""
    nt, nc = r.shape
    bg = np.zeros_like(r)
    nb = nc // bw
    if nb < 2:
        return bg
    i0 = np.arange(nb) * bw
    i1 = np.where(np.arange(nb) == nb - 1, nc - 1, i0 + bw - 1)
    xc = 0.5 * (i0 + i1)
    x = np.arange(nc, dtype=float)
    ok = (~mask) & np.isfinite(r)
    rr = np.where(ok, r, np.nan)
    # all blocks but the last are bw wide: one reshaped median call
    nfull = (nb - 1) * bw
    yc = np.empty((nt, nb))
    nok = np.empty((nt, nb))
    yc[:, : nb - 1] = _nanmedian(rr[:, :nfull].reshape(nt, nb - 1, bw), axis=2)
    nok[:, : nb - 1] = ok[:, :nfull].reshape(nt, nb - 1, bw).sum(2)
    yc[:, nb - 1] = _nanmedian(rr[:, nfull:], axis=1)
    nok[:, nb - 1] = ok[:, nfull:].sum(1)
    yc[nok < bw // 2] = np.nan
    for t in range(nt):
        g = np.isfinite(yc[t])
        if g.sum() >= 2:
            bg[t] = _interpol_extrap(xc[g], yc[t, g], x)
        elif g.sum() == 1:
            bg[t] = yc[t, g][0]
    return bg


def st_residual(data, mask, bgwidth=None):
    """Fractional residual after removing the bandpass (per channel) and the
    gain (per integration), alternated 3 times; minus the smooth background
    when ``bgwidth``."""
    bp = _masked_median(data, mask, axis=0)
    g = None
    for _ in range(3):
        g = _masked_median(data / bp[None, :], mask, axis=1)
        bp = _masked_median(data / g[:, None], mask, axis=0)
    r = data / (bp[None, :] * g[:, None]) - 1.0
    if bgwidth:
        r = r - st_background(r, mask, int(bgwidth))
    return r


def _st_pass_np(r, mask, chi1, maxm, rho, axis):
    """numpy version of :func:`st_pass` (whole-array running sums)."""
    out = mask.copy()
    fin = np.isfinite(r)
    val0 = np.where(fin, r, 0.0)
    n = r.shape[axis]
    m = 1
    while m <= maxm and m < n:
        good = (~out) & fin
        val = val0 * good
        cs = np.cumsum(val, axis=axis)
        cc = np.cumsum(good, axis=axis, dtype=float)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        cs, cc = np.pad(cs, pad), np.pad(cc, pad)
        s = np.take(cs, np.arange(m, n + 1), axis) - np.take(
            cs, np.arange(0, n - m + 1), axis
        )
        c = np.take(cc, np.arange(m, n + 1), axis) - np.take(
            cc, np.arange(0, n - m + 1), axis
        )
        chi = chi1 / rho ** np.log2(m)
        hit = ((c > 0.5) & (np.abs(s) > chi * c)).astype(float)
        if hit.any():
            nw = n - m + 1
            ii = np.arange(n)
            lo = np.maximum(ii - m + 1, 0)
            hi = np.minimum(ii, nw - 1)
            hc = np.pad(np.cumsum(hit, axis=axis), pad)
            cnt = np.take(hc, hi + 1, axis) - np.take(hc, lo, axis)
            out |= cnt > 0.5
        m *= 2
    return out


def _st_freq_loop(r, fin, out, chi, m):
    """One window length ``m`` of :func:`st_pass` along frequency; flags
    ``out`` in place.  Compiled by numba."""
    nt, n = r.shape
    cs = np.zeros(n + 1)
    cc = np.zeros(n + 1)
    for t in range(nt):
        # Running sums of the samples not flagged at a smaller m.
        for i in range(n):
            good = fin[t, i] and not out[t, i]
            cs[i + 1] = cs[i] + (r[t, i] if good else 0.0)
            cc[i + 1] = cc[i] + (1.0 if good else 0.0)
        done = 0  # channels below this are already flagged by a hit window
        for j in range(n - m + 1):
            c = cc[j + m] - cc[j]
            if c > 0.5 and abs(cs[j + m] - cs[j]) > chi * c:
                for i in range(max(j, done), j + m):
                    out[t, i] = True
                done = j + m


def _st_time_loop(r, fin, out, chi, m):
    """One window length ``m`` of :func:`st_pass` along time; flags ``out``
    in place.  Channels are the inner loop (the fast axis in memory).
    Compiled by numba."""
    n, nc = r.shape
    cs = np.zeros((n + 1, nc))
    cc = np.zeros((n + 1, nc))
    for t in range(n):
        for i in range(nc):
            good = fin[t, i] and not out[t, i]
            cs[t + 1, i] = cs[t, i] + (r[t, i] if good else 0.0)
            cc[t + 1, i] = cc[t, i] + (1.0 if good else 0.0)
    for j in range(n - m + 1):
        for i in range(nc):
            c = cc[j + m, i] - cc[j, i]
            if c > 0.5 and abs(cs[j + m, i] - cs[j, i]) > chi * c:
                for t in range(j, j + m):
                    out[t, i] = True


if _numba is not None:
    _st_freq_loop = _numba.njit(cache=True)(_st_freq_loop)
    _st_time_loop = _numba.njit(cache=True)(_st_time_loop)


def st_pass(r, mask, chi1, maxm, rho, axis):
    """One SumThreshold pass along ``axis`` (1 = frequency, 0 = time).

    For M = 1, 2, 4, ... <= maxm (and < the axis length) a window is hit when
    the |mean of its unflagged finite samples| exceeds chi1 / rho**log2(M);
    every sample of a hit window is flagged.  Samples flagged at smaller M
    are left out of the sums at larger M.

    Compiled with numba when it is installed, else numpy; the masks are
    identical."""
    if _numba is None:
        return _st_pass_np(r, mask, chi1, maxm, rho, axis)
    r = np.ascontiguousarray(r, dtype=float)
    out = np.array(mask, dtype=bool, order="C")
    fin = np.isfinite(r)
    one_length = _st_freq_loop if axis == 1 else _st_time_loop
    m = 1
    while m <= maxm and m < r.shape[axis]:
        one_length(r, fin, out, float(chi1 / rho ** np.log2(m)), m)
        m *= 2
    return out


def st_flag2d(
    data,
    sigma=6.0,
    maxmf=64,
    maxmt=32,
    rho=1.5,
    niter=2,
    grow=0,
    chanfrac=0.6,
    intfrac=0.6,
    bgwidth=None,
):
    """SumThreshold mask of one [nint, nchan] array (NaN = no data, also
    returned as flagged).  Returns (mask, rms of the residual)."""
    nt, nc = data.shape
    mask = ~np.isfinite(data)
    rms = np.nan
    for _ in range(niter):
        r = st_residual(data, mask, bgwidth)
        s = robust_sigma(r, mask)
        if not np.isfinite(s) or s <= 0:
            break
        rms = s
        mask = st_pass(
            r, mask, sigma * s, maxmf, rho, axis=1
        )  # along frequency
        mask = st_pass(
            r, mask, sigma * s, maxmt, rho, axis=0
        )  # then along time
    if grow > 0:
        g0 = mask.copy()
        for k in range(1, min(grow, nc - 1) + 1):
            mask[:, k:] |= g0[:, :-k]
            mask[:, :-k] |= g0[:, k:]
    if chanfrac < 1:
        mask[:, mask.sum(0) > chanfrac * nt] = True
    if intfrac < 1:
        mask[mask.sum(1) > intfrac * nc, :] = True
    return mask, rms
