"""Simple stage-1 RFI cleaning: SumThreshold + running kurtosis, interpolated.

Usage
-----
    import dataclasses
    from ohreduce import calibrate
    cfg = dataclasses.replace(cfg, simple_flagging={})   # defaults below
    calibrate.reduce_session(cfg, raw_dir)               # stage 1, simple mode
    # stages 2 and 3 exactly as in the full recipe; then, per position/window:
    from ohreduce import simple
    simple.write_source_pickle(cfg, "M31-5", "IF1_OH")       # sessions + total

This is the Python/dysh port of the GBTIDL reference reduction
(``reduceM33.pro``, ``sumthreshold.pro``, ``kurtclean.pro``):
per session, before calibration, every scan's raw records (each IF, pol and
switching state) are cleaned in memory by

1. SumThreshold (Offringa et al. 2010, MNRAS 405, 155) on the time-frequency
   array of each (sig, cal) state, after removing the bandpass, the
   per-integration gain and (``bgwidth``) a smooth per-integration
   background.  Targets time-variable RFI.
2. Running excess kurtosis along frequency (Minter 2025, GBT Memo 318) of
   each integration's total power (cal-on and cal-off averaged), per sig
   state.  Targets steady narrowband RFI.  Kurtosis is even in the
   deviations, so dips score exactly like peaks.  Inside the protected line
   ranges a channel is replaced only above ``kmax``.
   Adapted from Minter's GBTIDL routine FSKURTOSISFLAG (in that memo), by
   way of ``kurtclean.pro``.

Bad channels are REPLACED by linear interpolation between the nearest good
channels (as GBTIDL's REPLACE), not masked.  Interpolated channels carry no
noise; the fraction replaced per channel is kept (``interp_frac``) so the
noise model can account for it.  Because the cleaning happens before the
fold, a carrier interpolated in both switching phases leaves no fold ghost.

The raw SDFITS on disk is never changed: astropy memory-maps it
copy-on-write, and the cleaned values live only in this process's
``GBTFITSLoad``, from which dysh ``getfs`` then calibrates.

Array convention: [integration, channel] (the transpose of the IDL code).
"""

from __future__ import annotations

import numpy as np

from .baseline import mad_sigma

C_KMS = 299792.458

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
#: Kurtosis defaults (kurtclean.pro; tight=5 and okpad=40 as in reduceM33.pro).
KURT_DEFAULTS = dict(
    kwidth=50, klimit=2.25, kmax=15.0, tight=5, okpad=40.0, narrow=None
)
#: Session-level kurtosis (same test on the session-averaged raw spectrum).
#: ``narrow=5``: inside a protected range, runs of <= 5 replaced channels
#: (~1 km/s at 1 kHz) are carriers, not lines, and are replaced anyway.
#: ``wide=12``, ``max_gap=12``: hits (found without protection) merged across
#: gaps of <= 12 channels into clusters; a cluster wider than 12 channels that
#: overlaps a protected range is a carrier COMB inside the line window.
#: Interpolating the raw records cannot remove it (its neighbours are comb
#: too), so it is replaced in that session's CALIBRATED average instead, by
#: ``comb_fill`` below (``wide=None``: leave it).
#: ``catalogue``: ((center_hz, halfwidth_hz), ...) topocentric carriers from
#: other sessions (:func:`build_carrier_catalogue`, second pass); their
#: channels are interpolated in every session, and a catalogue comb inside a
#: protected range is masked wherever this session shows any of it.
#: ``join=50``: the comb spans of a (position, IF) are shared by its pols and
#: merged across gaps of <= 50 channels (~9 km/s at 1 kHz): the comb between
#: two detected clusters can be too evenly filled for the kurtosis test.
#: ``comb_fill="interp"``: a comb span is replaced by a straight line between
#: its neighbours in the calibrated session average (a NaN there would blank
#: the channel in every combine, which needs all inputs finite, and cut a
#: hole in the line when one session has the comb); "nan" masks instead.
SESSION_KURT_DEFAULTS = dict(
    KURT_DEFAULTS,
    narrow=5,
    wide=12,
    max_gap=12,
    join=50,
    comb_fill="interp",
    catalogue=(),
)
#: simple_flagging defaults: all three cleaners on, Tsys cut 30 K
#: (reduceM33.pro).
SIMPLE_DEFAULTS = dict(
    sumthreshold={}, kurtosis={}, session_kurtosis={}, tsys_max=30.0
)


def merged_params(simple_flagging):
    """``cfg.simple_flagging`` with every default filled in.

    ``{"sumthreshold": None}``, ``{"kurtosis": None}`` or
    ``{"session_kurtosis": None}`` switches that cleaner off; a dict
    overrides individual keys."""
    unknown = set(simple_flagging or {}) - set(SIMPLE_DEFAULTS)
    if unknown:
        raise ValueError(f"simple_flagging: unknown keys {sorted(unknown)}")
    p = dict(SIMPLE_DEFAULTS)
    p.update(simple_flagging or {})
    for key, dflt in (
        ("sumthreshold", ST_DEFAULTS),
        ("kurtosis", KURT_DEFAULTS),
        ("session_kurtosis", SESSION_KURT_DEFAULTS),
    ):
        if p[key] is not None:
            unknown = set(p[key]) - set(dflt)
            if unknown:
                raise ValueError(
                    f"simple_flagging[{key!r}]: unknown keys {sorted(unknown)}"
                )
            p[key] = {**dflt, **p[key]}
    return p


# ----------------------------------------------------------------- helpers

try:  # optional accelerators (same results)
    import bottleneck as _bn
except ImportError:  # pragma: no cover
    _bn = None
try:
    import numba as _numba
except ImportError:  # pragma: no cover
    _numba = None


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


def interp_bad(y, bad):
    """Replace ``bad`` finite channels of ``y`` in place by linear
    interpolation between the nearest good channels (nearest good value
    beyond the ends).  NaN channels stay NaN.  Fewer than 2 good: no change."""
    fin = np.isfinite(y)
    good = np.flatnonzero(~bad & fin)
    fix = np.flatnonzero(bad & fin)
    if good.size < 2 or fix.size == 0:
        return y
    y[fix] = np.interp(fix, good, y[good])  # clamps at the ends = nearest good
    return y


def runs(v):
    """(begin, end) inclusive index arrays of the runs of nonzero ``v``."""
    vi = (np.asarray(v) != 0).astype(int)
    d = np.diff(np.concatenate([[0], vi, [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


# ------------------------------------------------------------ SumThreshold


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


# ---------------------------------------------------------------- kurtosis


def _running_kurtosis_np(x, kw):
    """numpy version of :func:`running_kurtosis` (sliding view)."""
    from numpy.lib.stride_tricks import sliding_window_view

    n = x.size
    k = np.zeros(n)
    m = 2 * kw + 1
    win = sliding_window_view(x, m)
    ok = np.isfinite(win).all(axis=1)
    if not ok.any():
        return k
    w = win[ok]
    d = w - w.mean(axis=1, keepdims=True)
    d2 = d * d
    m2 = d2.sum(axis=1)
    m4 = (d2 * d2).sum(axis=1)
    var = m2 / (m - 1.0)
    kk = np.zeros(win.shape[0])
    g = np.flatnonzero(ok)
    pos = var > 0
    kk[g[pos]] = m4[pos] / (m * var[pos] ** 2) - 3.0
    k[kw : n - kw] = kk
    return k


def _merge_moments(na, a1, a2, a3, a4, nb, b1, b2, b3, b4):
    """Mean and central-moment sums (orders 2-4) of the union of two disjoint
    samples A and B from those of each (Pebay 2008, SAND2008-6212).  Compiled
    by numba."""
    n = na + nb
    d = b1 - a1
    dn = d / n
    t = d * dn * na * nb
    m1 = a1 + dn * nb
    m2 = a2 + b2 + t
    m3 = a3 + b3 + t * dn * (na - nb) + 3.0 * dn * (na * b2 - nb * a2)
    m4 = (
        a4
        + b4
        + t * dn * dn * (na * na - na * nb + nb * nb)
        + 6.0 * dn * dn * (na * na * b2 + nb * nb * a2)
        + 4.0 * dn * (na * b3 - nb * a3)
    )
    return m1, m2, m3, m4


def _running_kurtosis_blocks(x, kw):
    """Block-merging version of :func:`running_kurtosis`, compiled by numba.

    The channels are cut into blocks one window (m = 2*kw+1) long.  Any
    window is the tail of one block plus the head of the next, so its moments
    come from a single merge of the two partial blocks: the cost per channel
    does not depend on ``kw``.  Nothing is ever subtracted from a running
    total, so a very strong spike does not spoil the precision of the windows
    after it (plain cumulative sums do)."""
    n = x.size
    m = 2 * kw + 1
    k = np.zeros(n)
    tail = np.zeros((m, 4))  # moments of block channels i..m-1
    tail_bad = np.zeros(m, np.bool_)  # ... which hold a non-finite value
    for start in range(0, n - m + 1, m):
        # Tails of this block, grown leftwards from its last channel.
        for i in range(m - 1, -1, -1):
            v = x[start + i]
            bad = not np.isfinite(v)
            if bad:
                v = 0.0
            if i == m - 1:
                tail[i, 0] = v
                tail[i, 1:] = 0.0
                tail_bad[i] = bad
                continue
            p = tail[i + 1]
            tail[i, 0], tail[i, 1], tail[i, 2], tail[i, 3] = _merge_moments(
                float(m - 1 - i),
                p[0],
                p[1],
                p[2],
                p[3],
                1.0,
                v,
                0.0,
                0.0,
                0.0,
            )
            tail_bad[i] = bad or tail_bad[i + 1]
        # Windows starting at block channel j: tail j + j channels of the
        # next block (its head h1..h4, grown rightwards).
        h1 = h2 = h3 = h4 = 0.0
        for j in range(min(m, n - m + 1 - start)):
            if j > 0:
                v = x[start + m + j - 1]
                if not np.isfinite(v):
                    break  # in every later window of this block too
                h1, h2, h3, h4 = _merge_moments(
                    float(j - 1), h1, h2, h3, h4, 1.0, v, 0.0, 0.0, 0.0
                )
            if tail_bad[j]:
                continue
            p = tail[j]
            _, m2, _, m4 = _merge_moments(
                float(m - j), p[0], p[1], p[2], p[3], float(j), h1, h2, h3, h4
            )
            var = m2 / (m - 1.0)
            if var > 0:
                k[start + j + kw] = m4 / (m * var * var) - 3.0
    return k


if _numba is not None:
    _merge_moments = _numba.njit(cache=True)(_merge_moments)
    _running_kurtosis_blocks = _numba.njit(cache=True)(
        _running_kurtosis_blocks
    )


def running_kurtosis(x, kw):
    """Excess kurtosis (IDL KURTOSIS definition: m4 / (m * var**2) - 3 with
    the sample variance) of the 2*kw+1 channels centred on each channel; 0 at
    the edges, for windows holding a NaN, and for flat windows.

    The moments are central, about each window's own mean.  Compiled with
    numba when it is installed, else numpy; the two agree to rounding."""
    x = np.ascontiguousarray(x, dtype=float)
    if x.size < 2 * kw + 2 or np.isfinite(x).sum() < 2 * kw + 1:
        return np.zeros(x.size)
    if _numba is not None:
        return _running_kurtosis_blocks(x, int(kw))
    return _running_kurtosis_np(x, kw)


def kurt_tighten(c, bad, nsig):
    """Keep only the channels of each flagged stretch that deviate by more
    than ``nsig`` rms from a line joining the medians of the 5 channels on
    either side, plus one channel either side (kc_tighten)."""
    n = c.size
    out = np.zeros(n, bool)
    b, e = runs(bad)
    if b.size == 0:
        return out
    wf = np.flatnonzero(np.isfinite(c))
    if wf.size < 10:
        return np.asarray(bad, bool).copy()
    dd = c[wf[1:]] - c[wf[:-1]]
    rms = float(mad_sigma(dd)) / np.sqrt(2.0)

    def side_median(a, z):
        if z < a:
            return np.nan
        v = c[a : z + 1]
        v = v[np.isfinite(v)]
        return np.median(v) if v.size else np.nan

    for br, er in zip(b, e):
        l0, l1 = max(br - 5, 0), br - 1
        r0, r1 = er + 1, min(er + 5, n - 1)
        yl, yr = side_median(l0, l1), side_median(r0, r1)
        if not np.isfinite(yl):
            yl = yr
        if not np.isfinite(yr):
            yr = yl
        if not np.isfinite(yl):
            continue
        xx = np.arange(br, er + 1, dtype=float)
        xl, xr = 0.5 * (l0 + l1), 0.5 * (r0 + r1)
        base = (
            yl + (yr - yl) * (xx - xl) / (xr - xl)
            if xr > xl
            else np.full(xx.size, yl)
        )
        dev = np.abs(c[br : er + 1] - base)
        out[br + np.flatnonzero(dev > nsig * rms)] = True
    g = out.copy()
    out[1:] |= g[:-1]
    out[:-1] |= g[1:]
    return out


def kurtosis_bad(
    c,
    protect=None,
    kwidth=50,
    klimit=2.25,
    kmax=15.0,
    tight=5,
    narrow=None,
    **_,
):
    """Channels of one total-power spectrum ``c`` to replace.

    ``protect``: bool [nchan], channels that may hold a real line; they are
    replaced only where the kurtosis exceeds ``kmax`` (``kmax=None``: never)
    or, with ``narrow``, where they belong to a replaced run at most
    ``narrow`` channels wide found WITHOUT protection (a carrier is 1-2
    channels; a line is many).  ``tight``: see :func:`kurt_tighten` (None =
    the whole stretch)."""
    kk = running_kurtosis(c, kwidth)
    raw = kk > klimit

    def finish(bad):
        if tight is not None and bad.any():
            bad = kurt_tighten(c, bad, tight)
        return bad & np.isfinite(c)

    bad = raw.copy()
    if protect is not None:
        keep = protect if kmax is None else protect & (kk < kmax)
        bad &= ~keep
    bad = finish(bad)
    if protect is not None and narrow:
        free = finish(raw)
        for b, e in zip(*runs(free)):
            if e - b + 1 <= narrow and protect[b : e + 1].any():
                bad[b : e + 1] = True
    return bad


def protect_topo_ranges_hz(rests_hz, ranges_kms, okpad=40.0):
    """[(fmin, fmax)] topocentric Hz ranges protecting each line's radio
    velocity range widened by ``okpad`` km/s each side (kc_okranges)."""
    out = []
    for rest, (v0, v1) in zip(rests_hz, ranges_kms):
        lo, hi = min(v0, v1) - okpad, max(v0, v1) + okpad
        out.append((rest * (1 - hi / C_KMS), rest * (1 - lo / C_KMS)))
    return out


# -------------------------------------------------------- one scan's block


def clean_block(
    data,
    intnum,
    sig,
    cal,
    exposure,
    freq_hz=None,
    protect_hz=(),
    sumthreshold=None,
    kurtosis=None,
):
    """Clean one scan's records of one (IF, pol, feed) IN PLACE.

    ``data`` [nrow, nchan] raw counts; ``intnum``, ``sig``, ``cal`` (bool),
    ``exposure`` per row; ``freq_hz`` [nrow, nchan] each row's topocentric
    axis (needed only with ``protect_hz``).  ``sumthreshold`` / ``kurtosis``:
    parameter dicts (see ``ST_DEFAULTS`` / ``KURT_DEFAULTS``) or None = off.

    Returns a dict: ``st`` and ``kurt`` [nrow, nchan] bool replaced cells,
    ``n_int`` full-length integrations, ``rms`` per (sig, cal) state,
    ``skipped`` reason or None."""
    data = np.asarray(data)
    nrow, nchan = data.shape
    intnum = np.asarray(intnum)
    sig, cal = np.asarray(sig, bool), np.asarray(cal, bool)
    st_rows = np.zeros((nrow, nchan), bool)
    k_rows = np.zeros((nrow, nchan), bool)
    out = dict(st=st_rows, kurt=k_rows, n_int=0, rms={}, skipped=None)
    ulist = np.unique(intnum)
    t_of_row = np.searchsorted(ulist, intnum)

    # ---- SumThreshold over the (sig, cal) states
    if sumthreshold is not None:
        p = dict(sumthreshold)
        minexp = p.pop("minexp", 0.5)
        expo = np.asarray(exposure, float)
        short = np.zeros(ulist.size, bool)
        if minexp > 0:
            short[t_of_row[expo < minexp * np.median(expo)]] = True
        out["n_int"] = int((~short).sum())
        if ulist.size < 4 or (~short).sum() < 4:
            out["skipped"] = "fewer than 4 full-length integrations"
        else:
            smask = np.zeros((ulist.size, nchan), bool)
            for s in (False, True):
                for cs in (False, True):
                    rows = np.flatnonzero((sig == s) & (cal == cs))
                    if rows.size == 0:
                        continue
                    arr = np.full((ulist.size, nchan), np.nan)
                    t = t_of_row[rows]
                    keep = ~short[t]
                    arr[t[keep]] = data[rows[keep]]
                    m, rms = st_flag2d(arr, **p)
                    out["rms"][(bool(s), bool(cs))] = rms
                    smask |= m & np.isfinite(arr)  # only NEW flags
            for r in range(nrow):
                bad = smask[t_of_row[r]]
                if bad.any():
                    y = data[r].astype(float)
                    interp_bad(y, bad)
                    data[r] = y
                    st_rows[r] = bad & np.isfinite(y)

    # ---- running kurtosis per (integration, sig state)
    if kurtosis is not None:
        for t in range(ulist.size):
            for s in (False, True):
                rows = np.flatnonzero((t_of_row == t) & (sig == s))
                if rows.size == 0:
                    continue
                c = data[rows].astype(float).mean(0)  # total power, as gettp
                protect = None
                if len(protect_hz) and freq_hz is not None:
                    f = freq_hz[rows[0]]
                    protect = np.zeros(nchan, bool)
                    for lo, hi in protect_hz:
                        protect |= (f >= lo) & (f <= hi)
                bad = kurtosis_bad(c, protect, **kurtosis)
                if not bad.any():
                    continue
                for r in rows:
                    y = data[r].astype(float)
                    interp_bad(y, bad)
                    data[r] = y
                    k_rows[r] = bad & np.isfinite(y)
    return out


# ------------------------------------------------------------- dysh glue


def _row_freqs(hdu, rows, nchan):
    """[nrow, nchan] topocentric sky frequency [Hz] of each raw row (FITS
    axis keywords CRVAL1/CDELT1/CRPIX1; CRPIX1 is 1-based)."""
    crval, cdelt, crpix = (
        np.asarray(hdu.data[k][rows], float)
        for k in ("CRVAL1", "CDELT1", "CRPIX1")
    )
    ch = np.arange(nchan, dtype=float)[None, :] + 1.0
    return crval[:, None] + (ch - crpix[:, None]) * cdelt[:, None]


def clean_scans_inplace(
    sdf, scans, ifnum, plnum, fdnum=0, params=None, protect_hz=()
):
    """Clean the raw records of ``scans`` (one IF, pol, feed) in the memory
    of the dysh ``GBTFITSLoad`` ``sdf``; the file on disk is not changed.

    Scan by scan, every switching state of one (IF, pol, feed) together, as
    reduceM33.pro.  ``params`` from :func:`merged_params`; ``protect_hz``
    topocentric [(fmin, fmax)] ranges for the kurtosis cleaner.

    Returns (rows, interp) where ``rows`` is one QA dict per scan and
    ``interp`` [nchan] the fraction of this selection's records replaced in
    each raw channel (None when nothing was selected)."""
    p = merged_params(params)
    idx = sdf._index
    sel = idx[
        idx["SCAN"].isin(list(scans))
        & (idx["IFNUM"] == ifnum)
        & (idx["PLNUM"] == plnum)
        & (idx["FDNUM"] == fdnum)
    ]
    qa, n_rep, n_rec = [], None, 0
    for (scan, fi, bt), g in sel.groupby(["SCAN", "FITSINDEX", "BINTABLE"]):
        hdu = sdf._sdf[int(fi)]._bintable[int(bt)]
        rows = g["ROW"].to_numpy()
        col = hdu.data["DATA"]
        data = np.array(col[rows], float)
        nchan = data.shape[1]
        freq = (
            _row_freqs(hdu, rows, nchan)
            if (len(protect_hz) and p["kurtosis"] is not None)
            else None
        )
        sig = g["SIG"].astype(str).str.strip().eq("T").to_numpy()
        cal = g["CAL"].astype(str).str.strip().eq("T").to_numpy()
        out = clean_block(
            data,
            g["INTNUM"].to_numpy(),
            sig,
            cal,
            g["EXPOSURE"].to_numpy(float),
            freq,
            protect_hz,
            p["sumthreshold"],
            p["kurtosis"],
        )
        col[rows] = data.astype(col.dtype)
        rep = out["st"] | out["kurt"]
        n_rep = rep.sum(0) if n_rep is None else n_rep + rep.sum(0)
        n_rec += len(rows)
        qa.append(
            dict(
                scan=int(scan),
                ifnum=int(ifnum),
                plnum=int(plnum),
                n_rows=len(rows),
                n_int=out["n_int"],
                pct_sumthreshold=100.0 * out["st"].mean(),
                pct_kurtosis=100.0 * out["kurt"].mean(),
                st_skipped=out["skipped"],
            )
        )
    return qa, (None if n_rep is None else n_rep / max(n_rec, 1))


def wide_clusters(hits, protect, max_gap=12, wide=12):
    """(begin, end) channel ranges of clusters of ``hits`` (runs merged
    across gaps of <= ``max_gap`` channels) wider than ``wide`` channels that
    overlap ``protect`` (bool [nchan]; None = nowhere)."""
    if protect is None or wide is None:
        return []
    b, e = runs(hits)
    out = []
    i = 0
    while i < b.size:
        j = i
        while j + 1 < b.size and b[j + 1] - e[j] - 1 <= max_gap:
            j += 1
        lo, hi = int(b[i]), int(e[j])
        if hi - lo + 1 > wide and protect[lo : hi + 1].any():
            out.append((lo, hi))
        i = j + 1
    return out


def fill_runs_linear(spec, mask, k=10):
    """Replace each run of ``mask`` in a time-averaged Spectrum (in place) by
    a straight line between the medians of the ``k`` unmasked channels on
    either side (one side only at a band edge; NaN if neither).  Returns the
    number of channels filled."""
    d = spec._data
    y = np.array(np.ma.getdata(d), float, copy=True)
    mask = np.asarray(mask, bool)
    b, e = runs(mask)
    for lo, hi in zip(b, e):
        lo, hi = int(lo), int(hi)
        left = y[max(0, lo - k) : lo][~mask[max(0, lo - k) : lo]]
        right = y[hi + 1 : hi + 1 + k][~mask[hi + 1 : hi + 1 + k]]
        a = np.nanmedian(left) if np.isfinite(left).any() else np.nan
        c = np.nanmedian(right) if np.isfinite(right).any() else np.nan
        if not np.isfinite(a):
            a = c
        if not np.isfinite(c):
            c = a
        # the medians sit at the centres of their k-channel blocks
        xl, xr = lo - 0.5 * (k + 1), hi + 0.5 * (k + 1)
        y[lo : hi + 1] = a + (c - a) * (np.arange(lo, hi + 1) - xl) / (xr - xl)
    m = np.ma.getmaskarray(d) & ~mask
    spec._data = np.ma.array(y, mask=m)
    try:  # read-only in some dysh versions
        spec.mask = m
    except Exception:
        pass
    return int(mask.sum())


def join_spans(spans, gap_hz=0.0):
    """Union of (lo_hz, hi_hz) spans, merging spans less than ``gap_hz``
    apart; sorted by frequency."""
    out = []
    for lo, hi in sorted((min(a, b), max(a, b)) for a, b in spans):
        if out and lo - out[-1][1] <= gap_hz:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(o) for o in out]


def session_kurtosis_inplace(
    sdf, scans, ifnum, plnum, fdnum=0, kparams=None, protect_hz=()
):
    """Steady carriers too weak to see in one dump: the running-kurtosis test
    on the SESSION-averaged raw spectrum, then interpolation in every record.

    Per switching state, every record of ``scans`` (one IF, pol, feed) is
    averaged on the topocentric grid of the state's first record (each record
    shifted by a whole number of channels, so a carrier at a fixed sky
    frequency stays in one channel despite Doppler tracking).
    :func:`kurtosis_bad` on that average minus its running median over the
    kurtosis window (the bandpass, which averaging does not shrink;
    ``kparams``, protected ``protect_hz`` as for the per-dump test) gives bad
    sky frequencies; the union over both states is interpolated in EVERY
    record, each through its own frequency axis, so a carrier is removed in
    both switching phases.

    Wide in-window carrier combs (:func:`wide_clusters`, ``wide`` /
    ``max_gap``) are returned as topocentric (lo, hi) ranges for the caller
    to MASK in the calibrated average; their channels are still
    interpolated here so that the fold leaves no ghost.

    With ``kparams["catalogue"]`` (carriers from other sessions), catalogue
    channels are interpolated too, and catalogue combs inside a protected
    range are masked where this session has any unprotected hit in them.

    Returns a dict: ``bad_hz`` flagged topocentric frequencies [Hz],
    ``n_rep`` per raw channel the number of records changed (None if no
    data), ``wide_hz`` (lo_hz, hi_hz) comb ranges to mask, ``free_hz`` every
    hit of the test WITHOUT protection (for the cross-session catalogue) and
    ``vframe_kms`` the median VFRAME of the records [km/s]."""
    kp = dict(KURT_DEFAULTS if kparams is None else kparams)
    idx = sdf._index
    sel = idx[
        idx["SCAN"].isin(list(scans))
        & (idx["IFNUM"] == ifnum)
        & (idx["PLNUM"] == plnum)
        & (idx["FDNUM"] == fdnum)
    ]
    out = dict(
        bad_hz=np.array([]),
        n_rep=None,
        wide_hz=[],
        free_hz=np.array([]),
        vframe_kms=np.nan,
        chan_hz=np.nan,
    )
    if sel.empty:
        return out
    vf = []
    blocks = []  # (hdu, rows, data, crval, cdelt, crpix, sig)
    for (fi, bt), g in sel.groupby(["FITSINDEX", "BINTABLE"]):
        hdu = sdf._sdf[int(fi)]._bintable[int(bt)]
        rows = g["ROW"].to_numpy()
        crval, cdelt, crpix = (
            np.asarray(hdu.data[k][rows], float)
            for k in ("CRVAL1", "CDELT1", "CRPIX1")
        )
        blocks.append(
            (
                hdu,
                rows,
                np.array(hdu.data["DATA"][rows], float),
                crval,
                cdelt,
                crpix,
                g["SIG"].astype(str).str.strip().eq("T").to_numpy(),
            )
        )
        try:
            vf.append(np.asarray(hdu.data["VFRAME"][rows], float))
        except (KeyError, ValueError):
            pass
    if vf:
        out["vframe_kms"] = float(np.median(np.concatenate(vf))) / 1e3
    out["chan_hz"] = float(
        np.median(np.abs(np.concatenate([b[4] for b in blocks])))
    )
    cat = list(kp.get("catalogue") or ())
    nchan = blocks[0][2].shape[1]
    ch = np.arange(nchan)
    bad_hz = []
    wide_hz = []
    free_hz = []
    for state in (True, False):
        ref = None
        acc = np.zeros(nchan)
        cnt = np.zeros(nchan)
        for _, _, data, crval, cdelt, crpix, sig in blocks:
            for r in np.flatnonzero(sig == state):
                if ref is None:
                    ref = (crval[r], cdelt[r], crpix[r])
                    f_ref = ref[0] + (ch + 1 - ref[2]) * ref[1]
                # channel of this record holding the reference channel 0's sky
                # frequency
                off = int(
                    np.rint((f_ref[0] - crval[r]) / cdelt[r] + crpix[r] - 1)
                )
                lo, hi = max(0, -off), min(nchan, nchan - off)
                y = data[r, lo + off : hi + off]
                ok = np.isfinite(y)
                acc[lo:hi][ok] += y[ok]
                cnt[lo:hi][ok] += 1
        if ref is None:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.where(cnt >= 0.5 * cnt.max(), acc / cnt, np.nan)
        protect = None
        if len(protect_hz):
            protect = np.zeros(nchan, bool)
            for flo, fhi in protect_hz:
                protect |= (f_ref >= flo) & (f_ref <= fhi)
        # The session average has ~sqrt(N) less noise but the same bandpass,
        # so within a window the bandpass slope, not the noise, would set the
        # spread and hide a carrier: test the running-median residual.
        from .staged_flagging import _highpass

        hp = _highpass(avg, 2 * int(kp["kwidth"]) + 1)
        bad = kurtosis_bad(hp, protect, **kp)
        free = kurtosis_bad(hp, None, **{**kp, "narrow": None})
        free_hz.append(f_ref[free])
        spans = []
        if kp.get("wide") is not None and protect is not None:
            spans += wide_clusters(
                free, protect, kp.get("max_gap", 12), kp["wide"]
            )
        if cat:
            catm = np.zeros(nchan, bool)
            for c0, h in cat:
                catm |= np.abs(f_ref - c0) <= h
            bad |= catm  # interpolate catalogue carriers
            if kp.get("wide") is not None and protect is not None:
                # catalogue comb inside a protected range: mask where active
                # here
                spans += [
                    (lo, hi)
                    for lo, hi in wide_clusters(
                        catm, protect, kp.get("max_gap", 12), kp["wide"]
                    )
                    if free[lo : hi + 1].any()
                ]
        for lo, hi in spans:
            bad[lo : hi + 1] = True  # interpolate the whole span (no ghost)
            fa, fb = f_ref[max(lo - 1, 0)], f_ref[min(hi + 1, nchan - 1)]
            wide_hz.append((min(fa, fb), max(fa, fb)))
        bad_hz.append(f_ref[bad])
    bad_hz = np.unique(np.concatenate(bad_hz)) if bad_hz else np.array([])
    n_rep = np.zeros(nchan)
    out.update(
        bad_hz=bad_hz,
        n_rep=n_rep,
        wide_hz=wide_hz,
        free_hz=(
            np.unique(np.concatenate(free_hz)) if free_hz else np.array([])
        ),
    )
    if bad_hz.size == 0:
        return out
    for hdu, rows, data, crval, cdelt, crpix, sig in blocks:
        col = hdu.data["DATA"]
        changed = False
        for r in range(len(rows)):
            c = np.rint((bad_hz - crval[r]) / cdelt[r] + crpix[r] - 1).astype(
                int
            )
            c = c[(c >= 0) & (c < nchan)]
            if c.size == 0:
                continue
            bad = np.zeros(nchan, bool)
            bad[c] = True
            bad &= np.isfinite(data[r])
            interp_bad(data[r], bad)
            n_rep += bad
            changed = True
        if changed:
            col[rows] = data.astype(col.dtype)
    return out


def reduce_todo(cfg, sdf, session, todo, fdnum=0, verbose=True):
    """Stage 1 in simple mode (called by ``calibrate.reduce_session`` when
    ``cfg.simple_flagging`` is set): for each (source, name, scans, IF, pol)
    clean in memory, drop scans with mean Tsys above ``tsys_max``, then
    ``getfs(...).timeaverage(weights="tsys")`` and LSRK, exactly as the
    legacy path.  Writes the frozen cache pickle plus an
    ``*.interp.npy`` sidecar (fraction replaced per channel).
    Returns the per-scan QA rows."""
    import pickle
    from .calibrate import cache_path

    p = merged_params(cfg.simple_flagging)
    kp = p["kurtosis"] or {}
    qa_rows = []
    hit_rows = []
    # Phase 1: clean every (position, IF, pol) in memory and find its comb
    # spans; phase 2 averages, once the spans are shared between the pols.
    found = []
    for src, name, scans, ifnum, plnum in todo:
        rests, ranges = cfg.line_protect_list(cfg.window_of(ifnum))
        protect_hz = protect_topo_ranges_hz(
            rests, ranges, kp.get("okpad", 40.0)
        )
        rows, interp = clean_scans_inplace(
            sdf, scans, ifnum, plnum, fdnum, p, protect_hz
        )
        n_sess_hz = 0
        wide_hz = []
        chan_hz = np.nan
        if p["session_kurtosis"] is not None:
            sk = p["session_kurtosis"]
            so = session_kurtosis_inplace(
                sdf,
                scans,
                ifnum,
                plnum,
                fdnum,
                sk,
                protect_topo_ranges_hz(rests, ranges, sk.get("okpad", 40.0)),
            )
            bad_hz, n_rep, wide_hz = so["bad_hz"], so["n_rep"], so["wide_hz"]
            hit_rows += [
                dict(
                    session=session,
                    name=name,
                    ifnum=int(ifnum),
                    plnum=int(plnum),
                    f_hz=float(f),
                    vframe_kms=so["vframe_kms"],
                    chan_hz=so["chan_hz"],
                )
                for f in so["free_hz"]
            ]
            n_sess_hz = int(bad_hz.size)
            chan_hz = so["chan_hz"]
            n_rec = sum(r["n_rows"] for r in rows)
            if interp is not None and n_rep is not None and n_rec:
                interp = np.minimum(interp + n_rep / n_rec, 1.0)
        found.append(
            [
                src,
                name,
                scans,
                ifnum,
                plnum,
                rows,
                interp,
                n_sess_hz,
                wide_hz,
                chan_hz,
            ]
        )
    # A carrier comb is in both pols: each pol masks the union of the pols'
    # spans for that (position, IF), joined across gaps of <= ``join``
    # channels (the comb between two detected clusters is too evenly filled
    # for the kurtosis test to see).
    sk = p["session_kurtosis"] or {}
    groups = {}
    for f in found:
        groups.setdefault((f[1], f[3]), []).append(f)
    for fs in groups.values():
        spans = [w for f in fs for w in f[8]]
        ch = (
            np.nanmedian([f[9] for f in fs])
            if any(np.isfinite(f[9]) for f in fs)
            else np.nan
        )
        gap = sk.get("join", 0) * ch if np.isfinite(ch) else 0.0
        joined = join_spans(spans, gap)
        for f in fs:
            f[8] = joined
    for (
        src,
        name,
        scans,
        ifnum,
        plnum,
        rows,
        interp,
        n_sess_hz,
        wide_hz,
        _,
    ) in found:
        for r in rows:
            r.update(
                session=session,
                source=src,
                name=name,
                n_session_kurtosis_chans=n_sess_hz,
                comb_masks_mhz=";".join(
                    f"{a/1e6:.4f}-{b/1e6:.4f}" for a, b in wide_hz
                ),
            )
        try:
            sb = sdf.getfs(
                scan=scans,
                fdnum=fdnum,
                ifnum=ifnum,
                plnum=plnum,
                fold=True,
                apply_flags=True,
            )
        except Exception as e:
            print(
                f"  ! getfs failed {session} {name} if{ifnum} pl{plnum}: {e}"
            )
            continue
        tsys = {int(so.scan): float(np.nanmean(so.tsys)) for so in sb}
        tmax = p["tsys_max"]
        keep = [
            s for s in scans if s in tsys and (tmax is None or tsys[s] <= tmax)
        ]
        for r in rows:
            r["tsys"] = tsys.get(r["scan"], np.nan)
            r["tsys_cut"] = r["scan"] not in keep
        qa_rows += rows
        if not keep:
            print(
                f"  ! {session} {name} if{ifnum} pl{plnum}: no scan passes "
                f"Tsys <= {tmax} K, skipped"
            )
            continue
        try:
            sb2 = (
                sb
                if len(keep) == len(tsys)
                else sdf.getfs(
                    scan=keep,
                    fdnum=fdnum,
                    ifnum=ifnum,
                    plnum=plnum,
                    fold=True,
                    apply_flags=True,
                )
            )
            ta = sb2.timeaverage(weights="tsys")
            n_comb = 0
            if wide_hz:
                # in-window carrier combs: replace in this session's average,
                # on the topocentric axis (before set_frame), with fold ghosts
                from .calibrate import (
                    _nan_fill_masked,
                    fs_throw_hz,
                    topocentric_rfi_mask,
                )

                throw = fs_throw_hz(sdf._index, keep, ifnum, plnum)
                cm = topocentric_rfi_mask(
                    ta.spectral_axis.to_value("Hz"),
                    [(0.5 * (a + b), 0.5 * (b - a)) for a, b in wide_hz],
                    throw,
                )
                n_comb = int(cm.sum())
                if sk.get("comb_fill", "interp") == "nan":
                    _nan_fill_masked(ta, cm)
                else:
                    fill_runs_linear(ta, cm)
                    if interp is not None and interp.size == cm.size:
                        interp = np.where(cm, 1.0, interp)
            ta.set_frame("lsrk")
        except Exception as e:
            print(
                f"  ! timeaverage failed {session} {name} if{ifnum} "
                f"pl{plnum}: {e}"
            )
            continue
        n_int = int(sum(len(np.atleast_1d(so.tsys)) for so in sb))
        n_kept = int(
            sum(
                len(np.atleast_1d(so.tsys))
                for so in sb
                if int(so.scan) in keep
            )
        )
        payload = dict(
            spec=ta,
            session=session,
            source=src,
            name=name,
            ifnum=ifnum,
            plnum=plnum,
            exposure=float(ta.meta.get("EXPOSURE", np.nan)),
            tsys=float(ta.meta.get("TSYS", np.nan)),
            n_int=n_int,
            n_flagged=n_int - n_kept,
        )
        cp = cache_path(cfg, session, name, ifnum, plnum)
        with open(cp, "wb") as f:
            pickle.dump(payload, f)
        if interp is not None:
            np.save(cp.with_suffix(".interp.npy"), interp.astype(np.float32))
        if verbose:
            st = (
                np.mean([r["pct_sumthreshold"] for r in rows]) if rows else 0.0
            )
            ku = np.mean([r["pct_kurtosis"] for r in rows]) if rows else 0.0
            print(
                f"  {session} {name} if{ifnum} pl{plnum}: "
                f"{len(keep)}/{len(scans)} "
                f"scans pass Tsys, replaced {st:.2f}% SumThreshold + "
                f"{ku:.2f}% "
                f"kurtosis, {n_sess_hz} session-kurtosis channels, "
                f"{n_comb} comb channels masked, "
                f"exp={payload['exposure']:.0f}s, Tsys={payload['tsys']:.1f}K"
            )
    if hit_rows:
        import pandas as pd

        pd.DataFrame(hit_rows).to_csv(
            cfg.cache_dir / f"{session}_carrier_hits.csv", index=False
        )
    return qa_rows


def build_carrier_catalogue(
    cfg, bin_hz=None, min_sessions=2, min_vspread_kms=1.0, write=True
):
    """Cross-session catalogue of topocentric carrier CHANNELS from the first
    pass's ``{session}_carrier_hits.csv`` (unprotected session-kurtosis hits).

    Hits are binned on a grid ``bin_hz`` wide (default: the channel width
    |CDELT1|, the hits' ``chan_hz`` column; required for hit files without
    it), and on a
    second grid offset by half a bin so that a carrier near a bin edge is not
    split; a bin is kept when it is hit in at least ``min_sessions`` sessions
    whose VFRAME spans at least ``min_vspread_kms``.  A carrier stays at one
    topocentric frequency, while anything fixed in the source frame moves by
    rest * dVFRAME / c (5.6 kHz per km/s at 1667 MHz) and cannot satisfy
    both.  Each kept bin is one entry, half a bin wide, so the second pass
    interpolates exactly the recurring channels (chained spans of several
    kHz would bridge real line flux).  Returns a DataFrame (center_hz,
    halfwidth_hz, n_sessions, vspread_kms, n_hits), sorted, also written to
    ``{reduced_dir}/simple_carrier_catalogue.csv``.  Pass it to the second
    pass as ``simple_flagging={"session_kurtosis": {"catalogue": tuple(zip(
    cat.center_hz, cat.halfwidth_hz))}}`` with ``overwrite=True``."""
    import pandas as pd

    cols = ["center_hz", "halfwidth_hz", "n_sessions", "vspread_kms", "n_hits"]
    files = sorted(cfg.cache_dir.glob("s*_carrier_hits.csv"))
    if not files:
        return pd.DataFrame(columns=cols)
    h = pd.concat([pd.read_csv(f) for f in files])
    if bin_hz is None:
        if "chan_hz" not in h or not h["chan_hz"].notna().any():
            raise ValueError(
                "hit files have no chan_hz column: pass bin_hz (|CDELT1| in "
                "Hz)"
            )
        bin_hz = float(h["chan_hz"].median())
    vf = h.groupby("session")["vframe_kms"].median()
    keep = {}
    for shift in (0.0, 0.5):
        k = np.floor(h["f_hz"].to_numpy() / bin_hz + shift).astype(np.int64)
        for b, g in h.groupby(k):
            sess = g["session"].unique()
            if len(sess) < min_sessions:
                continue
            v = vf.loc[sess]
            spread = (
                float(np.nanmax(v) - np.nanmin(v)) if v.notna().any() else 0.0
            )
            if spread < min_vspread_kms:
                continue
            c = (b + 0.5 - shift) * bin_hz
            keep[round(c, 1)] = dict(
                center_hz=c,
                halfwidth_hz=0.5 * bin_hz,
                n_sessions=len(sess),
                vspread_kms=spread,
                n_hits=len(g),
            )
    cat = pd.DataFrame(
        sorted(keep.values(), key=lambda r: r["center_hz"]), columns=cols
    )
    if write:
        cat.to_csv(
            cfg.reduced_dir / "simple_carrier_catalogue.csv", index=False
        )
    return cat


def _rec(spec, rests, interp=None, n_scans=None):
    """Plain-numpy record of one spectrum (no dysh objects)."""
    f = spec.spectral_axis.to_value("Hz")
    return dict(
        freq_hz=np.asarray(f, float),
        vel_kms={ln: C_KMS * (r - f) / r for ln, r in rests.items()},
        ta_K=np.asarray(spec.flux.value, float),
        tsys=float(spec.meta.get("TSYS", np.nan)),
        exposure_s=float(spec.meta.get("EXPOSURE", np.nan)),
        interp_frac=None if interp is None else np.asarray(interp, float),
        n_scans=n_scans,
    )


def _weighted_interp_frac(parts, f_out):
    """Radiometer-weighted mean of (freq_hz, interp_frac, tsys, exposure)
    parts, each interpolated onto ``f_out``; None if any part lacks it."""
    if not parts or any(p[1] is None for p in parts):
        return None
    num = np.zeros(f_out.size)
    den = 0.0
    for f, fr, tsys, expo in parts:
        w = (
            expo / tsys**2
            if (np.isfinite(tsys) and tsys > 0 and np.isfinite(expo))
            else 1.0
        )
        o = np.argsort(f)
        num += w * np.interp(f_out, f[o], fr[o], left=np.nan, right=np.nan)
        den += w
    return num / den


def build_source_record(cfg, name, window, plnums=(0, 1), verbose=True):
    """Per-session YY/XX/II and the combined total YY/XX/II of one position
    and window, as plain numpy (see :func:`write_source_pickle`)."""
    import datetime
    from importlib.metadata import version
    from .combine import combine_position, load_cache
    from .dysh_compat import frame_aware_average

    w = cfg.windows[window]
    rests = {ln: cfg.restfreqs[ln] for ln in w["lines"]}
    pol = {pl: cfg.pol_name[pl] for pl in plnums}
    # sessions -> pol -> list of (payload, interp)
    by_sess = {}
    for pl in plnums:
        for pay in load_cache(cfg, name, w["ifnums"], pl):
            cp = (
                cfg.cache_dir
                / f"{pay['session']}_{name}_if{pay['ifnum']}_pl{pl}.interp.npy"
            )
            interp = np.load(cp).astype(float) if cp.exists() else None
            by_sess.setdefault(pay["session"], {}).setdefault(pl, []).append(
                (pay, interp)
            )

    sessions = {}
    for sess in sorted(by_sess):
        recs, pol_specs, pol_parts = {}, [], []
        for pl in sorted(by_sess[sess]):
            items = by_sess[sess][pl]
            spec = frame_aware_average(
                [p["spec"] for p, _ in items], weights="tsys"
            )
            parts = [
                (
                    p["spec"].spectral_axis.to_value("Hz"),
                    fr,
                    p["tsys"],
                    p["exposure"],
                )
                for p, fr in items
            ]
            fr = _weighted_interp_frac(
                parts, spec.spectral_axis.to_value("Hz")
            )
            recs[pol[pl]] = _rec(spec, rests, fr, n_scans=None)
            pol_specs.append(spec)
            pol_parts.append(
                (
                    spec.spectral_axis.to_value("Hz"),
                    fr,
                    recs[pol[pl]]["tsys"],
                    recs[pol[pl]]["exposure_s"],
                )
            )
        ii = frame_aware_average(pol_specs, weights="tsys")
        recs["II"] = _rec(
            ii,
            rests,
            _weighted_interp_frac(pol_parts, ii.spectral_axis.to_value("Hz")),
        )
        sessions[sess] = recs

    comb = combine_position(cfg, name, window, plnums=plnums, verbose=verbose)
    total, tot_parts = {}, []
    for pl, spec in comb["per_pol"].items():
        f_out = spec.spectral_axis.to_value("Hz")
        parts = [
            (
                sessions[s][pol[pl]]["freq_hz"],
                sessions[s][pol[pl]]["interp_frac"],
                sessions[s][pol[pl]]["tsys"],
                sessions[s][pol[pl]]["exposure_s"],
            )
            for s in sessions
            if pol[pl] in sessions[s]
        ]
        total[pol[pl]] = _rec(spec, rests, _weighted_interp_frac(parts, f_out))
        tot_parts.append(
            (
                f_out,
                total[pol[pl]]["interp_frac"],
                total[pol[pl]]["tsys"],
                total[pol[pl]]["exposure_s"],
            )
        )
    si = comb["stokes_i"]
    total["II"] = _rec(
        si,
        rests,
        _weighted_interp_frac(tot_parts, si.spectral_axis.to_value("Hz")),
    )

    meta = dict(
        name=name,
        window=window,
        lines=list(w["lines"]),
        restfreqs_hz=rests,
        project=cfg.project,
        frame="LSRK",
        velocity="radio",
        units="Ta [K]",
        simple_flagging=(
            merged_params(cfg.simple_flagging)
            if getattr(cfg, "simple_flagging", None) is not None
            else None
        ),
        staged_flagging=bool(getattr(cfg, "staged_flagging", False)),
        ohreduce=version("ohreduce"),
        dysh=version("dysh"),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        note="pre-baseline; interp_frac = fraction of raw records "
        "interpolated per channel (approximate after fold/frame shift)",
    )
    return dict(meta=meta, sessions=sessions, total=total)


def write_source_pickle(
    cfg, name, window, path=None, plnums=(0, 1), verbose=True
):
    """Write ``{reduced_dir}/simple/{name}_{window}.pkl``: a dict, in order,
    ``meta``, ``sessions`` ({"s01": {"YY": rec, "XX": rec, "II": rec}, ...})
    and ``total`` ({"YY", "XX", "II"}, the stage-2 combination).  Each rec
    holds plain numpy: ``freq_hz`` (LSRK), ``vel_kms`` {line: radio
    velocity}, ``ta_K``, ``tsys``, ``exposure_s``, ``interp_frac``.
    Loads with plain ``pickle`` in any environment (no dysh objects).
    Returns the path."""
    import pickle
    from pathlib import Path

    rec = build_source_record(cfg, name, window, plnums, verbose)
    path = (
        Path(path)
        if path
        else cfg.reduced_dir / "simple" / f"{name}_{window}.pkl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"  wrote {path} ({len(rec['sessions'])} sessions + total)")
    return path
