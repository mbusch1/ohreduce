"""Running-kurtosis test for narrowband RFI in one spectrum.

Usage::

    from ohreduce.flagging import kurtosis

    k = kurtosis.running_kurtosis(spectrum, 50)       # 101-channel windows
    bad = kurtosis.kurtosis_bad(spectrum, protect)    # bool, to replace

The excess kurtosis of the channels around each channel is ~0 for noise and
large when a few of them hold a narrow carrier (Minter 2025, GBT Memo 318).
It is even in the deviations, so dips score exactly like peaks.  Inside
``protect`` (channels that may hold a real line) a channel is flagged only
above ``kmax``.

Adapted from Minter's GBTIDL routine FSKURTOSISFLAG (in that memo), by way of
``kurtclean.pro``.  Works on plain arrays; ``flagging.rfi_clean`` applies it
to GBT data.
"""

from __future__ import annotations

import numpy as np

from ..baseline import mad_sigma

try:  # optional accelerator (same results)
    import numba as _numba
except ImportError:  # pragma: no cover
    _numba = None

#: Kurtosis defaults (kurtclean.pro; tight=5 and okpad=40 as in reduceM33.pro).
KURT_DEFAULTS = dict(
    kwidth=50, klimit=2.25, kmax=15.0, tight=5, okpad=40.0, narrow=None
)


def runs(v):
    """(begin, end) inclusive index arrays of the runs of nonzero ``v``."""
    vi = (np.asarray(v) != 0).astype(int)
    d = np.diff(np.concatenate([[0], vi, [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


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
