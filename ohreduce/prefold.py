"""Pre-fold ghost recovery for frequency-switched data (opt-in staged stage
"prefold").

Why --- In a folded frequency-switched spectrum a carrier at topocentric sky
frequency F shows up positive at F and as a negative fold ghost at F - D and F
+ D (D = the throw, reference minus signal sky frequency).  The staged flagger
masks all three in the session average.  But a ghost comes from ONE of the two
halves that the fold averages; the other half is clean there.  Masking the
ghost channel throws away a clean half-spectrum.  In AGBT25A_129 IF1 the ghosts
of the 1662.0-1664.2 MHz comb fall inside the OH 1665/1667 window, and this
costs up to ~170 window channels per session spectrum.

What
----
The two halves (dysh ``getfs(fold=False)``, ``use_sig=True`` / ``False``; both
on the signal-phase axis f) are
    a(f) = ys(f)       = (S(f) - R(f+D)) / R(f+D) * Tsys    sees sky f and f + D
    b(f) = yr(f - D)   = (R(f) - S(f-D)) / S(f-D) * Tsys    sees sky f and f - D
and the fold is mean(a, b).  So a ghost at c whose carrier sits at c + D is in
``a`` only (``b`` is clean), and one whose carrier sits at c - D is in ``b``
only.  :func:`recover_ghost_channels` finds union-masked channels that are
ghost-only (a positive carrier one throw away on exactly one side, no positive
feature of their own, not masked for any other reason) and fills them with the
clean half, offset to the production fold by the local median difference
(half minus production) over nearby full-weight channels.  Every other channel
is left exactly as the production path made it.

Recovered channels carry half the integration (noise ~sqrt 2 higher).  The
cross-session combine weights whole spectra, not channels, so they enter the
stack with full weight: unbiased, slightly sub-optimal.

All frequencies in Hz.  Pure numpy helpers below; the dysh glue is
:func:`half_averages`.
"""

from __future__ import annotations

import numpy as np

from .baseline import mad_sigma
from .staged_flagging import _highpass

DEFAULTS = dict(
    nsigma=6.0, maxpos=3.0, reach=2, hp_size=41, match_chans=51, min_match=10
)


def signed_throw_hz(index, scans, ifnum, plnum):
    """D = median CRVAL1(SIG=F) - median CRVAL1(SIG=T) [Hz] (reference minus
    signal), or None when either phase is absent."""
    g = index[
        index["SCAN"].isin(list(scans))
        & (index["IFNUM"] == ifnum)
        & (index["PLNUM"] == plnum)
    ]
    sig = g[g["SIG"].astype(str).str.strip() == "T"]["CRVAL1"]
    ref = g[g["SIG"].astype(str).str.strip() == "F"]["CRVAL1"]
    if sig.empty or ref.empty:
        return None
    return float(np.median(ref) - np.median(sig))


def channel_at(f, target):
    """Nearest channel index of each ``target`` frequency on axis ``f`` and
    whether it lies within half a channel (False = off the band)."""
    f = np.asarray(f, float)
    df = abs(float(np.median(np.diff(f))))
    o = np.argsort(f)
    t = np.atleast_1d(np.asarray(target, float))
    k = np.clip(np.searchsorted(f[o], t), 1, f.size - 1)
    left, right = o[k - 1], o[k]
    j = np.where(np.abs(f[left] - t) <= np.abs(f[right] - t), left, right)
    return j, np.abs(f[j] - t) <= 0.5 * df + 1e-6


def ref_half_mask(mask_fold, f, throw_hz):
    """Mask for the reference half ``yr`` on its own labels g, from a mask set
    on FOLDED labels: ``yr`` at label g enters the fold at label g + D, so it
    is masked where the fold is masked at g + D (both straddling channels,
    since D is a fractional number of channels).  Labels whose g + D falls off
    the band are masked (they never enter the fold).  Works on (nchan,) or
    (ndump, nchan).
    """
    m = np.asarray(mask_fold, bool)
    f = np.asarray(f, float)
    df = float(f[1] - f[0])
    x = (np.arange(f.size) * df + throw_hz) / df  # fractional index of g + D
    lo = np.floor(x).astype(int)
    # straddling channels: masked if EITHER neighbour is masked; off-band
    # masked
    res = np.zeros(m.shape, bool)
    for k in (lo, lo + 1):
        ok = (k >= 0) & (k < f.size)
        res[..., ~ok] = True
        res[..., ok] |= m[..., k[ok]]
    return res


def fold_halves(ys, yr, f, throw_hz):
    """(a, b) on the fold labels f: a = ys, b = yr(f - D) by linear
    interpolation (NaN where yr is NaN on either side or off the band)."""
    f = np.asarray(f, float)
    o = np.argsort(f)
    yr = np.asarray(yr, float)
    b = np.interp(f, f[o] + throw_hz, yr[o], left=np.nan, right=np.nan)
    # np.interp ignores NaN neighbours' NaN-ness only partly: propagate
    # explicitly
    nanr = (~np.isfinite(yr)).astype(float)
    bn = np.interp(f, f[o] + throw_hz, nanr[o], left=1.0, right=1.0)
    b[bn > 0] = np.nan
    return np.asarray(ys, float), b


def ghost_only_channels(
    f, union, z_by_pol, throw_hz, exclude=None, nsigma=6.0, maxpos=3.0, reach=2
):
    """Which union channels are pure fold ghosts, and which half is clean.

    ``z_by_pol``: list of high-passed significance spectra (folded, per pol). A
    union channel c qualifies when a positive carrier (z > ``nsigma`` in any
    pol, within +-``reach`` channels) sits one throw away on exactly one side,
    c itself is not positive (z < ``maxpos`` in every pol), and c is not in
    ``exclude`` (channels masked for another reason).  Returns
    ``(use_a, use_b)`` bool arrays: use_a where the carrier is at c - D (b is
    contaminated, a is clean), use_b where it is at c + D.
    """
    f = np.asarray(f, float)
    union = np.asarray(union, bool)
    Z = np.vstack([np.asarray(z, float) for z in z_by_pol])
    with np.errstate(all="ignore"):
        zmax = np.nanmax(np.where(np.isfinite(Z), Z, -np.inf), axis=0)
    pos = zmax > nsigma
    # a carrier one throw away lands a fractional number of channels off, and
    # stage 4 grows its masks: accept it within +-reach channels
    p0 = pos.copy()
    for k in range(1, int(reach) + 1):
        pos = (
            pos
            | np.r_[p0[k:], np.zeros(k, bool)]
            | np.r_[np.zeros(k, bool), p0[:-k]]
        )
    notpos = np.all(np.nan_to_num(Z, nan=np.inf) < maxpos, axis=0)
    jp, okp = channel_at(f, f + throw_hz)  # carrier at c + D -> ghost in a
    jm, okm = channel_at(f, f - throw_hz)  # carrier at c - D -> ghost in b
    car_p = okp & pos[jp]
    car_m = okm & pos[jm]
    cand = union & notpos
    if exclude is not None:
        cand &= ~np.asarray(exclude, bool)
    use_b = cand & car_p & ~car_m
    use_a = cand & car_m & ~car_p
    return use_a, use_b


def stand_in(half, prod, sel, good, match_chans=51, min_match=10):
    """``half`` at the ``sel`` channels, offset to the production fold ``prod``
    by the median of (half - prod) over ``good`` channels within
    +-match_chans//2.  NaN where fewer than ``min_match`` such channels exist.
    """
    half = np.asarray(half, float)
    prod = np.asarray(prod, float)
    d = np.where(
        good & np.isfinite(half) & np.isfinite(prod), half - prod, np.nan
    )
    out = np.full(half.size, np.nan)
    w = match_chans // 2
    for c in np.flatnonzero(sel):
        seg = d[max(c - w, 0) : c + w + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= min_match and np.isfinite(half[c]):
            out[c] = half[c] - np.median(seg)
    return out


def recover_ghost_channels(
    f,
    prod_by_pol,
    halves_by_pol,
    union,
    throw_hz,
    exclude=None,
    nsigma=6.0,
    maxpos=3.0,
    reach=2,
    hp_size=41,
    match_chans=51,
    min_match=10,
):
    """Channels to un-mask and their values, per pol.

    ``prod_by_pol``: {pol: production folded session average (NaN = masked
    upstream)}; ``halves_by_pol``: {pol: (a, b)} from :func:`fold_halves`;
    ``union``: the final channel mask.  A channel is recovered only when it is
    recoverable in EVERY pol (one mask for all pols, as in the staged path).

    Returns ``(recovered, values_by_pol, use_a, use_b)``.
    """
    pols = sorted(prod_by_pol)
    z = []
    for p in pols:
        hp = _highpass(prod_by_pol[p], hp_size)
        z.append(hp / mad_sigma(hp[np.isfinite(hp)]))
    use_a, use_b = ghost_only_channels(
        f, union, z, throw_hz, exclude, nsigma, maxpos, reach
    )
    good = ~np.asarray(union, bool)
    vals = {}
    rec = use_a | use_b
    for p in pols:
        a, b = halves_by_pol[p]
        va = stand_in(a, prod_by_pol[p], use_a, good, match_chans, min_match)
        vb = stand_in(b, prod_by_pol[p], use_b, good, match_chans, min_match)
        v = np.where(use_a, va, np.where(use_b, vb, np.nan))
        vals[p] = v
        rec &= np.isfinite(v) | ~(use_a | use_b)
    rec &= use_a | use_b
    return rec, vals, use_a, use_b


def half_averages(sdf, block, scans, fdnum, ifnum, plnum, f_topo, throw_hz):
    """Session averages of the two halves for one pol, with the folded block's
    per-dump masks carried over: ``ys`` gets the fold mask as is, ``yr`` the
    mask shifted by the throw (:func:`ref_half_mask`).

    ``block`` is the pol's folded ScanBlock after stages 1-3 (its scans'
    ``calibrated`` masks are final).  Returns (a, b) on ``f_topo`` or raises
    ValueError when the unfolded blocks do not line up with ``block``.
    """
    from dysh.spectra.scan import ScanBlock

    kw = dict(
        scan=list(scans),
        fdnum=fdnum,
        ifnum=ifnum,
        plnum=plnum,
        fold=False,
        apply_flags=True,
    )
    sbs = sdf.getfs(use_sig=True, **kw)
    sbr = sdf.getfs(use_sig=False, **kw)
    byscan = {int(getattr(so, "scan", -1)): so for so in block}
    keep_s, keep_r = [], []
    for s_, r_ in zip(sbs, sbr):
        sc = int(getattr(s_, "scan", -1))
        if sc not in byscan:  # dropped by 2c
            continue
        fo = byscan[sc]
        if (
            fo.calibrated is None
            or s_.calibrated.shape != fo.calibrated.shape
            or r_.calibrated.shape != fo.calibrated.shape
        ):
            raise ValueError(f"scan {sc}: unfolded and folded blocks differ")
        m = np.ma.getmaskarray(fo.calibrated)
        s_.calibrated.mask = np.ma.getmaskarray(s_.calibrated) | m
        r_.calibrated.mask = np.ma.getmaskarray(r_.calibrated) | ref_half_mask(
            m, f_topo, throw_hz
        )
        keep_s.append(s_)
        keep_r.append(r_)
    if len(keep_s) != len(byscan):
        raise ValueError("unfolded blocks miss scans of the folded block")
    ts = ScanBlock(keep_s).timeaverage(weights="tsys")
    tr = ScanBlock(keep_r).timeaverage(weights="tsys")
    fs = ts.spectral_axis.to_value("Hz")
    if not (
        np.allclose(fs, f_topo)
        and np.allclose(tr.spectral_axis.to_value("Hz"), f_topo)
    ):
        raise ValueError("half-average axes differ from the folded axis")
    ys = np.ma.filled(np.ma.asarray(ts._data, float), np.nan)
    yr = np.ma.filled(np.ma.asarray(tr._data, float), np.nan)
    return fold_halves(ys, yr, f_topo, throw_hz)
