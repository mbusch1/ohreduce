"""ohreduce.prefold: ghost-only channel recovery on a synthetic fsw spectrum."""
import numpy as np
import pandas as pd
import pytest

from ohreduce import prefold as pf

NCH, DF = 4096, -1000.0                 # descending axis, like GBT VEGAS
F0 = 1.67e9
THROW = 500.3 * abs(DF)                 # fractional number of channels


def axis():
    return F0 + DF * np.arange(NCH)


def carrier(x, F, A):
    """Triangle of one-channel half-width: interpolation-consistent."""
    return A * np.clip(1.0 - np.abs(x - F) / abs(DF), 0.0, None)


def make(F, A=50.0, sigma=1.0, seed=0, extra=()):
    rng = np.random.default_rng(seed)
    f = axis()
    c = lambda x: carrier(x, F, A) + sum(carrier(x, Fe, Ae) for Fe, Ae in extra)
    j = np.arange(NCH)
    base_s = 3.0 + 2e-4 * j              # the halves carry different baselines
    base_r = -3.0 - 1e-4 * j
    ys = c(f) - c(f + THROW) + base_s + rng.normal(0, sigma, NCH)
    yr = c(f + THROW) - c(f) + base_r + rng.normal(0, sigma, NCH)
    a, b = pf.fold_halves(ys, yr, f, THROW)
    fold = 0.5 * (a + b)
    a0, b0 = pf.fold_halves(base_s, base_r, f, THROW)
    return f, a, b, fold, 0.5 * (a0 + b0)


def chans(f, F):
    j, ok = pf.channel_at(f, [F])
    assert ok[0]
    return int(j[0])


def test_fold_halves_reproduces_carrier_and_ghosts():
    F = F0 + DF * 2000
    f, a, b, fold, base = make(F, sigma=0.0)
    r = fold - base
    jc = chans(f, F)
    # the interpolated half smears the peak over neighbours; the sum is kept
    assert r[jc - 2:jc + 3].sum() == pytest.approx(50.0, abs=1e-6)
    # ghosts at F -+ D carry -A/2 in total (spread over two channels)
    for G in (F - THROW, F + THROW):
        j = chans(f, G)
        assert r[j - 2:j + 3].sum() == pytest.approx(-25.0, abs=1e-6)


def test_ref_half_mask_shifts_by_the_throw():
    f = axis()
    m = np.zeros(NCH, bool)
    m[2000] = True
    r = pf.ref_half_mask(m, f, THROW)
    # yr label g enters the fold at g + D, i.e. fractional index g + D/DF
    g = np.flatnonzero(r[600:3500]) + 600
    assert set(g) <= {2000 + 500, 2000 + 501, 2000 + 499}
    assert r[2000 + 500] or r[2000 + 501]
    # labels whose g + D is off the band are masked
    assert r[:500].all() and not r[600:1900].any()
    # 2-d (dump, chan) masks work the same way per row
    r2 = pf.ref_half_mask(np.vstack([m, np.zeros(NCH, bool)]), f, THROW)
    assert (r2[0] == r).all() and not r2[1, 600:3500].any()


def test_recovers_ghosts_not_the_carrier():
    F = F0 + DF * 2000
    f, a, b, fold, base = make(F)
    jc = chans(f, F)
    union = np.zeros(NCH, bool)
    for G in (F, F - THROW, F + THROW):
        j = chans(f, G)
        union[j - 2:j + 3] = True
    rec, vals, use_a, use_b = pf.recover_ghost_channels(
        f, {0: fold}, {0: (a, b)}, union, THROW)
    assert not rec[jc - 2:jc + 3].any()               # the carrier stays masked
    jm, jp = chans(f, F - THROW), chans(f, F + THROW)
    assert rec[jm - 1:jm + 2].all() and rec[jp - 1:jp + 2].all()
    # ghost at F - D (carrier at c + D) is in a: use b there, and vice versa
    assert use_b[jm] and use_a[jp]
    # refilled values match the carrier-free fold (baseline + noise / sqrt 2)
    resid = (vals[0] - base)[rec]
    assert abs(resid.mean()) < 0.5 and resid.std() < 2.0


def test_exclude_and_two_sided_partners_are_not_recovered():
    F = F0 + DF * 1500
    F2 = F + 2 * THROW                                # its ghost F2 - D = F + D
    f, a, b, fold, base = make(F, extra=((F2, 50.0),))
    union = np.zeros(NCH, bool)
    for G in (F, F - THROW, F + THROW, F2, F2 + THROW):
        j, ok = pf.channel_at(f, [G])
        if ok[0]:
            union[j[0] - 2:j[0] + 3] = True
    jm = chans(f, F - THROW)
    ex = np.zeros(NCH, bool)
    ex[jm - 2:jm + 3] = True
    rec, *_ = pf.recover_ghost_channels(f, {0: fold}, {0: (a, b)}, union, THROW,
                                        exclude=ex)
    assert not rec[jm - 2:jm + 3].any()               # excluded
    jb = chans(f, F + THROW)                           # carriers on both sides
    assert not rec[jb - 1:jb + 2].any()


def test_one_mask_for_all_pols():
    F = F0 + DF * 2000
    f, a, b, fold, base = make(F, seed=1)
    union = np.zeros(NCH, bool)
    for G in (F, F - THROW, F + THROW):
        j = chans(f, G)
        union[j - 2:j + 3] = True
    b_bad = b.copy()
    jm = chans(f, F - THROW)
    b_bad[jm] = np.nan                                 # pol 1 cannot refill jm
    rec, vals, *_ = pf.recover_ghost_channels(
        f, {0: fold, 1: fold}, {0: (a, b), 1: (a, b_bad)}, union, THROW)
    assert not rec[jm] and rec[jm + 1]


def test_signed_throw():
    idx = pd.DataFrame(dict(SCAN=[1, 1, 1, 1], IFNUM=[0] * 4, PLNUM=[0] * 4,
                            SIG=["T", "F", "T ", "F"],
                            CRVAL1=[1.0e9, 1.004e9, 1.0e9, 1.004e9]))
    assert pf.signed_throw_hz(idx, [1], 0, 0) == pytest.approx(4e6)
    assert pf.signed_throw_hz(idx[idx.SIG == "F"], [1], 0, 0) is None
