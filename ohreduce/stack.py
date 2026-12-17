"""Stacking of radio recombination lines over n, and its jackknifes.

The alpha lines of one element (e.g. C156a ... C164a, one per IF) trace the
same gas, so after the per-line reduction (stages 1-3, each product on its own
line's LSRK radio-velocity axis) they can be averaged in velocity.

* :func:`stack_rrl` bins each post-baseline product onto one common velocity
  grid and averages with 1/rms^2 weights.
* :func:`jackknife_n` tests each line against the stack of the others
  (iteratively: the worst outlier is removed before the rest are re-tested),
  because one RFI-hit IF can make a false stack detection.
* :func:`jackknife_halves` compares the stacks of two independent reductions
  (e.g. two session halves, each its own ``reduced_dir``).

Weighting: inverse variance (1/rms^2, rms off-line on the common grid), with NO
rescaling of the lines for their n-dependent strength.  This is the usual RRL
stacking practice (stacking over n: Emig et al. 2019, A&A 622, A7; method:
Emig et al. 2020, A&A 634, A138; check their weighting details before quoting
this as identical): the stack is the noise-weighted mean line, and ``n_eff``
(the weight-averaged n) says which n it represents.  The intrinsic strength is
NOT the same for every n: even in LTE the integrated line scales as 1/nu ~ n^3
(16% between C156a and C164a), and for cold diffuse gas (non-LTE, stimulated
emission against a background continuum that rises toward low frequency) the
spread can be larger and depends on Te, ne and the background.  The GBT beam
also grows by 16% from 1.72 to 1.48 GHz.  So interpret the stack with a model
evaluated the SAME way: compute the model line for each n, stack the model
spectra with the weights in ``res["table"]["weight"]``, and compare that to
the data, rather than comparing the data to a model at n = n_eff alone.

Usage::

    from ohreduce import stack
    res = stack.stack_rrl(cfg, "104000+2500", element="C", dv_kms=1.0)
    res["rms"], res["rms_expected"], res["n_eff"], res["table"]
    tab = stack.jackknife_n(cfg, "104000+2500", w_kms=(-8, 4))
    jk = stack.jackknife_halves(cfg_jkA, cfg_jkB, "104000+2500", w_kms=(-8, 4))

Products go to ``{reduced_dir}/rrl_stack/``.
"""

import re

import numpy as np
import pandas as pd

from .baseline import mad_sigma, offline_rms, protect_mask
from .products import read_post


def rrl_lines(cfg, element="C", greek="a"):
    """RRL line keys of ``element`` (e.g. "C156a") in ``cfg.windows``, sorted
    by n.

    Keys follow ``ohreduce.rrl.line_key``: element, n, greek letter.  "H" does
    not match "He" lines.
    """
    pat = re.compile(rf"^{re.escape(element)}(\d+){re.escape(greek)}$")
    found = {
        ln for w in cfg.windows.values() for ln in w["lines"] if pat.match(ln)
    }
    return sorted(found, key=lambda ln: int(pat.match(ln).group(1)))


def _n_of(line):
    """Principal quantum number from a line key ("C156a" -> 156)."""
    return int(re.search(r"(\d+)", line).group(1))


def _as_ranges(protect):
    """One (lo, hi) or a list of them -> list of (lo, hi)."""
    return (
        [tuple(protect)]
        if np.ndim(protect) == 1
        else [tuple(r) for r in protect]
    )


def _bin(v, y, edges, min_cover=0.5):
    """Average native channels into velocity bins (NaN-aware).

    A bin is NaN unless at least ``min_cover`` of its native channels are
    finite.  ``v`` km/s (any order), ``y`` K; returns (nbin,) K.
    """
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    nb = edges.size - 1
    idx = np.searchsorted(edges, v, side="right") - 1
    ok = (idx >= 0) & (idx < nb)
    idx, yy = idx[ok], y[ok]
    fin = np.isfinite(yy)
    tot = np.bincount(idx, minlength=nb)
    cnt = np.bincount(idx[fin], minlength=nb)
    s = np.bincount(idx[fin], weights=yy[fin], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / cnt
    out[(tot == 0) | (cnt < min_cover * tot)] = np.nan
    return out


def stack_rrl(
    cfg,
    name,
    element="C",
    pol="II",
    dv_kms=1.0,
    v_range=None,
    lines=None,
    exclude=(),
    save=True,
    greek="a",
):
    """Noise-weighted stack of one element's RRLs for position ``name``.

    Each line's native post-baseline product (``read_post(..., kms1=False)``,
    on its own line's velocity axis) is binned onto the common grid
    ``v_range`` (default ``cfg.analysis_kms``) with ``dv_kms`` bins.  Its
    rms is the off-line rms of the binned spectrum outside the window's
    protected ranges (``cfg.protect_ranges(window, line)``); weights are
    1/rms^2, renormalised per channel over the lines with data there.

    ``lines`` defaults to :func:`rrl_lines`; ``exclude`` drops lines.
    Returns a dict: ``v`` (bin centres, km/s), ``y`` (K), ``n_lines`` (lines
    contributing per channel), ``rms`` (off-line rms of the stack, K),
    ``rms_expected`` (1/sqrt(sum w), K), ``n_eff`` (sum w n / sum w),
    ``protect`` (union of the ranges used, list of (lo, hi)), ``lines`` and
    ``table`` (DataFrame: line, n, rms_K, weight).  With ``save`` writes
    ``{reduced_dir}/rrl_stack/{name}_{element}RRL_stack_{pol}.csv``
    (velocity_kms, Ta_K, n_lines) and ``..._summary.csv`` (per-line rows
    plus a STACK row).
    """
    lines = rrl_lines(cfg, element, greek) if lines is None else list(lines)
    lines = [ln for ln in lines if ln not in set(exclude)]
    if not lines:
        raise ValueError("no lines to stack")
    lo, hi = cfg.analysis_kms if v_range is None else v_range
    edges = np.arange(lo, hi + 0.5 * dv_kms, dv_kms)
    vc = 0.5 * (edges[:-1] + edges[1:])

    ys, rows, protect = [], [], []
    # Bin each line onto the common grid and measure its off-line rms.
    for line in lines:
        v, y = read_post(cfg, name, line, pol=pol, kms1=False)
        yb = _bin(v, y, edges)
        prot = cfg.protect_ranges(cfg.line_window(line), line)
        protect += _as_ranges(prot)
        rms = offline_rms(vc, yb, prot)
        ys.append(yb)
        rows.append(
            dict(
                line=line,
                n=_n_of(line),
                rms_K=rms,
                weight=1.0 / rms**2 if rms > 0 else 0.0,
            )
        )
    table = pd.DataFrame(rows)
    Y = np.vstack(ys)
    W = table["weight"].to_numpy()[:, None] * np.isfinite(Y)
    wsum = W.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ystack = np.nansum(np.where(np.isfinite(Y), Y, 0.0) * W, axis=0) / wsum
    ystack[wsum == 0] = np.nan
    n_lines = np.isfinite(Y).sum(axis=0)
    protect = sorted(set(protect))
    w = table["weight"].to_numpy()
    res = dict(
        v=vc,
        y=ystack,
        n_lines=n_lines,
        rms=offline_rms(vc, ystack, protect),
        rms_expected=float(1.0 / np.sqrt(w.sum())),
        n_eff=float((w * table["n"]).sum() / w.sum()),
        protect=protect,
        lines=lines,
        table=table,
    )
    # Optional products: the stacked spectrum and a per-line summary.
    if save:
        out = cfg.reduced_dir / "rrl_stack"
        out.mkdir(parents=True, exist_ok=True)
        base = out / f"{name}_{element}RRL_stack_{pol}"
        pd.DataFrame(
            {"velocity_kms": vc, "Ta_K": ystack, "n_lines": n_lines}
        ).to_csv(f"{base}.csv", index=False)
        summ = pd.concat(
            [
                table,
                pd.DataFrame(
                    [
                        dict(
                            line="STACK",
                            n=res["n_eff"],
                            rms_K=res["rms"],
                            weight=w.sum(),
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
        summ["rms_expected_K"] = np.nan
        summ.loc[summ["line"] == "STACK", "rms_expected_K"] = res[
            "rms_expected"
        ]
        summ.to_csv(f"{base}_summary.csv", index=False)
    return res


def line_integral(v, y, w_kms, protect, min_cover=0.8):
    """Integrated intensity [K km/s] over ``w_kms`` and its empirical error.

    W = mean(finite y in the window) x (number of window channels) x dv.  The
    error is the robust scatter (MAD sigma) of the same quantity over
    non-overlapping windows of the same channel count that lie entirely
    off the protected range(s) and outside ``w_kms`` (so it includes
    baseline ripple, not only radiometer noise).
    With fewer than 5 such windows it falls back to rms x dv x sqrt(nchan).
    ``v`` km/s ascending on a uniform grid, ``y`` K.
    """
    v = np.asarray(v, float)
    y = np.asarray(y, float)
    dv = float(np.median(np.diff(v)))
    inw = (v >= w_kms[0]) & (v <= w_kms[1])
    nw = int(inw.sum())
    if nw == 0 or not np.isfinite(y[inw]).any():
        return np.nan, np.nan
    W = float(np.nanmean(y[inw]) * nw * dv)
    free = ~protect_mask(v, protect) & ~inw
    ws = []
    # Slide same-size windows over the line-free channels.
    for i in range(0, v.size - nw + 1, nw):
        seg = slice(i, i + nw)
        fin = np.isfinite(y[seg])
        if free[seg].all() and fin.mean() >= min_cover:
            ws.append(np.nanmean(y[seg]) * nw * dv)
    if len(ws) >= 5:
        err = float(mad_sigma(np.asarray(ws)))
    else:
        err = float(offline_rms(v, y, protect) * dv * np.sqrt(nw))
    return W, err


def jackknife_n(
    cfg,
    name,
    w_kms,
    element="C",
    pol="II",
    dv_kms=1.0,
    v_range=None,
    nsigma=3.5,
    save=True,
    greek="a",
):
    """Drop-one-line test of the RRL stack over n.

    For each line i, z_i = (W_i - W_rest) / sqrt(err_i^2 + err_rest^2), where
    W_i is the line alone and W_rest the stack of the other ACTIVE lines,
    both integrated over ``w_kms`` with :func:`line_integral`.  The line
    with the largest |z| above ``nsigma`` is flagged and removed, and the
    test is repeated on the rest (at least 3 lines stay active): a single
    bad IF would otherwise pull every other line's "rest" stack and flag
    them too.  A real line is common to all n and gives |z| small.

    Returns a DataFrame (one row per line, sorted by n): line, n, W_line,
    err_line, W_rest, err_rest, z (final pass for active lines; at removal
    for flagged ones), z_first (first pass), flag, removed_in (pass number,
    0 = never).  With ``save`` writes
    ``{reduced_dir}/rrl_stack/{name}_{element}RRL_jackknife_n_{pol}.csv``.
    """
    lines = rrl_lines(cfg, element, greek)
    kw = dict(
        element=element,
        pol=pol,
        dv_kms=dv_kms,
        v_range=v_range,
        save=False,
        greek=greek,
    )
    alone = {ln: stack_rrl(cfg, name, lines=[ln], **kw) for ln in lines}
    rows = {
        ln: dict(line=ln, n=_n_of(ln), flag=False, removed_in=0)
        for ln in lines
    }
    active = list(lines)
    npass = 0
    # Iterate: test every active line, remove the worst outlier, repeat.
    while True:
        npass += 1
        z = {}
        for ln in active:
            a = alone[ln]
            Wl, el = line_integral(a["v"], a["y"], w_kms, a["protect"])
            r = stack_rrl(
                cfg, name, lines=[x for x in active if x != ln], **kw
            )
            Wr, er = line_integral(r["v"], r["y"], w_kms, r["protect"])
            z[ln] = (Wl - Wr) / np.hypot(el, er)
            rows[ln].update(
                W_line=Wl, err_line=el, W_rest=Wr, err_rest=er, z=z[ln]
            )
            rows[ln].setdefault("z_first", z[ln])
        worst = max(
            active, key=lambda ln: abs(z[ln]) if np.isfinite(z[ln]) else -1
        )
        # Stop when everything passes or too few lines would remain.
        if not (abs(z[worst]) > nsigma) or len(active) <= 3:
            break
        rows[worst].update(flag=True, removed_in=npass)
        active.remove(worst)
    cols = [
        "line",
        "n",
        "W_line",
        "err_line",
        "W_rest",
        "err_rest",
        "z",
        "z_first",
        "flag",
        "removed_in",
    ]
    tab = pd.DataFrame([rows[ln] for ln in lines])[cols]
    # Optional CSV next to the stack products.
    if save:
        out = cfg.reduced_dir / "rrl_stack"
        out.mkdir(parents=True, exist_ok=True)
        tab.to_csv(
            out / f"{name}_{element}RRL_jackknife_n_{pol}.csv", index=False
        )
    return tab


def jackknife_halves(
    cfg_a,
    cfg_b,
    name,
    w_kms,
    element="C",
    pol="II",
    dv_kms=1.0,
    v_range=None,
    greek="a",
):
    """Compare the RRL stacks of two independent reductions (session halves).

    ``cfg_a``/``cfg_b`` are ProjectConfigs that differ in ``reduced_dir``
    (and in which sessions they reduced); same windows.  Both are stacked on
    the same grid (``v_range`` default ``cfg_a.analysis_kms``).  Returns a
    dict: ``W_a``, ``err_a``, ``W_b``, ``err_b``, ``z`` = (W_a - W_b) /
    sqrt(err_a^2 + err_b^2), ``v``, ``diff`` = (A - B)/2 (K; sky signal
    cancels), ``rms_diff`` (off-line rms of diff), ``rms_a``, ``rms_b``.
    """
    v_range = cfg_a.analysis_kms if v_range is None else v_range
    kw = dict(
        element=element,
        pol=pol,
        dv_kms=dv_kms,
        v_range=v_range,
        save=False,
        greek=greek,
    )
    a = stack_rrl(cfg_a, name, **kw)
    b = stack_rrl(cfg_b, name, **kw)
    Wa, ea = line_integral(a["v"], a["y"], w_kms, a["protect"])
    Wb, eb = line_integral(b["v"], b["y"], w_kms, b["protect"])
    diff = 0.5 * (a["y"] - b["y"])
    return dict(
        W_a=Wa,
        err_a=ea,
        W_b=Wb,
        err_b=eb,
        z=(Wa - Wb) / np.hypot(ea, eb),
        v=a["v"],
        diff=diff,
        rms_diff=offline_rms(a["v"], diff, a["protect"]),
        rms_a=a["rms"],
        rms_b=b["rms"],
    )
