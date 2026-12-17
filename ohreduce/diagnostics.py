"""Baseline polynomial order and L2-regularisation study.

For each position, a synthetic broad Gaussian (5 mK peak, 60 km/s FWHM,
centred at -70 km/s: the Busch et al. 2021 morphology) is added to the
REAL pre-baseline 1667 II spectrum, and the full baseline pipeline is run
with and without it for every polynomial order in ``ORDERS`` (1..8) and
ridge strength lambda in {0, 1e-3, 1e-2, 1e-1}.  The recovered fraction
of the injected integral measures how much broad signal the baseline
eats; the off-window rms of the real spectrum measures how well the
polynomial follows the bandpass.  Choose the lowest order whose rms has
flattened and whose recovery is still ~1.

Usage::

    from pathlib import Path
    from ohreduce import diagnostics

    df = diagnostics.baseline_study(cfg, positions=["108+1", "148+3"])
    Path("figures").mkdir(exist_ok=True)
    fig = diagnostics.plot_baseline_study(df, save_prefix="figures")
    # needs the "plot" extra (matplotlib); writes
    figures/baseline_order_study.png

Injection parameters are arguments (``inj_amp_k``, ``inj_fwhm``,
``inj_v0``, ``w_win``) for projects whose science line differs.

History: extracted from the AGBT19A_484 project's
``reduction/baseline_study.py`` (``run`` -> :func:`baseline_study`,
``plot`` -> :func:`plot_baseline_study`, which no longer draws the
project-specific per-order overlay figure).  ``ORDERS`` is public because
project drivers import it (restored 2026-11-24, review D-B4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import baseline

# Default injected test line (AGBT19A_484 broad-signal morphology):
# peak 5 mK (K units), 60 km/s FWHM, centred at -70 km/s (LSR).
INJ_AMP_K = 0.005
INJ_FWHM = 60.0
INJ_V0 = -70.0
# Integration window (km/s) for the recovered area.  NOTE: +/-60 km/s
# around -70 is only +/-2.35 sigma of the default line, which holds 98.1%
# of its flux, so a lossless baseline reports recovery ~0.98, not 1.0.
W_WIN = (-130.0, -10.0)
# Default polynomial orders scanned by baseline_study; public because project
# drivers (AGBT19A_484 reduction/baseline_study.py) import it (review D-B4).
ORDERS = list(range(1, 9))


def _pre(cfg, name, line="OH1667", pol="II"):
    """(velocity_kms, Ta_K) arrays of one pre-baseline product CSV.

    Reads ``cfg.pre_dir/{name}_{line}_{pol}.csv`` (columns
    ``velocity_kms`` in km/s and ``Ta_K`` in K), unsorted, at native
    resolution.  Used by ``baseline_study``.
    """
    df = pd.read_csv(cfg.pre_dir / f"{name}_{line}_{pol}.csv")
    return df["velocity_kms"].values, df["Ta_K"].values


def _w(v, y, win=W_WIN):
    """Integrated intensity sum(y) * dv (K km/s) over ``win`` (km/s).

    ``v`` (km/s) and ``y`` (K) are (nchan,) arrays; non-finite channels
    are skipped, and dv is the median channel spacing inside the window.
    The result's sign follows that spacing, so ``v`` must be ascending
    (``baseline.finalize`` output is).  Returns NaN if no finite channel
    falls in the window.
    """
    # Channels inside the window that carry data.
    sel = (v >= win[0]) & (v <= win[1]) & np.isfinite(y)
    # Empty window: undefined area rather than a misleading 0.
    if not sel.any():
        return np.nan
    # Rectangle-rule integral with the median channel width.
    return float(np.nansum(y[sel]) * np.median(np.diff(v[sel])))


def baseline_study(
    cfg,
    positions=None,
    orders=ORDERS,
    lambdas=(0.0, 1e-3, 1e-2, 1e-1),
    verbose=True,
    inj_amp_k=INJ_AMP_K,
    inj_fwhm=INJ_FWHM,
    inj_v0=INJ_V0,
    w_win=W_WIN,
    line="OH1667",
    pol="II",
):
    """Injection-recovery / off-window-rms study across baseline orders
    and ridge strengths. Writes ``cfg.reduced_dir/baseline_order_study.csv``
    and returns the same DataFrame.

    The injected line (``inj_amp_k``, ``inj_fwhm``, ``inj_v0``) and the
    integration window ``w_win`` default to the AGBT19A_484 broad-signal
    morphology.  Projects with narrow lines at a different velocity --
    e.g. AGBT23B_203, ~3 km/s FWHM at +7 km/s -- must pass their own.

    The ``recovery`` column is W_rec / W_true where W_true is the FULL
    analytic area of the injected Gaussian (K km/s) and W_rec is measured
    only inside ``w_win``; ``rms_off_mK`` is the off-window rms (mK, native
    resolution) of the un-injected run.  ``orders`` and ``lambdas`` are
    the polynomial orders and ridge (L2) strengths scanned.

    ``line``/``pol`` pick the pre-baseline product (default OH 1667 II).
    The baseline uses ``cfg.protect_ranges`` of the line's window (per-line
    ranges of an RRL window; ``cfg.protect_kms`` otherwise).  A line other
    than OH 1667 writes ``baseline_order_study_{line}.csv``.
    """
    # Protected range(s) of this product; a line in no window keeps the
    # global protect_kms (the historical behaviour).
    try:
        protect = cfg.protect_ranges(cfg.line_window(line), line)
    except KeyError:
        protect = cfg.protect_kms
    # Default to every position in the project.
    if positions is None:
        positions = cfg.positions
    # Gaussian sigma from FWHM (FWHM = 2 sqrt(2 ln 2) sigma = 2.3548 sigma)
    # and the analytic line area amp * sigma * sqrt(2 pi), K km/s.
    sig = inj_fwhm / 2.3548
    w_true = inj_amp_k * sig * np.sqrt(2 * np.pi)
    rows = []
    # Positions x orders x lambdas grid.
    for name in positions:
        v, y = _pre(cfg, name, line=line, pol=pol)
        # The same injected line is reused for every (order, lambda).
        gauss = inj_amp_k * np.exp(-0.5 * ((v - inj_v0) / sig) ** 2)
        # Every baseline polynomial order is tried with every lambda.
        for order in orders:
            for lam in lambdas:
                # Baseline the REAL spectrum with and without the
                # injection; the difference of the two windowed areas is
                # the part of the injected line that survived (the real
                # sky signal and its baseline errors cancel to first order).
                r0 = baseline.finalize(
                    cfg, v, y, order=order, l2_lambda=lam, protect_kms=protect
                )
                r1 = baseline.finalize(
                    cfg,
                    v,
                    y + gauss,
                    order=order,
                    l2_lambda=lam,
                    protect_kms=protect,
                )
                w_rec = _w(r1["v"], r1["ysub"], win=w_win) - _w(
                    r0["v"], r0["ysub"], win=w_win
                )
                rows.append(
                    dict(
                        name=name,
                        order=order,
                        lam=lam,
                        recovery=w_rec / w_true,
                        rms_off_mK=1e3 * r0["rms_native"],
                    )
                )
        # Progress line per position.
        if verbose:
            print(f"  {name} done", flush=True)
    df = pd.DataFrame(rows)
    suffix = "" if line == "OH1667" else f"_{line}"
    df.to_csv(
        cfg.reduced_dir / f"baseline_order_study{suffix}.csv", index=False
    )
    return df


def plot_baseline_study(df, save_prefix=None):
    """Two-panel figure: recovered broad-signal flux (%) and off-window
    rms (mK) vs. baseline order, one line per ridge strength lambda.

    Saved to ``{save_prefix}/baseline_order_study.png`` when
    ``save_prefix`` is given; the figure is always returned.

    The colour table only knows the default lambdas (0, 1e-3, 1e-2,
    1e-1); any other ``lam`` in ``df`` raises KeyError.  The left-panel
    title always names the default 5 mK / 60 km/s / -70 km/s injection.
    """
    # Headless backend.  Note this switches the GLOBAL pyplot backend,
    # which also affects an interactive session that calls this.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fixed colour per default ridge strength (KeyError for others).
    colors = {0.0: "k", 1e-3: "royalblue", 1e-2: "#228833", 1e-1: "#EE6677"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    # One curve per ridge strength: left = mean +/- std recovery over
    # positions (in %), right = mean off-window rms (mK).
    for lam, g in df.groupby("lam"):
        gg = g.groupby("order")["recovery"].agg(["mean", "std"])
        lbl = "OLS ($\\lambda=0$)" if lam == 0 else f"$\\lambda={lam:g}$"
        a1.errorbar(
            gg.index,
            100 * gg["mean"],
            yerr=100 * gg["std"],
            fmt="o-",
            ms=4,
            capsize=2.5,
            color=colors[lam],
            label=lbl,
        )
        rr = g.groupby("order")["rms_off_mK"].mean()
        a2.plot(rr.index, rr.values, "o-", ms=4, color=colors[lam], label=lbl)
    # Reference line: 100% recovery (the W_WIN-limited ceiling is ~98%).
    a1.axhline(100, color="0.6", lw=0.7, ls="--")
    a1.set(
        xlabel="polynomial order",
        ylabel="recovered flux (%)",
        title=(
            "Broad-signal recovery\n"
            "(5 mK, 60 km/s FWHM injected at $-70$ km/s)"
        ),
    )
    a1.legend(fontsize=8)
    a2.set(
        xlabel="polynomial order",
        ylabel="off-window rms (mK, native)",
        title="Baseline flatness outside science window",
    )
    fig.tight_layout()
    # Optional PNG; the figure is returned either way.
    if save_prefix is not None:
        fig.savefig(
            f"{save_prefix}/baseline_order_study.png",
            dpi=150,
            bbox_inches="tight",
        )
    return fig
