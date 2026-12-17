"""Waterfall plots of one session before and after each flagging stage.

Typical use (staged path; any ``staged_params`` options are honoured, so the
same call shows the effect of an opt-in stage)::

    from ohreduce import waterfall
    cap = waterfall.capture_session(cfg, "s16", "M31-16", ifnum=1)
    waterfall.plot_stages(cap, pol=0, frange_mhz=(1665.0, 1669.5))
    # compare option sets on the same data
    caps = {
        "default": cap,
        "sumthreshold": waterfall.capture_session(cfg2, "s16", "M31-16", 1),
    }
    waterfall.plot_options(caps, pol=0, frange_mhz=(1665.0, 1669.5))

``capture_session`` re-runs ``calibrate._reduce_staged`` for one (session,
source, IF) with ``capture=`` set: nothing is written to the cache.  The
result holds, per pol and scan, the raw folded calibrated waterfall (float32,
topocentric channels) and the cells each per-dump stage removed, plus the
session-level channel masks (2b, 4, 6, configured carriers, the union, the
prefold refills) and the flagged session average.

What is drawn: each scan's waterfall with its channels' time median and each
dump's median removed (the stage-2 residual, so steady lines and the bandpass
are gone and time-variable RFI stands out), in units of the robust noise,
scans stacked in time.  Masked cells are drawn over it, in mid-gray for cells
removed by earlier stages and in black for those the current stage adds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .staged_flagging import _stage2_residual

# Stage order for the cumulative panels: (key, label, kind)
STAGES = (
    ("raw", "raw (no flags)", None),
    ("stage1", "+ stage 1: bad dumps", "dump"),
    ("stage2", "+ stage 2: cells / flickering channels", "cell"),
    ("sumthreshold", "+ stage 2s: SumThreshold", "cell"),
    ("moments", "+ stage 2m: moment bursts (excised)", "cell"),
    ("dropped", "+ stage 2c: wandering scans", "scan"),
    ("stage6", "+ stage 6: catalogue bursts", "cell"),
    ("channels", "+ channel masks: 2b, 4, 6 steady, carriers", "chan"),
)
_CHAN_KEYS = ("stage2b", "stage6_steady", "rfi")


def capture_session(
    cfg, session, source, ifnum, plnums=(0, 1), fdnum=0, path=None
):
    """Run the staged flagging for one (session, source, IF) and return the
    capture dict (see module docstring).  ``session`` is "s16" or 16;
    ``path`` overrides the raw SDFITS directory.  Requires
    ``cfg.staged_flagging``."""
    from dysh.fits.gbtfitsload import GBTFITSLoad
    from .calibrate import _reduce_staged, _sources_scans, select_scans

    if not getattr(cfg, "staged_flagging", False):
        raise ValueError("capture_session needs cfg.staged_flagging=True")
    n = int(str(session).lstrip("s"))
    label = f"s{n:02d}"
    path = (
        Path(path)
        if path
        else cfg.sdfits_dir / f"{cfg.project}_{n:02d}.raw.vegas"
    )
    sdf = GBTFITSLoad(path)
    srcs = _sources_scans(sdf, getattr(cfg, "source_filter", None))
    if source not in srcs:
        raise KeyError(f"{source} not in {label}: {sorted(srcs)}")
    scans = select_scans(cfg, sdf, source, srcs[source], ifnum)
    if not scans:
        raise ValueError(f"no scans of {source} in IF {ifnum} in {label}")
    cap = {}
    out, cand = _reduce_staged(
        cfg,
        sdf,
        label,
        source,
        cfg.object_to_name(source),
        scans,
        ifnum,
        tuple(plnums),
        fdnum,
        verbose=False,
        capture=cap,
    )
    if "f_topo" not in cap:
        raise RuntimeError(
            "staged reduction produced no output for this selection"
        )
    cap["candidates"] = cand
    return cap


def _residual_stack(cap, pol, csl):
    """Stage-2 residual of every scan of ``pol`` over the channel slice
    ``csl``, stacked in time, in units of its robust noise; plus the scan
    boundaries."""
    rows, bounds = [], [0]
    for r in cap["scans"][pol]:
        wf = np.asarray(r["wf"], float)
        wf = np.where(r["stage1"][:, None], np.nan, wf)  # as stage 2 sees it
        z, _, _ = _stage2_residual(wf)
        rows.append(z[:, csl])
        bounds.append(bounds[-1] + z.shape[0])
    return np.vstack(rows), bounds


def stage_masks(cap, pol, csl=slice(None)):
    """Cumulative cell masks after each stage, as {key: bool [ndump_total,
    nchan]}.

    Keys follow :data:`STAGES`; a stage that did not run (option off) repeats
    the previous mask.  "channels" adds the union's channel masks (with the
    prefold refills un-masked) to every dump.
    """
    recs = cap["scans"][pol]
    nch = np.zeros(cap["f_topo"].size)[csl].size

    def stack(fn):
        return (
            np.vstack([fn(r) for r in recs])
            if recs
            else np.zeros((0, nch), bool)
        )

    out = {}
    cur = stack(lambda r: ~np.isfinite(np.asarray(r["wf"], float)[:, csl]))
    out["raw"] = cur.copy()
    for key, _, kind in STAGES[1:]:
        if kind == "dump":
            add = stack(lambda r: np.repeat(r["stage1"][:, None], nch, axis=1))
        elif kind == "scan":
            add = stack(
                lambda r: np.full((len(r["stage1"]), nch), bool(r["dropped"]))
            )
        elif kind == "cell":
            add = stack(
                lambda r: (
                    np.zeros((len(r["stage1"]), nch), bool)
                    if r.get(key) is None
                    else np.asarray(r[key], bool)[:, csl]
                )
            )
        else:  # channel masks
            ch = np.asarray(cap["union"], bool).copy()
            if cap.get("prefold") is not None:
                ch &= ~np.asarray(cap["prefold"], bool)
            add = np.repeat(ch[csl][None, :], cur.shape[0], axis=0)
        cur = cur | add
        out[key] = cur.copy()
    return out


def _channel_slice(f_hz, frange_mhz):
    if frange_mhz is None:
        return slice(None)
    lo, hi = sorted(frange_mhz)
    idx = np.flatnonzero((f_hz >= lo * 1e6) & (f_hz <= hi * 1e6))
    if idx.size == 0:
        raise ValueError(f"frange {frange_mhz} MHz is outside the band")
    return slice(int(idx.min()), int(idx.max()) + 1)


def _draw(ax, z, f_mhz, bounds, prev=None, new=None, vmax=5.0, protect=None):
    import matplotlib.colors as mcolors

    # frequency increasing to the right
    order = np.argsort(f_mhz)
    f = f_mhz[order]
    extent = (f[0], f[-1], z.shape[0], 0)
    ax.imshow(
        z[:, order],
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
        interpolation="nearest",
    )
    for m, col in ((prev, "#8a8a8a"), (new, "#000000")):
        if m is not None and m.any():
            rgba = np.zeros(m.shape + (4,))
            rgba[..., :3] = mcolors.to_rgb(col)
            rgba[..., 3] = m[:, order].astype(float)
            ax.imshow(
                rgba, aspect="auto", extent=extent, interpolation="nearest"
            )
    for b in bounds[1:-1]:
        ax.axhline(b, color="#ffffff", lw=0.4)
    if protect is not None and protect.any():
        pf = f_mhz[protect]
        ax.axvspan(
            pf.min(),
            pf.max(),
            ymin=0.985,
            ymax=1.0,
            color="#3a3a3a",
            clip_on=False,
        )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_stages(
    cap,
    pol=0,
    frange_mhz=None,
    stages=None,
    vmax=5.0,
    save=None,
    ncols=2,
    figsize=None,
):
    """One panel per flagging stage (cumulative), plus the session average
    before (no flags, plain mean) and after flagging.

    ``stages``: keys of :data:`STAGES` to show (default: those that ran, i.e.
    changed something or are always on).  ``frange_mhz``: topocentric MHz
    range to show (default: whole band).  Returns the Figure.
    """
    import matplotlib.pyplot as plt

    f = np.asarray(cap["f_topo"], float)
    csl = _channel_slice(f, frange_mhz)
    fm = f[csl] / 1e6
    z, bounds = _residual_stack(cap, pol, csl)
    masks = stage_masks(cap, pol, csl)
    keys = [k for k, _, _ in STAGES]
    if stages is None:
        stages = ["raw"] + [
            k
            for i, k in enumerate(keys[1:], 1)
            if k in ("stage1", "stage2", "channels")
            or (masks[k] != masks[keys[i - 1]]).any()
        ]
    labels = {k: lab for k, lab, _ in STAGES}
    n = len(stages)
    nrows = int(np.ceil(n / ncols)) + 1
    fig = plt.figure(figsize=figsize or (6.0 * ncols, 2.6 * nrows))
    gs = fig.add_gridspec(nrows, ncols)
    prot = np.asarray(cap["protect"], bool)[csl]
    ntot = z.shape[0] * z.shape[1]
    for i, k in enumerate(stages):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        j = keys.index(k)
        prev = masks[keys[j - 1]] if j > 0 else None
        cur = masks[k]
        new = cur & ~prev if prev is not None else None
        if k == "raw":
            _draw(ax, z, fm, bounds, vmax=vmax, protect=prot)
            ax.set_title(f"{labels[k]}", fontsize=9, loc="left")
        else:
            _draw(
                ax, z, fm, bounds, prev=prev, new=new, vmax=vmax, protect=prot
            )
            ax.set_title(
                f"{labels[k]}: +{int(new.sum())} cells "
                f"({100 * cur.sum() / ntot:.2f}% masked)",
                fontsize=9,
                loc="left",
            )
        ax.set_ylabel("dump (scans stacked)", fontsize=8)
        ax.tick_params(labelsize=7)
    # bottom row: session averages
    ax = fig.add_subplot(gs[nrows - 1, :])
    order = np.argsort(fm)
    raw = np.vstack(
        [np.asarray(r["wf"], float)[:, csl] for r in cap["scans"][pol]]
    )
    before = np.nanmean(raw, axis=0)
    after = np.asarray(cap["average_flagged"][pol], float)[csl]
    off = np.nanmedian(before) - np.nanmedian(after)
    ax.plot(
        fm[order],
        1e3 * (before - off)[order],
        color="#8a8a8a",
        lw=0.6,
        label="before: plain mean, no flags",
    )
    ax.plot(
        fm[order],
        1e3 * after[order],
        color="#1f4e9c",
        lw=0.6,
        label="after: Tsys-weighted, all flags (gaps = masked)",
    )
    if prot.any():
        ax.axvspan(fm[prot].min(), fm[prot].max(), color="#efefef", zorder=-1)
    lo, hi = np.nanpercentile(1e3 * after, [0.5, 99.5])
    pad = 0.5 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(
        "topocentric frequency (MHz); gray band = protected window", fontsize=8
    )
    ax.set_ylabel("T (mK, offset)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle(
        f"{cap['session']} {cap['name']} IF{cap['ifnum']} pol {pol}: stage-2 "
        "residual "
        f"(+-{vmax:g} sigma); gray = masked by earlier stages, black = added "
        "by this stage",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig


def plot_options(
    caps, pol=0, frange_mhz=None, vmax=5.0, save=None, figsize=None
):
    """Compare option sets on the same (session, source, IF): the raw residual,
    then each capture's final mask (all stages), with cells masked by one
    option set but not by the first drawn in black.  ``caps``: {label:
    capture},
    first = reference.  Returns the Figure."""
    import matplotlib.pyplot as plt

    labels = list(caps)
    ref = caps[labels[0]]
    f = np.asarray(ref["f_topo"], float)
    csl = _channel_slice(f, frange_mhz)
    fm = f[csl] / 1e6
    z, bounds = _residual_stack(ref, pol, csl)
    prot = np.asarray(ref["protect"], bool)[csl]
    finals = {k: stage_masks(c, pol, csl)["channels"] for k, c in caps.items()}
    n = len(labels) + 1
    fig, axes = plt.subplots(
        n, 1, figsize=figsize or (11, 2.4 * n), sharex=True
    )
    _draw(axes[0], z, fm, bounds, vmax=vmax, protect=prot)
    axes[0].set_title("raw (no flags)", fontsize=9, loc="left")
    base = finals[labels[0]]
    for ax, k in zip(axes[1:], labels):
        m = finals[k]
        if k == labels[0]:
            _draw(ax, z, fm, bounds, prev=m, vmax=vmax, protect=prot)
            ax.set_title(
                f"{k}: {100 * m.mean():.2f}% masked", fontsize=9, loc="left"
            )
        else:
            _draw(
                ax,
                z,
                fm,
                bounds,
                prev=m & base,
                new=m & ~base,
                vmax=vmax,
                protect=prot,
            )
            ax.set_title(
                f"{k}: {100 * m.mean():.2f}% masked; "
                f"+{int((m & ~base).sum())} / "
                f"-{int((base & ~m).sum())} cells vs {labels[0]} (black = "
                "extra)",
                fontsize=9,
                loc="left",
            )
    for ax in axes:
        ax.set_ylabel("dump", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("topocentric frequency (MHz)", fontsize=8)
    fig.suptitle(
        f"{ref['session']} {ref['name']} IF{ref['ifnum']} pol {pol}",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig
