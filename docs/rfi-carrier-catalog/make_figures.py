"""Figures for the RFI carrier catalogue: one figure per observed frequency
range, one row per project; carriers as stems (height = fraction of that
project's sessions in which they were flagged), known emitter bands shaded."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is set)
from crossmatch import COVERAGE, KNOWN, RA_BANDS, THROW_MHZ  # noqa: E402

OUT = Path(__file__).resolve().parent
COL = {
    "AGBT25A_129": "#257de0",
    "AGBT24B_320": "#f47230",
    "Eos": "#00b894",
}  # categorical slots 1-3
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
SHORT = {
    "GLONASS as observed": "GLONASS (GBT 2003)",
    "GLONASS L1": "GLONASS L1",
    "Globalstar": "Globalstar uplink",
    "Iridium": "Iridium",
    "MSS uplink": "Inmarsat/MSS uplink",
    "MetAids": "MetAids / radiosondes",
    "GOES-R DCPR": "GOES DCPR",
    "GOES-R GRB": "GOES GRB",
    "POES": "POES/Metop HRPT",
    "AWS-3": "AWS-3 uplink",
    "AWS-1": "AWS-1 uplink",
    "GBT 2003": "GBT 2003: unident.",
}
RANGES = [
    ("1612 MHz band (IF0)", 1606.5, 1628.5),
    ("OH main-line band (IF1)", 1654.5, 1675.5),
    ("1720 MHz band (IF2)", 1709.5, 1731.0),
]


def short(name):
    for k, v in SHORT.items():
        if name.startswith(k):
            return v
    return name


def main():
    t = pd.read_csv(OUT / "carriers_crossmatched.csv")
    ntot = t.groupby("project").n_sessions_total.first()
    for k, (title, x0, x1) in enumerate(RANGES):
        projs = [
            p
            for p in COL
            if ((t.project == p) & t.center_mhz.between(x0, x1)).any()
        ]
        fig, axes = plt.subplots(
            len(projs) + 1,
            1,
            figsize=(11, 1.0 + 1.7 * len(projs)),
            sharex=True,
            gridspec_kw=dict(height_ratios=[0.9] + [1.6] * len(projs)),
        )
        # top strip: known emitters and RA bands
        ax = axes[0]
        rows = [b for b in KNOWN if b[1] >= x0 and b[0] <= x1]
        for i, (lo, hi, name, _, _) in enumerate(rows):
            y = i % 3
            ax.add_patch(
                plt.Rectangle(
                    (max(lo, x0), y + 0.15),
                    min(hi, x1) - max(lo, x0),
                    0.7,
                    color="#cfcfcf",
                    lw=0,
                )
            )
            ax.text(
                max(lo, x0) + 0.08,
                y + 0.5,
                short(name),
                va="center",
                ha="left",
                fontsize=7,
                color=INK,
                clip_on=True,
            )
        for lo, hi, name in RA_BANDS:
            if hi >= x0 and lo <= x1:
                ax.add_patch(
                    plt.Rectangle(
                        (max(lo, x0), 3.15),
                        min(hi, x1) - max(lo, x0),
                        0.7,
                        facecolor="white",
                        edgecolor=MUTED,
                        hatch="////",
                        lw=0.5,
                    )
                )
                ax.text(
                    max(lo, x0) + 0.08,
                    3.5,
                    "radio astronomy",
                    va="center",
                    fontsize=7,
                    color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                )
        ax.set_ylim(0, 4)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        # one row per project
        for ax, p in zip(axes[1:], projs):
            g = t[(t.project == p) & t.center_mhz.between(x0, x1)]
            frac = g.n_sessions / ntot[p]
            for (_, r), y in zip(g.iterrows(), frac):
                if r.width_khz > 30:  # wandering / broadband: show its span
                    ax.plot(
                        [r.lo_mhz, r.hi_mhz],
                        [y, y],
                        color=COL[p],
                        lw=2,
                        solid_capstyle="round",
                    )
            ax.vlines(g.center_mhz, 0, frac, color=COL[p], lw=1)
            pos, neg = g.z_med > 0, g.z_med < 0
            ax.scatter(
                g.center_mhz[pos],
                frac[pos],
                s=14,
                color=COL[p],
                zorder=3,
                label="positive",
            )
            ax.scatter(
                g.center_mhz[neg],
                frac[neg],
                s=14,
                facecolor="white",
                edgecolor=COL[p],
                zorder=3,
                label="negative (frequency-switching ghost)",
            )
            for i, j in [
                (i, j)
                for (q, i) in COVERAGE
                if q == p
                for j in [COVERAGE[(q, i)]]
            ]:
                if j[1] >= x0 and j[0] <= x1:
                    for e in j:
                        ax.axvline(e, color=MUTED, lw=0.8, ls="--")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(f"{p}\nfraction of\n{ntot[p]} sessions", fontsize=8)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8)
        axes[1].legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
        axes[-1].set_xlim(x0, x1)
        axes[-1].set_xlabel(
            "topocentric sky frequency (MHz); dashed: band edges (common to "
            "all sessions)",
            fontsize=8,
        )
        fig.tight_layout(h_pad=0.4)
        fig.savefig(OUT / f"fig_range{k}.pdf")
        fig.savefig(OUT / f"fig_range{k}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
