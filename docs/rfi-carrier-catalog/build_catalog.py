"""Cluster the staged-flagging carrier detections of every ohreduce project
into carriers (topocentric), and write per-project + merged tables.

Input: each project's stage-4 candidate CSVs ({session}_carrier_candidates.csv,
pass 1) and, where present, its stage-5 epoch-stack table.  Clustering is the
same single-linkage rule as staged_flagging.global_carrier_catalogue (tol 1.5
kHz); a cluster is a carrier when it was flagged in >= 2 sessions or in an
epoch stack (the pipeline's own stage-6 criterion).
"""

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
OUT = Path(__file__).resolve().parent
PROJECTS = {
    "AGBT25A_129": dict(
        cache=HOME / "AGBT25A_129_m31northern/Reduced_staged5/cache",
        stage5=None,
    ),
    "AGBT24B_320": dict(
        cache=HOME / "AGBT24B_320_nuclearwindsurvey/Reduced_pass1/*/cache",
        stage5=None,
    ),
    "Eos": dict(
        cache=HOME / "EosMolecularCloud/Reduced_ohreduce/cache",
        stage5=HOME
        / "EosMolecularCloud/Reduced_ohreduce/stage5_candidates.csv",
    ),
}
TOL_HZ, MIN_SESS = 1.5e3, 2


def load(name, cfg):
    parts = []
    for f in sorted(
        glob.glob(str(cfg["cache"]) + "/s*_carrier_candidates.csv")
    ):
        t = pd.read_csv(f)
        if len(t):
            # sessions of different clouds (24B_320) share labels sNN: keep the
            # dir
            tag = (
                Path(f).parent.parent.name if "*" in str(cfg["cache"]) else ""
            )
            t["sess"] = (
                t.session
            )  # GBT session label: recurrence is across epochs
            t["stage5"] = False
            parts.append(
                t[
                    [
                        "freq_hz",
                        "z",
                        "nchan",
                        "flagged",
                        "in_protect",
                        "ifnum",
                        "sess",
                        "stage5",
                        "session",
                    ]
                ]
            )
    if cfg["stage5"] is not None and Path(cfg["stage5"]).exists():
        t = pd.read_csv(cfg["stage5"])
        t["sess"] = t.group
        t["stage5"] = True
        t["session"] = t.group
        parts.append(
            t[
                [
                    "freq_hz",
                    "z",
                    "nchan",
                    "flagged",
                    "in_protect",
                    "ifnum",
                    "sess",
                    "stage5",
                    "session",
                ]
            ]
        )
    c = pd.concat(parts, ignore_index=True)
    return (
        c[c.flagged.astype(bool)].sort_values("freq_hz").reset_index(drop=True)
    )


def cluster(c):
    f = c.freq_hz.to_numpy()
    brk = np.flatnonzero(np.diff(f) > TOL_HZ) + 1
    rows = []
    for g in np.split(np.arange(len(c)), brk):
        d = c.iloc[g]
        sess = set()
        for s in d.sess:
            sess |= set(s.split(",")) if "," in s else {s}
        rows.append(
            dict(
                center_mhz=float(np.median(d.freq_hz)) / 1e6,
                lo_mhz=float(d.freq_hz.min()) / 1e6,
                hi_mhz=float(d.freq_hz.max()) / 1e6,
                width_khz=float(d.freq_hz.max() - d.freq_hz.min()) / 1e3,
                n_rows=len(d),
                n_sessions=len(sess),
                stage5=bool(d.stage5.any()),
                ifnum=int(d.ifnum.mode()[0]),
                z_med=float(np.median(d.z)),
                frac_pos=float((d.z > 0).mean()),
                frac_in_protect=float(d.in_protect.astype(bool).mean()),
            )
        )
    t = pd.DataFrame(rows)
    t["carrier"] = t.stage5 | (t.n_sessions >= MIN_SESS)
    return t


if __name__ == "__main__":
    allc = []
    for name, cfg in PROJECTS.items():
        c = load(name, cfg)
        t = cluster(c)
        t.insert(0, "project", name)
        nsess = c.session[~c.stage5].nunique()
        t["n_sessions_total"] = nsess
        t.to_csv(OUT / f"clusters_{name}.csv", index=False)
        print(
            f"{name}: {len(c)} flagged rows -> {len(t)} clusters, "
            f"{int(t.carrier.sum())} carriers "
            f"({nsess} sessions)"
        )
        allc.append(t[t.carrier])
    pd.concat(allc, ignore_index=True).to_csv(
        OUT / "carriers_all_projects.csv", index=False
    )
