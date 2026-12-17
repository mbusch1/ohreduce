"""LaTeX tables for the carrier catalogue report (written to tables/*.tex)."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
TAB = OUT / "tables"
TAB.mkdir(exist_ok=True)
CODES = [
    ("GLONASS as observed", "GLO$_{03}$"),
    ("GLONASS L1", "GLO"),
    ("Globalstar", "GS"),
    ("Iridium", "IRD"),
    ("MSS uplink", "MSS"),
    ("MetAids", "MET"),
    ("GOES-R DCPR", "DCPR"),
    ("GOES-R GRB", "GRB"),
    ("POES", "HRPT"),
    ("AWS-3", "AWS3"),
    ("AWS-1", "AWS1"),
    ("GBT 2003", "U$_{03}$"),
]
LAB = {
    "ghost": "ghost",
    "image": "oob ghost",
    "band": "band",
    "roundfreq": "100k",
    "none": "--",
}


def codes(s):
    if not isinstance(s, str) or not s:
        return ""
    out = []
    for part in s.split("; "):
        for k, c in CODES:
            if part.startswith(k):
                out.append(c)
                break
    return ",".join(dict.fromkeys(out))


def proj_short(p):
    return {"AGBT25A_129": "25A", "AGBT24B_320": "24B", "Eos": "Eos"}[p]


t = pd.read_csv(OUT / "carriers_crossmatched.csv")
t["codes"] = t.known_band.map(codes)
t["frac"] = t.n_sessions / t.n_sessions_total

# 1. summary counts
rows = []
for (p, i), g in t.groupby(["project", "ifnum"]):
    c = g.label.value_counts()
    rows.append(
        f"{p.replace('_', chr(92) + '_')} & {i} & {len(g)} & "
        f"{c.get('band', 0)} & {c.get('ghost', 0)} & "
        f"{c.get('image', 0)} & {c.get('roundfreq', 0)} & {c.get('none', 0)} "
        "& "
        f"{int(g.ra_band.notna().sum())} \\\\"
    )
(TAB / "summary.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# 2. chance rates
rc = pd.read_csv(OUT / "chance_rates.csv", index_col=0)
rows = [
    f"{p.replace('_', chr(92) + '_')} & {int(r.ghost_pairs)} & "
    f"{r.ghost_pairs_chance:.1f} & {int(r.xproj)} & "
    f"{r.xproj_chance:.1f} & {int(r['round'])} & {r.round_chance:.1f} \\\\"
    for p, r in rc.iterrows()
]
(TAB / "chance.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# 3. significant cross-project recurrences (local expected < 0.1), merged
#    across projects
x = t[t.other_projects.notna() & (t.xproj_expected < 0.1)].copy()
x["key"] = np.round(x.center_mhz / 0.004).astype(int)
# merge the matches of all projects: every carrier within 2.5 kHz of a
# significant match, chained
xs = t[t.other_projects.notna()].sort_values("center_mhz")
seeds = x.center_mhz.to_numpy()
xs = xs[[np.abs(seeds - f).min() < 0.0025 for f in xs.center_mhz]]
grp = np.cumsum(np.r_[True, np.diff(xs.center_mhz.to_numpy()) > 0.0025])
rows = []
for _, g in xs.groupby(grp):
    seen = "; ".join(
        f"{proj_short(r.project)} {r.n_sessions}/{r.n_sessions_total} "
        f"({r.z_med:+.0f}"
        + (
            ", out-of-band ghost"
            if r.image
            else ", ghost" if r.label == "ghost" else ""
        )
        + ")"
        for _, r in g.sort_values("project").iterrows()
    )
    f = g.center_mhz.mean()
    note = (
        codes(
            ";".join(
                sorted(set(str(b) for b in g.known_band.dropna()))
            ).replace(";", "; ")
        )
        if False
        else ",".join(
            dict.fromkeys(
                c
                for b in g.known_band.dropna()
                for c in codes(b).split(",")
                if c
            )
        )
    )
    if not note and g.ra_band.notna().any():
        note = "RA band"
    if g.roundfreq.any():
        note += "; 100 kHz"
    rows.append(f"{f:.4f} & {seen} & {note} \\\\")
(TAB / "xproj.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# 4. unidentified positive carriers (label none / roundfreq, z>0), most
#    recurrent first
u = t[t.label.isin(["none", "roundfreq"]) & (t.z_med > 0)].sort_values(
    "frac", ascending=False
)
rows = [
    f"{proj_short(r.project)} & {r.ifnum} & {r.center_mhz:.4f} & "
    f"{r.width_khz:.1f} & {r.n_sessions}/{r.n_sessions_total} "
    f"& {r.z_med:.1f} & {'yes' if isinstance(r.ra_band, str) else ''} & "
    f"{r.round_off_khz:+.2f} & "
    f"{(r.near_oh if isinstance(r.near_oh, str) else '')} \\\\"
    for _, r in u.head(25).iterrows()
]
(TAB / "unident.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")
(TAB / "unident_n.tex").write_text(str(len(u)))

# 5. round-frequency comb
r = t[t.roundfreq].sort_values("center_mhz")
rows = [
    f"{proj_short(q.project)} & {q.center_mhz:.4f} & {q.round_off_khz:+.2f} & "
    f"{q.n_sessions}/{q.n_sessions_total} & "
    f"{q.z_med:+.1f} & {LAB[q.label]} \\\\"
    for _, q in r.iterrows()
]
(TAB / "round.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# 6. in-protect strong negatives (possible astrophysical absorption)
a = t[(t.frac_in_protect > 0.5) & (t.z_med < -10)].sort_values(
    ["project", "center_mhz"]
)
rows = [
    f"{proj_short(q.project)} & {q.center_mhz:.4f} & "
    f"{q.n_sessions}/{q.n_sessions_total} & {q.z_med:.1f} & "
    f"{q.frac_in_protect:.2f} & {q.near_oh} \\\\"
    for _, q in a.iterrows()
]
(TAB / "absorb.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# 7. full catalogue (longtable body)
rows = []
for _, q in t.sort_values(["center_mhz", "project"]).iterrows():
    notes = []
    if isinstance(q.other_projects, str):
        notes.append(
            "also "
            + ",".join(proj_short(s) for s in q.other_projects.split(","))
        )
    if q.image:
        notes.append(f"src {q.source_mhz:.3f}")
    if isinstance(q.ghost_of, float) and not np.isnan(q.ghost_of):
        notes.append(f"of {q.ghost_of:.3f}")
    if isinstance(q.ra_band, str):
        notes.append("RA")
    if q.frac_in_protect > 0.5:
        notes.append("prot")
    rows.append(
        f"{q.center_mhz:.4f} & {q.width_khz:.1f} & {proj_short(q.project)} & "
        f"{q.ifnum} & "
        f"{q.n_sessions}/{q.n_sessions_total} & {q.z_med:+.1f} & "
        f"{LAB[q.label]} & {q.codes} & "
        f"{'; '.join(notes)} \\\\"
    )
(TAB / "catalog.tex").write_text("\n".join(rows) + "\n")
print(
    "tables:",
    sorted(p.name for p in TAB.iterdir()),
    "| catalogue rows",
    len(t),
    "| unident pos",
    len(u),
)
