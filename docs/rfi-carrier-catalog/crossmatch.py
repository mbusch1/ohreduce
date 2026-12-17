"""Cross-match the carrier catalogue (build_catalog.py) with known emitters.

Tests, in this order of precedence for the final label:
  ghost      negative member of an opposite-sign pair exactly one fsw throw
             (4.000 MHz) apart: the fold image of the positive member
  image      negative cluster whose source frequency (f + throw) lies ABOVE the
             band: an emitter seen only in the reference phase; its known-band
             match is made at f + throw
  band       inside the allocation / observed range of a known emitter (KNOWN)
  roundfreq  within 0.5 kHz of a 100 kHz multiple (internal-spur candidate)
  none       unidentified
Independent flags: cross-project recurrence (same topocentric frequency within
2 kHz in another project), Iridium channel offset, near an OH line.
Chance rates for the ghost, round-frequency and cross-project tests are
estimated by repeating each test at shifted offsets.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
THROW_MHZ, GHOST_TOL, XPROJ_TOL, ROUND_TOL = 4.0, 1.5e-3, 2.0e-3, 0.5e-3  # MHz
OH = {
    "OH1612": 1612.231,
    "OH1665": 1665.402,
    "OH1667": 1667.359,
    "OH1720": 1720.530,
}
C_KMS = 299792.458

# Known emitters: (lo, hi MHz, name, direction, ref key).  Topocentric sky
# frequency.
KNOWN = [
    (
        1602.0,
        1609.0,
        "GLONASS as observed at the GBT (2003 table: 1602-1609 MHz)",
        "space-to-Earth",
        "langston",
    ),
    (
        1597.55,
        1605.89,
        "GLONASS L1 (FDMA, 1602 + 0.5625k MHz, k=-7..+6)",
        "space-to-Earth",
        "navipedia",
    ),
    (1610.0, 1618.725, "Globalstar MSS uplink", "Earth-to-space", "ntia1610"),
    (
        1616.0,
        1626.5,
        "Iridium (duplex 1616-1626, simplex/ring alert 1626-1626.5)",
        "both",
        "iridium",
    ),
    (
        1626.5,
        1660.5,
        "MSS uplink, Inmarsat (aero AMS(R)S 1646.5-1660.5)",
        "Earth-to-space",
        "ntia1626",
    ),
    (
        1668.4,
        1700.0,
        "MetAids (radiosondes, '1680 MHz band')",
        "air-to-ground",
        "itu1165",
    ),
    (1679.7, 1680.4, "GOES-R DCPR downlink", "space-to-Earth", "goesr"),
    (
        1681.15,
        1692.05,
        "GOES-R GRB (1686.6 MHz centre)",
        "space-to-Earth",
        "goesr",
    ),
    (
        1696.0,
        1709.0,
        "POES HRPT / Metop AHRPT / FY-3 (1698, 1701.3, 1702.5, 1704.5, 1707)",
        "space-to-Earth",
        "hrpt",
    ),
    (
        1695.0,
        1710.0,
        "AWS-3 unpaired mobile uplink",
        "mobile-to-base",
        "fccaws",
    ),
    (1710.0, 1755.0, "AWS-1 mobile uplink", "mobile-to-base", "fccaws"),
    (
        1724.0,
        1726.0,
        "GBT 2003 L-band table: unidentified strong source",
        "?",
        "langston",
    ),
]
# Protected / passive radio-astronomy bands (context: anything here is a
# violation or internal). Topocentric sky coverage (common range over sessions,
# MHz) of each project's IFs, from the .topo.npy sidecars of the caches.
COVERAGE = {
    ("AGBT25A_129", 0): (1607.034, 1623.774),
    ("AGBT25A_129", 1): (1656.076, 1672.817),
    ("AGBT25A_129", 2): (1710.129, 1726.870),
    ("AGBT24B_320", 1): (1655.210, 1671.799),
    ("Eos", 1): (1656.246, 1672.964),
    ("Eos", 2): (1710.298, 1727.017),
}
RA_BANDS = [
    (1610.6, 1613.8, "RA 1610.6-1613.8"),
    (1660.0, 1670.0, "RA 1660-1670 (1660.5-1668.4 passive)"),
    (1718.8, 1722.2, "RA 1718.8-1722.2 (footnote US 1720 OH)"),
]


def iridium_offset_khz(f):
    n = np.round(((f - 1616.0) / 0.0208333 + 1) / 2)
    return (f - (1616.0 + 0.0208333 * (2 * n - 1))) * 1e3


def pair_test(f, z, off, lo, hi, tol=GHOST_TOL):
    """Index of an opposite-sign partner whose frequency span [lo, hi] (MHz)
    contains f + off (within tol), or -1.  Spans matter: a wandering or
    broadband emitter (Iridium) is one wide cluster."""
    out = np.full(f.size, -1)
    for i in range(f.size):
        x = f[i] + off
        j = np.flatnonzero(
            (lo - tol <= x) & (x <= hi + tol) & (np.sign(z) != np.sign(z[i]))
        )
        if j.size:
            out[i] = j[np.argmin(np.abs(f[j] - x))]
    return out


def main():
    t = pd.read_csv(OUT / "carriers_all_projects.csv")
    t["ghost_of"] = np.nan
    t["has_ghost"] = False
    chance = {}
    for p, g in t.groupby("project"):
        f, z = g.center_mhz.to_numpy(), g.z_med.to_numpy()
        lo, hi = g.lo_mhz.to_numpy(), g.hi_mhz.to_numpy()
        n_real = 0
        for off in (THROW_MHZ, -THROW_MHZ):
            j = pair_test(f, z, off, lo, hi)
            for i in np.flatnonzero(j >= 0):
                neg, pos = (i, j[i]) if z[i] < 0 else (j[i], i)
                t.loc[g.index[neg], "ghost_of"] = f[pos]
                t.loc[g.index[pos], "has_ghost"] = True
        n_span = int(t.loc[g.index, "ghost_of"].notna().sum())
        # Significance uses the POINT test (centre to centre): with spans the
        # chained Iridium block of AGBT25A_129 IF0 matches almost any offset.
        lo, hi = f, f
        n_real = 0
        for off in (THROW_MHZ, -THROW_MHZ):
            j = pair_test(f, z, off, lo, hi)
            n_real += int(sum(1 for i in np.flatnonzero(j >= 0) if z[i] < 0))
        # chance: same test at offsets 3.5-4.5 MHz excluding +-20 kHz of the
        # throw
        offs = [
            o for o in np.arange(3.5, 4.5, 0.01) if abs(o - THROW_MHZ) > 0.02
        ]
        nn = []
        for o in offs:
            hit = np.zeros(f.size, bool)
            for sgn in (1, -1):
                j = pair_test(f, z, sgn * o, lo, hi)
                k = np.flatnonzero(j >= 0)
                # count the negative member of each pair once, as for the real
                # test
                for i in k:
                    hit[i if z[i] < 0 else j[i]] = True
            nn.append(hit.sum())
        chance[p] = (n_real, float(np.mean(nn)), n_span)
    # cross-project recurrence
    t["other_projects"] = ""
    xchance = {}
    for p, g in t.groupby("project"):
        others = t[t.project != p]
        hits = []
        for idx, f in zip(g.index, g.center_mhz):
            m = others[np.abs(others.center_mhz - f) < XPROJ_TOL]
            hits.append(",".join(sorted(m.project.unique())))
        t.loc[g.index, "other_projects"] = hits
        # expected chance matches for each carrier from the local density of
        # the other projects' carriers (+-250 kHz around it)
        of = others.center_mhz.to_numpy()
        t.loc[g.index, "xproj_expected"] = [
            (np.abs(of - f) < 0.25).sum() * (2 * XPROJ_TOL) / 0.5
            for f in g.center_mhz
        ]
        # chance: shift this project's frequencies by 5-50 kHz
        sh = [
            np.mean(
                [
                    (
                        np.abs(
                            others.center_mhz.to_numpy()[None, :]
                            - (g.center_mhz.to_numpy()[:, None] + s)
                        )
                        < XPROJ_TOL
                    )
                    .any(1)
                    .sum()
                    for s in (d, -d)
                ]
            )
            for d in np.arange(0.005, 0.05, 0.002)
        ]
        xchance[p] = (int((np.array(hits) != "").sum()), float(np.mean(sh)))

    # known bands
    def bands(f):
        return "; ".join(n for lo, hi, n, _, _ in KNOWN if lo <= f <= hi)

    def ra(f):
        return "; ".join(n for lo, hi, n in RA_BANDS if lo <= f <= hi)

    top = np.array([COVERAGE[(p, i)][1] for p, i in zip(t.project, t.ifnum)])
    image = (
        t.ghost_of.isna() & (t.z_med < 0) & (t.center_mhz + THROW_MHZ > top)
    )
    t["image"] = image
    t["source_mhz"] = np.where(image, t.center_mhz + THROW_MHZ, t.center_mhz)
    t["known_band"] = t.source_mhz.map(bands)
    t["ra_band"] = t.center_mhz.map(ra)
    t["iridium_off_khz"] = np.where(
        t.center_mhz.between(1616.0, 1626.5),
        iridium_offset_khz(t.center_mhz),
        np.nan,
    )
    t["round_off_khz"] = (t.center_mhz - np.round(t.center_mhz, 1)) * 1e3
    t["roundfreq"] = t.round_off_khz.abs() < ROUND_TOL * 1e3
    near = []
    for f in t.center_mhz:
        v = {k: C_KMS * (1 - f / r) for k, r in OH.items()}
        k = min(v, key=lambda q: abs(v[q]))
        near.append(f"{k} {v[k]:+.0f} km/s" if abs(v[k]) < 300 else "")
    t["near_oh"] = near
    lab = np.where(
        t.ghost_of.notna(),
        "ghost",
        np.where(
            t.image,
            "image",
            np.where(
                t.known_band != "",
                "band",
                np.where(t.roundfreq, "roundfreq", "none"),
            ),
        ),
    )
    t["label"] = lab
    t = t.sort_values(["project", "center_mhz"]).reset_index(drop=True)
    t.to_csv(OUT / "carriers_crossmatched.csv", index=False)
    rc = pd.DataFrame(
        {
            p: dict(
                ghost_pairs=v[0],
                ghost_pairs_chance=v[1],
                ghost_labels_span=v[2],
            )
            for p, v in chance.items()
        }
    ).T
    rc["xproj"] = [xchance[p][0] for p in rc.index]
    rc["xproj_chance"] = [xchance[p][1] for p in rc.index]
    rc["round"] = t.groupby("project").roundfreq.sum()
    rc["round_chance"] = t.groupby("project").size() * (2 * ROUND_TOL / 0.1)
    rc.to_csv(OUT / "chance_rates.csv")
    print(rc.round(1))
    print(
        t.groupby(["project", "ifnum", "label"]).size().unstack(fill_value=0)
    )


if __name__ == "__main__":
    main()
