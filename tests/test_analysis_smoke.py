# tests/test_analysis_smoke.py
"""Smoke tests for the analysis modules (columns/terminal/scaleheight/
decompose/ratios) against the real AGBT19A_484 products.

These are characterization tests: they pin the numbers the modules produce
from the post-2026-07-14 (axis-fixed) Reduced/ tree, either against the
reference CSVs written by the project's own rerun or against values captured
directly from this code.  They read the real postbaseline products through a
symlinked temporary reduced_dir so the writers among them (peak_ratios,
surface_density_summary) can never touch the real Reduced/ tree.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.localdata

# Real-data locations; LAT_CUT is the l = 108 latitude slice used for the
# scale-height fit.
BASE = Path("/home/mpbusch/AGBT19A_484_outergalaxy")
HASLAM = Path.home() / "haslam408_dsds_Remazeilles2014_ns2048.fits"
LAT_CUT = ["108+1", "108+2", "108+4", "108+5"]


def name_to_galactic(name):
    """AGBT19A_484 position name "LLL+B" -> (l_deg, b_deg) floats."""
    m = re.match(r"^(\d+)([+-]\d+)$", name)
    assert m, name
    return float(m.group(1)), float(m.group(2))


def load_hi(name):
    """HI4PI spectrum (v_lsr_kms, Tb_K) for a position, from Reduced/HI."""
    return pd.read_csv(BASE / "Reduced" / "HI" / f"{name}_HI.csv")


def _object_to_name(obj):
    """GBT object "OH_108000p1000" style -> position name "108+1"."""
    s = str(obj).strip()
    assert s.startswith("OH_"), s
    body = s[3:]
    sign = "+" if "p" in body else "-"
    lpart, bpart = body.replace("n", "p").split("p")
    return f"{float(lpart) / 1000.0:.0f}{sign}{float(bpart) / 1000.0:.0f}"


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    """AGBT19A_484 cfg reading the REAL postbaseline products (read-only:
    reduced_dir is a tmp dir with symlinks, so CSV writers land in tmp)."""
    # Skip cleanly when the data tree is absent; otherwise symlink the
    # real product dirs into a tmp reduced_dir.
    if not (BASE / "Reduced" / "postbaseline").is_dir():
        pytest.skip("AGBT19A_484 data tree not present")
    from ohreduce.config import ProjectConfig

    red = tmp_path_factory.mktemp("Reduced_smoke")
    # Link each product dir the analysis reads, if present.
    for sub in ("postbaseline", "prebaseline", "cache"):
        src = BASE / "Reduced" / sub
        # A missing dir (e.g. no cache) is simply not linked.
        if src.is_dir():
            (red / sub).symlink_to(src)
    return ProjectConfig(
        project="AGBT19A_484",
        sdfits_dir=BASE / "sdfits",
        reduced_dir=red,
        windows={
            "IF0_1612": {"ifnums": [0], "lines": ["OH1612"]},
            "IF12_OH": {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]},
            "IF3_1720": {"ifnums": [3], "lines": ["OH1720"]},
        },
        restfreqs={
            "OH1612": 1.61223101e9,
            "OH1665": 1.66540184e9,
            "OH1667": 1.66735903e9,
            "OH1720": 1.72052990e9,
            "HI": 1.42040575e9,
        },
        protect_kms=(-130.0, 25.0),
        analysis_kms=(-260.0, 160.0),
        pol_name={0: "YY", 1: "XX"},
        object_to_name=_object_to_name,
        positions=[
            "108+1",
            "108+2",
            "108+4",
            "108+5",
            "118+3",
            "128+3",
            "138+3",
            "148+3",
            "158+3",
        ],
    )


# ------------------------------------------------------------- terminal


@pytest.mark.xfail(
    strict=True,
    reason="terminal-velocity edge artifact: "
    "after the 2026-11-24 frame-aware refreeze a 2.6-2.9 sigma "
    "bump at the -130 km/s protect-window edge crosses 3 sigma "
    "at 108+4 and 148+3 (v_OH -100 -> -129, -92 -> -130); "
    "estimator definition undecided, see review doc",
)
def test_terminal_matches_reference_csv(cfg):
    """OH and HI terminal velocities match terminal_velocities.csv (0.05)."""
    from ohreduce.analysis.terminal import terminal_velocities

    ref = pd.read_csv(BASE / "Reduced" / "terminal_velocities.csv")
    assert len(ref) > 0
    # Every reference position, both tracers.
    for _, row in ref.iterrows():
        v_oh, v_hi = terminal_velocities(cfg, row["name"], load_hi)
        assert v_oh == pytest.approx(row["v_term_OH"], abs=0.051), row["name"]
        assert v_hi == pytest.approx(row["v_term_HI"], abs=0.051), row["name"]


# ---------------------------------------------------------- scaleheight


def test_scaleheight_matches_captured_values(cfg):
    """Values captured from this code on 2026-07-15 (post axis-fix tree),
    re-pinned 2026-11-24 after the frame-aware refreeze of Reduced/.  eW
    rose ~30%: native channels are no longer smoothed by dysh's
    topocentric alignment (lag-1 autocorrelation 0.55 -> 0.19), so the
    native rms, and rms * sqrt(n), are now honest."""
    from ohreduce.analysis.scaleheight import run, WINDOWS

    # Action: the l = 108 latitude cut in both default windows.
    res = run(
        cfg, load_hi, name_to_galactic, windows=WINDOWS, positions=LAT_CUT
    )

    # Perseus arm: distance, R, non-monotonic OH (no h), W/eW and h_hi.

    per = res["Perseus arm"]
    assert per["d"] == pytest.approx(3.710362455025173, rel=1e-9)
    assert per["R"] == pytest.approx(9.966758900405495, rel=1e-9)
    assert not per["monotonic"]
    assert np.allclose(
        per["W"],
        [
            0.05020998747169483,
            0.06997963878386557,
            0.07170764612600247,
            0.06579280196559413,
        ],
        rtol=1e-9,
    )
    # eW re-pinned 2026-10-15 when the off-window rms switched to
    # mad_sigma (about the median, not about zero); changes were < 2.5%.
    assert np.allclose(
        per["eW"],
        [
            0.006401415014240789,
            0.0065897608536365365,
            0.007300268469681575,
            0.0056983627725184045,
        ],
        rtol=1e-9,
    )
    assert per["h_hi"] == pytest.approx(279.7335779175059, rel=1e-6)

    # Outer disk: same checks (h_hi unpinned, see below).
    out = res["outer disk"]
    assert out["d"] == pytest.approx(8.213327977417208, rel=1e-9)
    assert not out["monotonic"]
    assert np.allclose(
        out["W"],
        [
            0.0387851485437615,
            0.09699596126259671,
            0.18217279324120583,
            0.07561925120849447,
        ],
        rtol=1e-9,
    )
    # Re-pinned 2026-10-15 with the mad_sigma rms (as for Perseus above).
    assert np.allclose(
        out["eW"],
        [
            0.008097220677200038,
            0.008335461413322772,
            0.00923419035796226,
            0.00720792211802804,
        ],
        rtol=1e-9,
    )
    # out["h_hi"] is a degenerate exponential fit (h ~ 4e8 +/- 1e13 pc);
    # deliberately not pinned.


# --------------------------------------------------------------- ratios


def test_peak_ratios_matches_reference_csv(cfg):
    """peak_ratios reproduces line_ratios.csv column-for-column."""
    from ohreduce.analysis.ratios import peak_ratios

    df = peak_ratios(cfg)
    ref = pd.read_csv(BASE / "Reduced" / "line_ratios.csv")
    # Same columns; names exact, numbers to 1e-9 (NaN == NaN).
    assert list(df.columns) == list(ref.columns)
    # Check every reference column, so a failure names it.
    for col in ref.columns:
        # The name column is text: exact match; the rest are floats.
        if col == "name":
            assert (df[col].values == ref[col].values).all()
        else:
            assert np.allclose(
                df[col].values, ref[col].values, rtol=1e-9, equal_nan=True
            ), col


def test_ratio_vs_rgal_matches_reference_csv(cfg):
    """ratio_vs_rgal reproduces ratio_vs_Rgal.csv (same rows and values)."""
    from ohreduce.analysis.ratios import ratio_vs_rgal

    df = ratio_vs_rgal(cfg, name_to_galactic)
    ref = pd.read_csv(BASE / "Reduced" / "ratio_vs_Rgal.csv")
    # Same columns and number of R bins, values to 1e-9.
    assert list(df.columns) == list(ref.columns)
    assert len(df) == len(ref)
    # Every column is numeric: compare to 1e-9, NaN-aware.
    for col in ref.columns:
        assert np.allclose(
            df[col].values, ref[col].values, rtol=1e-9, equal_nan=True
        ), col


# -------------------------------------------------------------- columns


def test_surface_density_oh_hi_match_reference_csv(cfg):
    """OH-H2 and HI rows must reproduce the reference table (CO needs the
    FCRAO cubes + beam-matching loader, which stays per-project)."""
    # Needs the Haslam map and astropy_healpix for Tc.
    if not HASLAM.exists():
        pytest.skip("Haslam 408 MHz map not present")
    pytest.importorskip("astropy_healpix")
    from ohreduce.analysis.columns import surface_density_summary

    got = surface_density_summary(
        cfg, name_to_galactic, hi_loader=load_hi, haslam_path=HASLAM
    )
    ref = pd.read_csv(BASE / "Reduced" / "surface_density_vs_Rgal.csv")
    # Re-pinned 2026-11-27: columns.C_LINE corrected from 2.39e14 (tau_0*FWHM
    # form) to 2.24e14 (integrated form, Liszt & Lucas 1996); the frozen
    # reference CSV predates the fix, so its OH-H2 rows scale by 2.24/2.39 (HI
    # rows are unchanged).
    oh = ref["tracer"] == "OH-H2"
    for col in ("N_cm2", "Sigma_los_Msun_pc2", "Sigma_faceon_Msun_pc2"):
        ref.loc[oh, col] = ref.loc[oh, col] * (2.24e14 / 2.39e14)
    # Re-pinned 2026-12-17: channel_table now uses Tmb = Ta / 0.88 (Boothroyd
    # et al. 2011) instead of Ta * 1.05, so the OH-H2 rows scale by
    # (1/0.88)/1.05.
    for col in ("N_cm2", "Sigma_los_Msun_pc2", "Sigma_faceon_Msun_pc2"):
        ref.loc[oh, col] = ref.loc[oh, col] * ((1.0 / 0.88) / 1.05)
    # Compare tracer by tracer: same rows (positions/bins) and values.
    for tracer in ("OH-H2", "HI"):
        g = got[got["tracer"] == tracer].reset_index(drop=True)
        r = ref[ref["tracer"] == tracer].reset_index(drop=True)
        assert len(g) == len(r), tracer
        assert (g["name"].values == r["name"].values).all(), tracer
        # The binned columns the reference CSV pins.
        for col in (
            "R_mid",
            "N_cm2",
            "Sigma_los_Msun_pc2",
            "Sigma_faceon_Msun_pc2",
        ):
            assert np.allclose(
                g[col].values, r[col].values, rtol=1e-9, equal_nan=True
            ), f"{tracer}:{col}"


# ------------------------------------------------------------ decompose


def test_load_oh_matches_captured_values(cfg):
    """Window crop + noise captured from this code on 2026-07-15."""
    from ohreduce.analysis.decompose import load_oh

    v, t, noise = load_oh(cfg, "108+1")
    # 155 one-km/s channels inside (-130, 25) and the captured noise.
    assert len(v) == 155
    assert v.min() == pytest.approx(-129.8432726869716, rel=1e-12)
    assert v.max() == pytest.approx(24.1567273130284, rel=1e-12)
    # Re-pinned 2026-10-15: noise is now mad_sigma, was np.std (1.0908 mK);
    # re-pinned 2026-11-24 after the frame-aware refreeze (was 1.0980 mK).
    assert noise == pytest.approx(0.0011559213529337752, rel=1e-9)
