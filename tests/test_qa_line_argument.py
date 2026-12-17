"""QA tools take a line argument (RRL windows), defaulting to OH 1667.

fourier._load_band / delay_spectrum / survey / injection_test and
diagnostics.baseline_study read ``{name}_{line}_{pol}.csv`` and protect every
line of that line's window with its own range (cfg.line_protect_kms).
"""

import numpy as np
import pandas as pd
import pytest

from ohreduce import diagnostics, fourier, rrl
from tests.test_config import make_cfg
from tests.test_protect_ranges import LINES, RF, RRL_PROTECT, gauss, rrl_cfg

C_KMS = 299792.458


def write_pre(cfg, name, line, y_of_v=None, nchan=8192, seed=0):
    """Pre-baseline CSV for ``line`` on the IF6 band (1708.09-1724.97 MHz)."""
    f = np.linspace(1724.97e6, 1708.09e6, nchan)
    rf = cfg.restfreqs[line]
    v = C_KMS * (rf - f) / rf
    y = np.random.default_rng(seed).normal(0, 0.005, nchan)
    if y_of_v is not None:
        y = y + y_of_v(v)
    cfg.pre_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"velocity_kms": v, "Ta_K": y, "freq_Hz": f}).to_csv(
        cfg.pre_dir / f"{name}_{line}_II.csv", index=False
    )
    return f, v, y


def test_line_window_finds_the_window_listing_a_line(tmp_path):
    cfg = rrl_cfg(tmp_path)
    assert cfg.line_window("H156a") == "IF6_C156"
    with pytest.raises(KeyError):
        cfg.line_window("C157a")


def test_load_band_reads_the_line_and_protects_every_line_of_its_window(
    tmp_path,
):
    cfg = rrl_cfg(tmp_path)
    write_pre(cfg, "p1", "C156a")
    f, y, linefree = fourier._load_band(cfg, "p1", line="C156a")
    for ln in LINES:
        lo, hi = RRL_PROTECT[ln]
        v = C_KMS * (RF[ln] - f) / RF[ln]
        inside = (v > lo + 0.5) & (v < hi - 0.5)
        assert inside.any() and not linefree[inside].any(), ln
    # Between H (top of its range +40 on H axis) and the band edge: line-free.
    vh = C_KMS * (RF["H156a"] - f) / RF["H156a"]
    assert linefree[(vh > 45) & (vh < 300)].mean() > 0.99


def test_load_band_default_is_oh1667(tmp_path):
    cfg = make_cfg(
        tmp_path,
        windows={"IF1": {"ifnums": [1], "lines": ["OH1665", "OH1667"]}},
        restfreqs={"OH1665": 1.66540184e9, "OH1667": 1.66735903e9},
    )
    f = np.linspace(1.6750e9, 1.6600e9, 4096)
    cfg.pre_dir.mkdir(parents=True)
    pd.DataFrame(
        {"velocity_kms": f * 0, "Ta_K": np.zeros(f.size), "freq_Hz": f}
    ).to_csv(cfg.pre_dir / "p1_OH1667_II.csv", index=False)
    ff, _, linefree = fourier._load_band(cfg, "p1")
    for rf in (1.66540184e9, 1.66735903e9):
        v = C_KMS * (rf - ff) / rf
        assert not linefree[(v > -129) & (v < 24)].any()


def test_injection_test_uses_the_line_velocity_axis(tmp_path):
    cfg = rrl_cfg(tmp_path)
    write_pre(cfg, "p1", "C156a")
    frac = fourier.injection_test(
        cfg,
        "p1",
        delays_us=(0.714,),
        amp_k=0.005,
        fwhm_kms=5.0,
        v0_kms=-50.0,
        line="C156a",
    )
    assert frac == pytest.approx(1.0, abs=0.05)


def test_survey_writes_per_line_csv(tmp_path):
    cfg = rrl_cfg(tmp_path)
    write_pre(cfg, "p1", "C156a")
    df = fourier.survey(cfg, positions=["p1"], line="C156a", verbose=False)
    assert len(df) == 1
    assert (cfg.reduced_dir / "fourier_ripple_survey_C156a.csv").exists()


def test_baseline_study_line_argument_uses_protect_ranges(tmp_path):
    """A bright H line at +150 km/s on the C axis stays out of the off-line
    rms."""
    cfg = rrl_cfg(tmp_path)
    write_pre(cfg, "p1", "C156a", y_of_v=lambda v: gauss(v, 0.05, 150.0, 25.0))
    df = diagnostics.baseline_study(
        cfg,
        positions=["p1"],
        orders=[3],
        lambdas=(0.0,),
        verbose=False,
        line="C156a",
        inj_amp_k=0.005,
        inj_fwhm=5.0,
        inj_v0=-50.0,
        w_win=(-60.0, -40.0),
    )
    assert (cfg.reduced_dir / "baseline_order_study_C156a.csv").exists()
    assert df["rms_off_mK"].iloc[0] == pytest.approx(5.0, rel=0.05)
    assert df["recovery"].iloc[0] == pytest.approx(0.98, abs=0.1)
