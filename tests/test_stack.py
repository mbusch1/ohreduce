"""RRL stacking over n and its jackknifes (ohreduce.stack).

Synthetic post-baseline products: five C(n)alpha windows (AGBT20B_044 IFs),
each on its own native velocity axis (different channel widths and offsets),
with a weak common line at -2 km/s and per-n noise levels.
"""

import numpy as np
import pandas as pd
import pytest

from ohreduce import rrl, stack
from tests.test_config import make_cfg

RRL_N = {1: 161, 2: 164, 3: 158, 5: 157, 6: 156}
SIGMA = {161: 0.004, 164: 0.006, 158: 0.003, 157: 0.005, 156: 0.004}


def rrl_cfg(tmp_path, **over):
    tmp_path.mkdir(parents=True, exist_ok=True)
    windows = {
        f"IF{i}_C{n}": {
            "ifnums": [i],
            "lines": [f"H{n}a", f"He{n}a", f"C{n}a"],
            "protect_kms": {f"H{n}a": (-150.0, 40.0)},
        }
        for i, n in RRL_N.items()
    }
    kw = dict(
        windows=windows,
        restfreqs=rrl.rrl_restfreqs(RRL_N.values()),
        protect_kms=(-130.0, 25.0),
        analysis_kms=(-400.0, 400.0),
    )
    kw.update(over)
    return make_cfg(tmp_path, **kw)


def gauss(v, amp, v0, fwhm):
    s = fwhm / 2.3548
    return amp * np.exp(-0.5 * ((v - v0) / s) ** 2)


def write_post(
    cfg,
    name,
    line,
    sigma,
    amp=0.003,
    v0=-2.0,
    fwhm=5.0,
    seed=0,
    extra=None,
    pol="II",
):
    """Native post-baseline CSV (ascending velocity) for one line."""
    n = int(line[1:-1]) if line[0] == "C" else 0
    dv = 0.18 + 0.002 * (n % 10)  # per-n channel width
    v = np.arange(-400.0 + 0.07 * (n % 3), 400.0, dv)
    rng = np.random.default_rng(seed + n)
    y = rng.normal(0, sigma * np.sqrt(1.0 / dv), v.size)  # sigma at 1 km/s
    y += gauss(v, amp, v0, fwhm)
    if extra is not None:
        y += extra(v)
    cfg.post_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"velocity_kms": v, "Ta_K_basesub": y, "Ta_K_clean": y}
    ).to_csv(cfg.post_dir / f"{name}_{line}_{pol}.csv", index=False)


def make_products(cfg, name="p1", seed=0, **kw):
    for n, s in SIGMA.items():
        write_post(cfg, name, f"C{n}a", s, seed=seed, **kw)


# -- stack_rrl ---------------------------------------------------------------


def test_stack_lines_selects_element_alpha_lines_sorted_by_n(tmp_path):
    cfg = rrl_cfg(tmp_path)
    assert stack.rrl_lines(cfg, "C") == [
        "C156a",
        "C157a",
        "C158a",
        "C161a",
        "C164a",
    ]
    assert stack.rrl_lines(cfg, "H") == [
        "H156a",
        "H157a",
        "H158a",
        "H161a",
        "H164a",
    ]
    assert stack.rrl_lines(cfg, "He")[0] == "He156a"


def test_stack_recovers_line_and_inverse_variance_noise(tmp_path):
    cfg = rrl_cfg(tmp_path)
    make_products(cfg, amp=0.02)  # ~12 sigma per stacked channel
    res = stack.stack_rrl(cfg, "p1", dv_kms=1.0)
    v, y = res["v"], res["y"]
    assert np.median(np.diff(v)) == pytest.approx(1.0)
    W, err = stack.line_integral(v, y, (-12.0, 8.0), res["protect"])
    w_true = 0.02 * 5.0 / 2.3548 * np.sqrt(2 * np.pi)
    assert W == pytest.approx(w_true, abs=3.5 * err)
    assert err < 0.1 * w_true
    expect = 1.0 / np.sqrt(sum(1 / s**2 for s in SIGMA.values()))
    assert res["rms_expected"] == pytest.approx(expect, rel=0.1)
    assert res["rms"] == pytest.approx(expect, rel=0.15)
    w = {n: 1 / s**2 for n, s in SIGMA.items()}
    neff = sum(n * wi for n, wi in w.items()) / sum(w.values())
    assert res["n_eff"] == pytest.approx(neff, abs=0.3)
    t = res["table"]
    assert list(t["line"]) == ["C156a", "C157a", "C158a", "C161a", "C164a"]
    assert t.set_index("n").loc[164, "rms_K"] == pytest.approx(0.006, rel=0.15)


def test_stack_writes_csv_and_summary(tmp_path):
    cfg = rrl_cfg(tmp_path)
    make_products(cfg)
    stack.stack_rrl(cfg, "p1")
    out = cfg.reduced_dir / "rrl_stack"
    df = pd.read_csv(out / "p1_CRRL_stack_II.csv")
    assert list(df.columns) == ["velocity_kms", "Ta_K", "n_lines"]
    assert df["n_lines"].max() == 5
    summ = pd.read_csv(out / "p1_CRRL_stack_II_summary.csv")
    assert set(summ["line"]) >= {"C156a", "STACK"}


def test_stack_exclude_and_nan_channels(tmp_path):
    cfg = rrl_cfg(tmp_path)
    make_products(cfg)
    # Blank part of C158a: those stack channels then use 3 of the 4 lines left.
    f = cfg.post_dir / "p1_C158a_II.csv"
    df = pd.read_csv(f)
    df.loc[
        (df["velocity_kms"] > 100) & (df["velocity_kms"] < 120), "Ta_K_clean"
    ] = np.nan
    df.to_csv(f, index=False)
    res = stack.stack_rrl(cfg, "p1", exclude=["C164a"], save=False)
    assert "C164a" not in list(res["table"]["line"])
    nl = res["n_lines"][(res["v"] > 102) & (res["v"] < 118)]
    assert (nl == 3).all()
    assert np.isfinite(res["y"][(res["v"] > 102) & (res["v"] < 118)]).all()


def test_line_integral_and_empirical_error():
    v = np.arange(-400, 400, 1.0)
    y = np.random.default_rng(1).normal(0, 0.002, v.size) + gauss(
        v, 0.01, 0.0, 5.0
    )
    W, err = stack.line_integral(v, y, (-10.0, 10.0), protect=(-130.0, 25.0))
    w_true = 0.01 * 5.0 / 2.3548 * np.sqrt(2 * np.pi)
    assert W == pytest.approx(w_true, abs=3 * err)
    assert err == pytest.approx(0.002 * np.sqrt(21), rel=0.35)


# -- jackknifes
# ------------------------------------------------------------------


def test_jackknife_n_flags_one_rfi_line(tmp_path):
    cfg = rrl_cfg(tmp_path)
    make_products(cfg, amp=0.0)
    # Fake "line": a narrow RFI bump at -2 km/s in C161a only.
    write_post(
        cfg,
        "p1",
        "C161a",
        SIGMA[161],
        amp=0.0,
        extra=lambda v: gauss(v, 0.04, -2.0, 4.0),
    )
    tab = stack.jackknife_n(cfg, "p1", w_kms=(-8.0, 4.0), save=False)
    assert list(tab["line"]) == ["C156a", "C157a", "C158a", "C161a", "C164a"]
    flagged = tab.loc[tab["flag"], "line"].tolist()
    assert flagged == ["C161a"]
    assert tab.set_index("line").loc["C161a", "z"] > 3.5


def test_jackknife_n_real_line_passes(tmp_path):
    cfg = rrl_cfg(tmp_path)
    make_products(cfg, amp=0.01)
    tab = stack.jackknife_n(cfg, "p1", w_kms=(-8.0, 4.0), save=False)
    assert not tab["flag"].any()
    assert (tab["W_rest"] > 3 * tab["err_rest"]).all()


def test_jackknife_halves(tmp_path):
    cfg_a = rrl_cfg(tmp_path / "A", reduced_dir=tmp_path / "A" / "Reduced")
    cfg_b = rrl_cfg(tmp_path / "B", reduced_dir=tmp_path / "B" / "Reduced")
    make_products(cfg_a, seed=0, amp=0.005)
    make_products(cfg_b, seed=100, amp=0.005)
    res = stack.jackknife_halves(cfg_a, cfg_b, "p1", w_kms=(-8.0, 4.0))
    assert abs(res["z"]) < 3.5
    assert res["rms_diff"] == pytest.approx(
        res["rms_a"] / np.sqrt(2), rel=0.25
    )
    # Half B gets an extra feature: the halves now disagree.
    make_products(
        cfg_b, seed=100, amp=0.005, extra=lambda v: gauss(v, 0.01, -2.0, 4.0)
    )
    res2 = stack.jackknife_halves(cfg_a, cfg_b, "p1", w_kms=(-8.0, 4.0))
    assert res2["z"] < -3.5
