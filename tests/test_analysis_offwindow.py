# tests/test_analysis_offwindow.py
"""The analysis modules' off-line (emission-free) rms regions must derive
from cfg.protect_kms, not from AGBT19A_484-specific hardcoded velocities.

For AGBT19A_484 (protect_kms = (-130, 25)) the derived region reproduces the
historical hardcode exactly: (-160, 50) = protect padded by (-30, +25); the
smoke tests in test_analysis_smoke.py pin that.  Here a synthetic project
with a very different protect window checks the region actually follows the
config.
"""
import numpy as np
import pandas as pd
import pytest


def make_cfg(tmp_path, protect_kms):
    """Minimal one-position ProjectConfig with the given protect window.

    Only ``protect_kms`` varies between tests; the rest is the smallest
    valid config (one IF, OH1667 only, analysis window -260..160 km/s).
    """
    from ohreduce.config import ProjectConfig
    sdfits = tmp_path / "sdfits"
    sdfits.mkdir(exist_ok=True)
    return ProjectConfig(
        project="SYNTH",
        sdfits_dir=sdfits,
        reduced_dir=tmp_path / "Reduced",
        windows={"IF0": {"ifnums": [0], "lines": ["OH1667"]}},
        restfreqs={"OH1667": 1.66735903e9},
        protect_kms=protect_kms,
        analysis_kms=(-260.0, 160.0),
        pol_name={0: "YY", 1: "XX"},
        object_to_name=lambda s: s,
        positions=["A"],
    )


def test_default_off_kms_derives_from_protect(tmp_path):
    """default_off_kms = protect_kms padded by (-30, +25) km/s."""
    from ohreduce.analysis import default_off_kms
    cfg = make_cfg(tmp_path, (-130.0, 25.0))
    assert default_off_kms(cfg) == (-160.0, 50.0)   # the historical hardcode
    cfg2 = make_cfg(tmp_path, (-50.0, 60.0))
    assert default_off_kms(cfg2) == (-80.0, 85.0)


def _synthetic_spectrum():
    """v grid -200..150; bounded pseudo-noise; strong 'RFI/line' structure
    in (50, 125] -- inside a (-130, 100) protect window, but inside the old
    hardcoded off region (v > 50)."""
    v = np.arange(-200.0, 151.0, 1.0)
    y = 0.01 * np.sin(np.arange(v.size))
    return v, y


def test_terminal_off_window_follows_protect(tmp_path, monkeypatch):
    """terminal_velocities' rms excludes signal inside a wide protect window.

    With protect (-130, 100) a strong alternating +/-10 K pattern at
    50 < v <= 125 is protected; if the rms used the old (-160, 50)
    region it would be ~10 K and the 0.5 K OH line would be missed.
    """
    from ohreduce import products
    from ohreduce.analysis.terminal import terminal_velocities

    # Setup: synthetic OH spectrum with a 0.5 K line at -25..-15 km/s and
    # the protected structure; read_post is monkeypatched to return it.
    cfg = make_cfg(tmp_path, (-130.0, 100.0))
    v, y = _synthetic_spectrum()
    y[(v >= -25.0) & (v <= -15.0)] = 0.5                    # the OH line
    c = (v > 50.0) & (v <= 125.0)                            # protected signal
    y[c] = 10.0 * (-1.0) ** np.arange(c.sum())
    monkeypatch.setattr(products, "read_post",
                        lambda *a, **k: (v, y))

    # HI: 5 K plateau from -35 to -10 km/s, so its terminal is -35.
    hi = pd.DataFrame({"v_lsr_kms": v,
                       "Tb_K": np.where((v >= -35.0) & (v <= -10.0), 5.0, 0.0)})
    # Action: no smoothing, so the line edge is exactly -25 km/s.
    v_oh, v_hi = terminal_velocities(cfg, "A", lambda name: hi, oh_smooth=1)

    # off-window rms must exclude the protected (50, 125] signal, so the
    # 0.5 K line at -25 km/s is a clean >3 sigma detection
    assert v_oh == pytest.approx(-25.0)
    assert v_hi == pytest.approx(-35.0)


def test_scaleheight_off_window_follows_protect(tmp_path, monkeypatch):
    """scaleheight.integrals' rms ignores signal in the protect window."""
    from ohreduce import products
    from ohreduce.analysis import scaleheight

    # Setup: zero spectrum except a 10 K block at 50 < v <= 125, which is
    # inside protect (-130, 100) + pad, i.e. NOT in the off region.
    cfg = make_cfg(tmp_path, (-130.0, 100.0))
    v = np.arange(-200.0, 151.0, 1.0)
    y = np.zeros_like(v)
    y[(v > 50.0) & (v <= 125.0)] = 10.0                      # protected signal
    monkeypatch.setattr(products, "read_post",
                        lambda *a, **k: (v, y))
    hi = pd.DataFrame({"v_lsr_kms": v, "Tb_K": np.zeros_like(v)})

    # Action: integrate the outer-disk window (-100, -60) km/s.
    rows = scaleheight.integrals(cfg, lambda name: hi,
                                 lambda name: (108.0, 1.0),
                                 -100.0, -60.0, ["A"])
    # every channel outside the derived off window is exactly zero, so the
    # rms (and hence eW) must be zero; the old (-160, 50) hardcode would put
    # the protected 10 K signal in the rms and give eW ~ 95
    assert rows[0]["eW"] == 0.0
    assert rows[0]["W"] == 0.0


def test_load_oh_window_defaults_to_protect(tmp_path, monkeypatch):
    """load_oh crops to cfg.protect_kms when no window is given."""
    from ohreduce import products
    from ohreduce.analysis.decompose import load_oh

    # Setup: protect (-50, 60) and a finite synthetic 1 km/s spectrum.
    cfg = make_cfg(tmp_path, (-50.0, 60.0))
    v = np.arange(-200.0, 151.0, 1.0)
    monkeypatch.setattr(products, "read_post",
                        lambda *a, **k: (v, 0.001 * np.cos(v)))

    # Action / assert: window edges equal protect; noise is finite.
    vv, tt, noise = load_oh(cfg, "A")
    assert vv.min() == -50.0
    assert vv.max() == 60.0
    assert np.isfinite(noise) and noise >= 0.0
