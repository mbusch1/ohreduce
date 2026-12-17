# tests/test_flag_neg_in_protect.py
"""Deep narrow negative spikes (frequency-switched RFI fold ghosts) can land
INSIDE the protected science window -- AGBT19A_484 has 12-16 sigma negative
ghosts at -85..-110 km/s in 1612/1665/1720 (polarized, same-sign in both
satellite lines, so not sky).  The protect window must keep shielding real
emission from positive clipping, but a project with no absorption-capable
continuum can opt in to negative flagging inside the window via
``flag_neg_in_protect`` (ProjectConfig field, default False so existing
projects and the byte-identical regression gate are unchanged)."""
import numpy as np
import pytest

from ohreduce.baseline import flag_rfi_velocity


def _spectrum_with_inside_ghost():
    """2 mK noise, 20 mK real emission at 0 km/s, and a ~15 sigma, 1 km/s
    wide negative ghost at -92 km/s (inside protect -130..25).  Returns
    (v, y, ghost_mask)."""
    v = np.linspace(-260.0, 160.0, 2101)          # 0.2 km/s channels
    rng = np.random.default_rng(11)
    y = 0.002 * rng.standard_normal(v.size)
    y[(v > -5) & (v < 5)] += 0.02                  # real emission
    ghost = (v > -92.5) & (v < -91.5)              # narrow ghost inside window
    y[ghost] -= 0.030                              # ~15 sigma negative
    return v, y, ghost


def test_negative_ghost_inside_protect_not_flagged_by_default():
    """Default policy: nothing inside the window is flagged, ghosts included."""
    v, y, ghost = _spectrum_with_inside_ghost()
    mask = flag_rfi_velocity(v, y, (-130.0, 25.0))
    assert not mask[ghost].any()


def test_negative_ghost_inside_protect_flagged_when_enabled():
    """Opt-in: the ghost is flagged, positive emission still protected."""
    v, y, ghost = _spectrum_with_inside_ghost()
    mask = flag_rfi_velocity(v, y, (-130.0, 25.0), flag_neg_in_protect=True)
    assert mask[ghost].all()
    # the real (positive) emission must remain unflagged
    emission = (v > -5) & (v < 5)
    assert not mask[emission].any()


def test_finalize_threads_config_flag(tmp_path):
    """finalize reads cfg.flag_neg_in_protect and passes it to the flagger."""
    from ohreduce.config import ProjectConfig
    from ohreduce.baseline import finalize
    # Setup: a minimal valid ProjectConfig (sdfits_dir must exist).
    sdfits = tmp_path / "sdfits"; sdfits.mkdir()
    kw = dict(project="SYNTH", sdfits_dir=sdfits,
              reduced_dir=tmp_path / "Reduced",
              windows={"IF0": {"ifnums": [0], "lines": ["OH1667"]}},
              restfreqs={"OH1667": 1.66735903e9},
              protect_kms=(-130.0, 25.0), analysis_kms=(-260.0, 160.0),
              pol_name={0: "YY", 1: "XX"}, object_to_name=lambda s: s,
              positions=["A"])
    v, y, ghost = _spectrum_with_inside_ghost()

    # Flag off: ghost channels survive in the clean spectrum.
    res_off = finalize(ProjectConfig(**kw), v, y)
    assert not np.isnan(res_off["yclean"][ghost]).any()

    # Flag on: ghost channels are NaN.
    res_on = finalize(ProjectConfig(**kw, flag_neg_in_protect=True), v, y)
    assert np.isnan(res_on["yclean"][ghost]).all()
