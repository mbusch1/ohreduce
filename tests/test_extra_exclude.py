"""finalize(extra_exclude=...) and postbaseline_all line-derived globs.

Covers the upstream-mask plumbing: an externally supplied boolean RFI mask
must be excluded from both baseline passes and NaN-masked in the clean
spectrum; passing an all-False mask must change nothing; postbaseline_all
must process non-OH lines declared in cfg.windows; and use_csv_mask=True
must feed the prebaseline CSV's rfi_mask column through.
"""
import numpy as np
import pandas as pd

from ohreduce import products
from ohreduce.baseline import finalize
from tests.test_config import make_cfg


def _synth(cfg, spike_at=None, amp=0.5):
    """0.2 km/s spectrum over analysis_kms: offset + slope + 3 mK noise,
    with an optional 2 km/s wide box spike of ``amp`` K at ``spike_at``."""
    rng = np.random.default_rng(7)
    v = np.arange(cfg.analysis_kms[0], cfg.analysis_kms[1], 0.2)
    y = 0.05 + 1e-4 * v + rng.normal(0, 0.003, v.size)
    # Spike requested: add a 2 km/s wide box of `amp` K centred on it.
    if spike_at is not None:
        y[np.abs(v - spike_at) < 1.0] += amp
    return v, y


def test_finalize_extra_exclude_masks_and_protects_fit(tmp_path):
    """Upstream-masked channels are flagged, NaN, and kept out of the fit."""
    # Setup: a 0.5 K spike outside the protect window, masked upstream.
    cfg = make_cfg(tmp_path)
    spike_v = cfg.analysis_kms[1] - 30.0     # outside protect window
    v, y = _synth(cfg, spike_at=spike_v, amp=0.5)
    extra = np.abs(v - spike_v) < 1.5

    # Action.
    res = finalize(cfg, v, y, extra_exclude=extra)
    # Assert: the spike channels are in the final mask and NaN.
    sel = np.abs(res["v"] - spike_v) < 1.4
    assert res["mask"][sel].all()
    assert np.isnan(res["yclean"][sel]).all()
    # excluding the spike from the fit must leave the far baseline flat
    far = res["v"] < cfg.protect_kms[0] - 20
    assert np.nanstd(res["ysub"][far]) < 0.01


def test_finalize_extra_exclude_default_unchanged(tmp_path):
    """extra_exclude=None and an all-False mask give identical results."""
    cfg = make_cfg(tmp_path)
    v, y = _synth(cfg)
    a = finalize(cfg, v, y)
    b = finalize(cfg, v, y, extra_exclude=np.zeros(v.size, bool))
    assert np.array_equal(a["ysub"], b["ysub"], equal_nan=True)
    assert np.array_equal(a["mask"], b["mask"])


def test_postbaseline_all_processes_non_oh_lines(tmp_path):
    """An HI window is processed (the old *_OH*_* glob skipped it)."""
    # Setup: an HI-only project with one prebaseline CSV.
    cfg = make_cfg(tmp_path,
                   windows={"IF0_HI": {"ifnums": [0], "lines": ["HI"]}},
                   restfreqs={"HI": 1.42040575e9})
    cfg.pre_dir.mkdir(parents=True)
    v, y = _synth(cfg)
    pd.DataFrame({"velocity_kms": v, "Ta_K": y,
                  "rfi_mask": np.zeros(v.size, int)}).to_csv(
        cfg.pre_dir / "p1_HI_II.csv", index=False)

    # Action + assert: both products and a QA row for line HI exist.
    products.postbaseline_all(cfg, verbose=False)
    assert (cfg.post_dir / "p1_HI_II.csv").exists()
    assert (cfg.post_dir / "p1_HI_II_1kms.csv").exists()
    qa = pd.read_csv(cfg.post_dir / "postbaseline_qa.csv")
    assert list(qa.line) == ["HI"]


def test_postbaseline_all_use_csv_mask(tmp_path):
    """use_csv_mask=True carries the CSV rfi_mask into the postbaseline."""
    # Setup: a spike whose channels are pre-flagged in the CSV column.
    cfg = make_cfg(tmp_path)
    cfg.pre_dir.mkdir(parents=True)
    spike_v = cfg.analysis_kms[1] - 30.0
    v, y = _synth(cfg, spike_at=spike_v, amp=0.5)
    mask = (np.abs(v - spike_v) < 1.5).astype(int)
    pd.DataFrame({"velocity_kms": v, "Ta_K": y,
                  "rfi_mask": mask}).to_csv(
        cfg.pre_dir / "p1_OH1667_II.csv", index=False)

    # Action.
    products.postbaseline_all(cfg, verbose=False, use_csv_mask=True)
    # Assert: flagged and NaN in the written product.
    out = pd.read_csv(cfg.post_dir / "p1_OH1667_II.csv")
    sel = np.abs(out.velocity_kms - spike_v) < 1.4
    assert out.rfi_mask[sel].astype(bool).all()
    assert out.Ta_K_clean[sel].isna().all()
