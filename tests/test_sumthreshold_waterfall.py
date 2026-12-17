"""Stage 2s (SumThreshold) and the waterfall plot helpers."""

import numpy as np
import pytest

from ohreduce.staged_flagging import (
    _window_hits,
    sumthreshold_mask,
    waterfall_channel_mask,
)
from ohreduce import waterfall


def test_window_hits_covers_the_whole_window():
    v = np.zeros((1, 20))
    v[0, 5:9] = 3.0  # mean 3 over 4 samples
    h = _window_hits(v, 4, 2.5, axis=1)
    assert h[0, 5:9].all() and not h[0, :5].any() and not h[0, 9:].any()
    h2 = _window_hits(v.T, 4, 2.5, axis=0)  # same along time
    assert (h2.T == h).all()


def test_null_flags_nothing():
    rng = np.random.default_rng(0)
    wf = rng.normal(0, 1, (60, 4096))
    assert sumthreshold_mask(wf).sum() == 0


def test_extended_burst_below_stage2_is_found():
    rng = np.random.default_rng(1)
    wf = rng.normal(0, 1, (60, 4096))
    wf[20:24, 1000:1030] += 1.5  # 4 dumps x 30 channels at 1.5 sigma
    m = sumthreshold_mask(wf)
    assert waterfall_channel_mask(wf)[20:24, 1000:1030].sum() == 0
    assert m[20:24, 1000:1030].mean() > 0.8
    assert m.sum() - m[20:24, 1000:1030].sum() < 30


def test_steady_feature_and_edges_are_ignored():
    rng = np.random.default_rng(2)
    wf = rng.normal(0, 1, (60, 4096))
    wf[:, 2000:2040] += 3.0  # steady in time: a line or carrier
    wf[10:14, 10:60] += 2.0  # inside the 6% band edge
    m = sumthreshold_mask(wf)
    assert m[:, 2000:2040].sum() == 0
    assert m[:, : int(0.06 * 4096)].sum() == 0


def test_prior_is_kept_and_few_dumps_flag_nothing():
    rng = np.random.default_rng(3)
    wf = rng.normal(0, 1, (60, 1024))
    prior = np.zeros(wf.shape, bool)
    prior[5, 500] = True
    assert sumthreshold_mask(wf, prior=prior)[5, 500]
    assert sumthreshold_mask(wf[:3]).sum() == 0


def _fake_capture():
    rng = np.random.default_rng(4)
    nch = 300
    f = 1.667e9 - 1000.0 * np.arange(nch)
    scans = []
    for k in range(2):
        wf = rng.normal(0, 1, (8, nch)).astype(np.float32)
        s1 = np.zeros(8, bool)
        s1[3] = k == 0
        s2 = np.zeros((8, nch), bool)
        s2[1, 100] = True
        st = np.zeros((8, nch), bool)
        st[2, 150:160] = True
        scans.append(
            dict(
                scan=10 + k,
                wf=wf,
                stage1=s1,
                stage2=s2,
                sumthreshold=st,
                moments=None,
                stage6=None,
                dropped=(k == 1),
            )
        )
    union = np.zeros(nch, bool)
    union[200:205] = True
    pre = np.zeros(nch, bool)
    pre[204] = True
    return dict(
        scans={0: scans},
        f_topo=f,
        union=union,
        prefold=pre,
        protect=np.zeros(nch, bool),
        average_flagged={0: np.zeros(nch)},
        session="s01",
        name="X",
        ifnum=1,
    )


def test_stage_masks_are_cumulative():
    cap = _fake_capture()
    m = waterfall.stage_masks(cap, 0)
    keys = [k for k, _, _ in waterfall.STAGES]
    for a, b in zip(keys, keys[1:]):
        assert (m[b] >= m[a]).all()  # never un-masks
    assert m["stage1"][3].all() and not m["raw"][3].any()
    assert m["stage2"][1, 100] and m["sumthreshold"][2, 150]
    assert m["dropped"][8:].all()  # second scan dropped
    assert m["channels"][:, 200:204].all()
    keep = [0, 1, 2, 4, 5, 6, 7]  # dump 3 is a stage-1 bad dump
    assert not m["channels"][keep, 204].any()  # prefold refill stays un-masked


def test_plots_render(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    cap = _fake_capture()
    fig = waterfall.plot_stages(cap, pol=0, save=tmp_path / "a.png")
    assert (tmp_path / "a.png").exists() and len(fig.axes) >= 4
    fig2 = waterfall.plot_options(
        {"a": cap, "b": cap}, pol=0, frange_mhz=(1666.8, 1667.0)
    )
    assert len(fig2.axes) == 3
