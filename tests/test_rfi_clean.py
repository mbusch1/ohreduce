"""Unit tests for ohreduce.flagging (port of the GBTIDL sumthreshold.pro +
kurtclean.pro)."""

import warnings

import numpy as np
import pytest

from ohreduce.flagging import kurtosis, rfi_clean, sumthreshold


def _bandpass(nchan, rng):
    x = np.linspace(-1, 1, nchan)
    return 1e6 * (1 + 0.2 * x - 0.3 * x**2 + 0.02 * np.sin(40 * x))


def _scan(nint=16, nchan=2048, seed=1, noise=0.02):
    """Raw FSW-like records: 4 states per integration, counts ~
    bandpass*(1+noise)."""
    rng = np.random.default_rng(seed)
    bp = _bandpass(nchan, rng)
    rows, intnum, sig, cal = [], [], [], []
    for t in range(nint):
        g = 1 + 0.01 * rng.standard_normal()
        for s in (True, False):
            for c in (True, False):
                y = (
                    bp
                    * g
                    * (1.1 if c else 1.0)
                    * (1 + noise * rng.standard_normal(nchan))
                )
                rows.append(y)
                intnum.append(t)
                sig.append(s)
                cal.append(c)
    return (
        np.array(rows),
        np.array(intnum),
        np.array(sig),
        np.array(cal),
        np.ones(len(rows)),
    )


# ------------------------------------------------------------ kurtosis


def test_running_kurtosis_matches_direct_and_is_sign_symmetric():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    x[250] += 12.0
    k = kurtosis.running_kurtosis(x, 20)
    # direct computation at a few centres (IDL KURTOSIS: excess, sample
    # variance)
    for i in (100, 250, 260, 400):
        w = x[i - 20 : i + 21]
        d = w - w.mean()
        direct = np.mean(d**4) / np.var(w, ddof=1) ** 2 - 3
        assert k[i] == pytest.approx(direct, rel=1e-9, abs=1e-9)
    # a dip scores exactly like a peak of the same size
    y = x.copy()
    y[250] -= 24.0
    assert np.allclose(kurtosis.running_kurtosis(-x, 20), k)
    assert kurtosis.running_kurtosis(y, 20)[250] > 2.25
    assert np.all(k[:20] == 0) and np.all(k[-20:] == 0)


def test_kurtosis_replaces_positive_and_negative_birdies_respects_protect():
    rng = np.random.default_rng(3)
    c = 100 + rng.standard_normal(4000)
    c[1000:1002] += 30  # birdie
    c[2500] -= 30  # negative spike
    c[3300:3302] += 30  # birdie inside a protected range
    protect = np.zeros(c.size, bool)
    protect[3250:3350] = True
    bad = kurtosis.kurtosis_bad(
        c, protect, kwidth=50, klimit=2.25, kmax=None, tight=5
    )
    assert bad[1000] and bad[1001] and bad[2500]
    assert not bad[3250:3350].any()
    # tight: only the spike (+-1 channel) is replaced, not the 101-channel
    # window
    assert bad.sum() < 12
    # kmax: protection is overridden for very high kurtosis
    bad2 = kurtosis.kurtosis_bad(c, protect, kmax=15.0, tight=5)
    assert bad2[3300]


def test_kurtosis_leaves_a_broad_line_alone_when_protected():
    x = np.arange(4000.0)
    c = (
        100
        + np.random.default_rng(4).standard_normal(4000) * 0.1
        + 5 * np.exp(-0.5 * ((x - 2000) / 8) ** 2)
    )
    protect = (x > 1900) & (x < 2100)
    assert not kurtosis.kurtosis_bad(c, protect, kmax=None).any()
    # Kurtosis peaks (~15 here) when the line sits at the WINDOW EDGE, where
    # the data are baseline; tight=5 then rejects those channels, so even
    # kmax=15 replaces nothing in the protected range, and a 50-sigma line of
    # sigma 8 channels survives unprotected.
    assert kurtosis.running_kurtosis(c, 50).max() > 14
    assert not kurtosis.kurtosis_bad(c, protect, kmax=15.0).any()
    assert not kurtosis.kurtosis_bad(c, None).any()


# ------------------------------------------------------------ SumThreshold


def test_st_pass_flags_spike_and_weak_broad_burst():
    rng = np.random.default_rng(5)
    r = rng.standard_normal((32, 1024))
    r[5, 100] = 10  # single strong spike (M = 1)
    r[20, 500:540] += 1.8  # weak but broad (below 6 sigma per cell)
    m = sumthreshold.st_pass(r, np.zeros(r.shape, bool), 6.0, 64, 1.5, axis=1)
    assert m[5, 100]
    assert m[20, 505:535].mean() > 0.9
    assert m.mean() < 0.01


def test_clean_block_interpolates_burst_in_every_state():
    data, intnum, sig, cal, expo = _scan()
    clean = data.copy()
    hit = intnum == 7
    data[hit, 800:830] *= 1.2  # 10 sigma per cell, one integration, all states
    out = rfi_clean.clean_block(
        data,
        intnum,
        sig,
        cal,
        expo,
        sumthreshold=sumthreshold.ST_DEFAULTS,
        kurtosis=None,
    )
    assert out["st"][hit][:, 805:825].all()
    assert out["st"][~hit].mean() < 0.01  # null false-flag rate ~0.1-0.5%
    # interpolated values are back near the clean bandpass
    assert (
        np.abs(data[hit, 805:825] / clean[hit, 805:825] - 1).mean() < 0.05
    )  # clean has 2% noise


def test_clean_block_kurtosis_removes_steady_birdie_both_phases():
    data, intnum, sig, cal, expo = _scan(seed=2)
    data[:, 1500] *= 1.4  # steady birdie, every record (20 sigma)
    out = rfi_clean.clean_block(
        data,
        intnum,
        sig,
        cal,
        expo,
        sumthreshold=None,
        kurtosis=kurtosis.KURT_DEFAULTS,
    )
    assert out["kurt"][:, 1500].all()
    assert out["kurt"].mean() < 0.01


def test_clean_block_protect_by_frequency():
    data, intnum, sig, cal, expo = _scan(seed=6)
    data[:, 1500] *= 1.4
    nchan = data.shape[1]
    f = 1.665e9 + 1e3 * np.arange(nchan)[None, :].repeat(len(data), 0)
    prot = [(f[0, 1450], f[0, 1550])]
    out = rfi_clean.clean_block(
        data,
        intnum,
        sig,
        cal,
        expo,
        freq_hz=f,
        protect_hz=prot,
        sumthreshold=None,
        kurtosis={**kurtosis.KURT_DEFAULTS, "kmax": None},
    )
    assert not out["kurt"][:, 1450:1551].any()


def test_protect_topo_ranges_hz():
    ((lo, hi),) = rfi_clean.protect_topo_ranges_hz(
        [1.667359e9], [(-300, -60)], okpad=40
    )
    assert lo == pytest.approx(1.667359e9 * (1 - -20 / rfi_clean.C_KMS))
    assert hi == pytest.approx(1.667359e9 * (1 + 340 / rfi_clean.C_KMS))


def test_interp_bad_keeps_nan_and_clamps_ends():
    y = np.array([1.0, 2, 3, np.nan, 5, 6])
    bad = np.array([True, False, True, True, False, True])
    rfi_clean.interp_bad(y, bad)
    assert (
        y[0] == 2
        and y[2] == pytest.approx(3.0)
        and np.isnan(y[3])
        and y[5] == 5
    )


def test_merged_params():
    p = rfi_clean.merged_params(
        {"kurtosis": None, "sumthreshold": {"sigma": 5}}
    )
    assert p["kurtosis"] is None and p["sumthreshold"]["sigma"] == 5
    assert p["sumthreshold"]["bgwidth"] == 128 and p["tsys_max"] == 30.0
    with pytest.raises(ValueError):
        rfi_clean.merged_params({"sumthreshold": {"sigmaa": 5}})


def test_running_kurtosis_is_exact_on_raw_count_scale():
    """running_kurtosis matches the directly computed value on a raw-count
    bandpass, including at the band edges."""
    rng = np.random.default_rng(9)
    x = np.linspace(0, 1, 16384)
    bp = (
        7e8 * (1 - np.exp(-x / 0.003)) * (1 - np.exp(-(1 - x) / 0.003)) + 2.5e6
    )
    c = bp * (
        1 + 3e-5 * rng.standard_normal(x.size)
    )  # as AGBT25A_129 raw dumps
    k = kurtosis.running_kurtosis(c, 50)
    for i in (60, 200, 8000, 16200, 16320):
        w = c[i - 50 : i + 51]
        d = w - w.mean()
        assert k[i] == pytest.approx(
            np.mean(d**4) / np.var(w, ddof=1) ** 2 - 3, abs=1e-6
        )


# ------------------------------------------------- speed-ups: same results


def _st_background_reference(r, mask, bw):
    """The original per-integration, per-block loop (port of st_background)."""
    nt, nc = r.shape
    bg = np.zeros_like(r)
    nb = nc // bw
    if nb < 2:
        return bg
    i0 = np.arange(nb) * bw
    i1 = np.where(np.arange(nb) == nb - 1, nc - 1, i0 + bw - 1)
    xc = 0.5 * (i0 + i1)
    x = np.arange(nc, dtype=float)
    ok = (~mask) & np.isfinite(r)
    for t in range(nt):
        yc = np.full(nb, np.nan)
        for b in range(nb):
            w = ok[t, i0[b] : i1[b] + 1]
            if w.sum() >= bw // 2:
                yc[b] = np.median(r[t, i0[b] : i1[b] + 1][w])
        g = np.isfinite(yc)
        if g.sum() >= 2:
            bg[t] = sumthreshold._interpol_extrap(xc[g], yc[g], x)
        elif g.sum() == 1:
            bg[t] = yc[g][0]
    return bg


@pytest.mark.parametrize("nc,bw", [(2048, 128), (2100, 128), (1000, 64)])
def test_st_background_vectorised_matches_loop(nc, bw):
    rng = np.random.default_rng(nc)
    r = rng.standard_normal((9, nc)) + np.linspace(0, 3, nc)
    mask = rng.random(r.shape) < 0.05
    mask[2, :bw] = True  # a block with too few good channels
    mask[4] = True  # an integration with nothing good
    r[3, 10:20] = np.nan
    assert np.allclose(
        sumthreshold.st_background(r, mask, bw),
        _st_background_reference(r, mask, bw),
        equal_nan=True,
    )


def test_running_kurtosis_compiled_matches_numpy():
    rng = np.random.default_rng(11)
    x = 1e6 + rng.standard_normal(5000) * 30
    x[[100, 2000, 2001]] += 2000
    x[3000] = np.nan
    x[4000:4101] = 5.0  # flat stretch
    a = kurtosis.running_kurtosis(x, 50)
    b = kurtosis._running_kurtosis_np(x, 50)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
    assert np.all(a[2950:3051] == 0)  # windows holding the NaN


def test_nanmedian_matches_numpy():
    rng = np.random.default_rng(12)
    a = rng.standard_normal((7, 300))
    a[rng.random(a.shape) < 0.2] = np.nan
    a[3] = np.nan
    for ax in (0, 1):
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = np.nanmedian(a, axis=ax)
        assert np.allclose(sumthreshold._nanmedian(a, ax), ref, equal_nan=True)


def test_reduce_sessions_parallel_reports_failures(monkeypatch, tmp_path):
    from ohreduce import calibrate

    def fake(cfg, path, overwrite=False, verbose=True):
        if "bad" in str(path):
            raise RuntimeError("boom")
        (tmp_path / (cfg.object_to_name(path.name) + ".done")).write_text("x")

    class Cfg:  # a lambda: not picklable
        object_to_name = staticmethod(lambda s: "N" + s)

    monkeypatch.setattr(calibrate, "reduce_session", fake)
    dirs = [tmp_path / "a", tmp_path / "bad", tmp_path / "c"]
    out = calibrate.reduce_sessions(Cfg(), dirs, workers=2)
    assert out[str(dirs[0])] is None and out[str(dirs[2])] is None
    assert "boom" in out[str(dirs[1])]
    assert sorted(p.name for p in tmp_path.glob("*.done")) == [
        "Na.done",
        "Nc.done",
    ]


# ------------------------------------------------- session-level kurtosis


class _FakeHDU:
    def __init__(self, cols):
        self.data = cols


class _FakeFile:
    def __init__(self, hdu):
        self._bintable = [hdu]


class _FakeSDF:
    """Minimal stand-in for dysh GBTFITSLoad: _index +
    _sdf[fi]._bintable[bt].data."""

    def __init__(self, index, cols):
        self._index = index
        self._sdf = [_FakeFile(_FakeHDU(cols))]


def _fake_session(
    carrier_hz=None, amp_sigma=1.5, nscan=6, nint=40, nchan=2048, seed=0
):
    import pandas as pd

    rng = np.random.default_rng(seed)
    cdelt, crpix, noise = -1000.0, nchan // 2 + 1, 0.02
    x = np.linspace(-1, 1, nchan)
    bp = 1e8 * (1 + 0.2 * x - 0.3 * x**2)
    rows, idx = [], []
    for sc in range(nscan):
        drift = sc * 1300.0  # Doppler tracking: ~1.3 channels per scan
        for t in range(nint):
            for sig, f0 in ((True, 1.666e9), (False, 1.670e9)):  # 4 MHz throw
                for cal in (True, False):
                    crval = f0 + drift
                    f = crval + (np.arange(nchan) + 1 - crpix) * cdelt
                    y = (
                        bp
                        * (1.1 if cal else 1.0)
                        * (1 + noise * rng.standard_normal(nchan))
                    )
                    if carrier_hz is not None:
                        y += (
                            amp_sigma
                            * noise
                            * 1e8
                            * np.exp(-0.5 * ((f - carrier_hz) / 300.0) ** 2)
                        )
                    idx.append(
                        dict(
                            SCAN=sc,
                            IFNUM=0,
                            PLNUM=0,
                            FDNUM=0,
                            FITSINDEX=0,
                            BINTABLE=0,
                            ROW=len(rows),
                            INTNUM=t,
                            SIG="T" if sig else "F",
                            CAL="T" if cal else "F",
                            EXPOSURE=1.0,
                            crval=crval,
                        )
                    )
                    rows.append(y)
    index = pd.DataFrame(idx)
    cols = {
        "DATA": np.array(rows),
        "CRVAL1": index.crval.to_numpy(),
        "CDELT1": np.full(len(rows), cdelt),
        "CRPIX1": np.full(len(rows), float(crpix)),
    }
    return _FakeSDF(index, cols), cols


def test_session_kurtosis_finds_weak_steady_carrier_in_both_phases():
    fc = 1.6665e9
    sdf, cols = _fake_session(carrier_hz=fc)
    before = cols["DATA"].copy()
    # invisible to the per-dump test
    ch0 = np.rint(
        (fc - cols["CRVAL1"]) / cols["CDELT1"] + cols["CRPIX1"] - 1
    ).astype(int)
    rfi_clean.clean_scans_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        {"sumthreshold": None, "session_kurtosis": None},
    )
    r0 = np.flatnonzero((ch0 >= 0) & (ch0 < before.shape[1]))
    hit = cols["DATA"][r0, ch0[r0]] != before[r0, ch0[r0]]
    assert hit.mean() < 0.05  # per dump: essentially never seen
    cols["DATA"][:] = before  # start the session test from raw
    so = rfi_clean.session_kurtosis_inplace(
        sdf, range(6), 0, 0, 0, rfi_clean.SESSION_KURT_DEFAULTS
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert bad_hz.size > 0 and np.all(np.abs(bad_hz - fc) < 3e3)
    # changed in every record, at the carrier's channel on that record's own
    # axis
    ch = np.rint(
        (fc - cols["CRVAL1"]) / cols["CDELT1"] + cols["CRPIX1"] - 1
    ).astype(int)
    rows = np.arange(len(ch))
    inband = (ch >= 0) & (ch < before.shape[1])
    assert np.all(
        cols["DATA"][rows[inband], ch[inband]]
        != before[rows[inband], ch[inband]]
    )
    # nothing far from the carrier changed
    far = np.ones(before.shape, bool)
    for r in rows[inband]:
        far[r, max(ch[r] - 8, 0) : ch[r] + 9] = False
    assert np.array_equal(cols["DATA"][far], before[far])
    assert n_rep.sum() == (cols["DATA"] != before).sum()


def test_session_kurtosis_clean_data_and_protect():
    sdf, cols = _fake_session(carrier_hz=None, seed=3)
    so = rfi_clean.session_kurtosis_inplace(
        sdf, range(6), 0, 0, 0, rfi_clean.SESSION_KURT_DEFAULTS
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert bad_hz.size <= 4  # null: at most a stray channel
    fc = 1.6665e9
    sdf, cols = _fake_session(carrier_hz=fc, seed=4)
    prot = [(fc - 50e3, fc + 50e3)]
    # narrow=None: protection blocks everything inside the range
    so = rfi_clean.session_kurtosis_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        {**rfi_clean.SESSION_KURT_DEFAULTS, "kmax": None, "narrow": None},
        protect_hz=prot,
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert not np.any(np.abs(bad_hz - fc) < 50e3)
    # default narrow=5: a 1-channel carrier inside the range is still removed
    sdf, cols = _fake_session(carrier_hz=fc, seed=4)
    so = rfi_clean.session_kurtosis_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        {**rfi_clean.SESSION_KURT_DEFAULTS, "kmax": None},
        protect_hz=prot,
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert np.any(np.abs(bad_hz - fc) < 3e3)


def test_kurtosis_narrow_replaces_carriers_but_not_lines_in_protect():
    rng = np.random.default_rng(21)
    x = np.arange(4000.0)
    c = 100 + 0.1 * rng.standard_normal(4000)
    c += 3.0 * np.exp(-0.5 * ((x - 2000) / 10) ** 2)  # broad line, 30 sigma
    c[2100] += 3.0  # 1-channel carrier, 30 sigma
    protect = (x > 1850) & (x < 2150)
    plain = kurtosis.kurtosis_bad(c, protect, kmax=None)
    assert not plain[protect].any()
    nar = kurtosis.kurtosis_bad(c, protect, kmax=None, narrow=5)
    assert nar[2100] and nar[protect].sum() <= 5
    assert not nar[1960:2040].any()  # the line is untouched


def test_wide_clusters():
    hits = np.zeros(400, bool)
    hits[[100, 101, 102, 110, 111, 120, 121, 122]] = True  # comb, gaps <= 12
    hits[[300, 301]] = True  # lone carrier
    hits[[30, 31, 40, 41, 50]] = True  # comb outside protect
    protect = np.zeros(400, bool)
    protect[90:350] = True
    assert rfi_clean.wide_clusters(hits, protect, max_gap=12, wide=12) == [
        (100, 122)
    ]
    assert rfi_clean.wide_clusters(hits, protect, wide=None) == []
    assert rfi_clean.wide_clusters(hits, None) == []


def test_session_kurtosis_returns_in_window_comb_for_masking():
    import pandas as pd

    fc = [1.6665e9 + k * 4e3 for k in range(8)]  # 8 carriers, 4 channels apart
    sdf, cols = _fake_session(carrier_hz=None, seed=7)
    nchan = cols["DATA"].shape[1]
    f = (
        cols["CRVAL1"][:, None]
        + (np.arange(nchan)[None, :] + 1 - cols["CRPIX1"][:, None])
        * cols["CDELT1"][:, None]
    )
    for c in fc:
        cols["DATA"] += (
            0.02 * 1e8 * 1.5 * np.exp(-0.5 * ((f - c) / 300.0) ** 2)
        )
    prot = [(1.6664e9, 1.6667e9)]
    so = rfi_clean.session_kurtosis_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        rfi_clean.SESSION_KURT_DEFAULTS,
        protect_hz=prot,
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert len(wide) == 1
    lo, hi = wide[0]
    assert lo <= min(fc) and hi >= max(fc) and hi - lo < 60e3
    # with wide=None nothing is returned for masking
    sdf, cols = _fake_session(carrier_hz=None, seed=7)
    so = rfi_clean.session_kurtosis_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        {**rfi_clean.SESSION_KURT_DEFAULTS, "wide": None},
        protect_hz=prot,
    )
    bad_hz, n_rep, wide = so["bad_hz"], so["n_rep"], so["wide_hz"]
    assert wide == []


# ------------------------------------------------- cross-session catalogue


def test_build_carrier_catalogue_keeps_topocentric_rejects_source_fixed(
    tmp_path,
):
    import pandas as pd
    from types import SimpleNamespace

    cache = tmp_path / "cache"
    cache.mkdir()
    rest = 1.667359e9
    rows = {}
    for sess, vf in (("s01", -10.0), ("s02", 5.0), ("s03", 20.0)):
        r = [
            dict(
                session=sess,
                name="P",
                ifnum=1,
                plnum=0,
                f_hz=1.6681950e9 + d,
                vframe_kms=vf,
            )
            for d in (-300.0, 0.0, 400.0)
        ]  # carrier, jitter < tol
        # a line fixed in the source frame: topocentric frequency moves with
        # VFRAME
        r.append(
            dict(
                session=sess,
                name="P",
                ifnum=1,
                plnum=0,
                f_hz=1.6670e9 * (1 + vf / 299792.458),
                vframe_kms=vf,
            )
        )
        rows[sess] = r
    # two sessions at the same epoch see a line at the same frequency
    for sess in ("s04", "s05"):
        rows[sess] = [
            dict(
                session=sess,
                name="P",
                ifnum=1,
                plnum=0,
                f_hz=1.6660e9,
                vframe_kms=3.0,
            )
        ]
    for sess, r in rows.items():
        pd.DataFrame(r).to_csv(cache / f"{sess}_carrier_hits.csv", index=False)
    cfg = SimpleNamespace(cache_dir=cache, reduced_dir=tmp_path)
    cat = rfi_clean.build_carrier_catalogue(cfg, bin_hz=1.0e3)
    assert 1 <= len(cat) <= 3  # one carrier, <= 3 channels
    assert np.all(np.abs(cat.center_hz - 1.6681950e9) < 1.0e3)
    assert np.all(cat.halfwidth_hz == 500.0) and cat.n_sessions.max() == 3
    assert (tmp_path / "simple_carrier_catalogue.csv").exists()
    # without bin_hz the hit files must carry the channel width
    with pytest.raises(ValueError):
        rfi_clean.build_carrier_catalogue(cfg, write=False)


def test_session_kurtosis_catalogue_removes_carrier_too_weak_for_one_session():
    fc = 1.6665e9
    sdf, cols = _fake_session(
        carrier_hz=fc, amp_sigma=0.12, seed=8
    )  # ~3.5 sigma in the average
    before = cols["DATA"].copy()
    so = rfi_clean.session_kurtosis_inplace(
        sdf, range(6), 0, 0, 0, rfi_clean.SESSION_KURT_DEFAULTS
    )
    assert not np.any(np.abs(so["bad_hz"] - fc) < 3e3)  # alone: not found
    cols["DATA"][:] = before
    so = rfi_clean.session_kurtosis_inplace(
        sdf,
        range(6),
        0,
        0,
        0,
        {**rfi_clean.SESSION_KURT_DEFAULTS, "catalogue": ((fc, 1.5e3),)},
    )
    assert np.any(np.abs(so["bad_hz"] - fc) < 2e3)  # via the catalogue
    assert np.isfinite(so["vframe_kms"]) or "VFRAME" not in cols
    assert so["chan_hz"] == 1000.0


def test_join_spans():
    assert rfi_clean.join_spans([]) == []
    assert rfi_clean.join_spans([(5.0, 7.0), (1.0, 2.0)]) == [
        (1.0, 2.0),
        (5.0, 7.0),
    ]
    assert rfi_clean.join_spans([(5.0, 7.0), (1.0, 2.0)], gap_hz=3.0) == [
        (1.0, 7.0)
    ]
    assert rfi_clean.join_spans([(1.0, 4.0), (2.0, 3.0), (3.5, 6.0)]) == [
        (1.0, 6.0)
    ]


def test_reduce_todo_shares_and_joins_comb_spans_across_pols(monkeypatch):
    """AGBT25A_129 s16 M31-16: XX found the comb in two pieces 40 kHz apart,
    YY only the upper one; both pols must mask one joined span."""
    from types import SimpleNamespace

    spans = {
        0: [(1668.0728e6, 1668.1062e6), (1668.1459e6, 1668.1727e6)],
        1: [(1668.1463e6, 1668.1721e6)],
    }

    def fake_clean(sdf, scans, ifnum, plnum, *a, **k):
        return [dict(scan=scans[0], n_rows=1, plnum=plnum)], None

    def fake_sk(sdf, scans, ifnum, plnum, *a, **k):
        return dict(
            bad_hz=np.array([]),
            n_rep=None,
            wide_hz=list(spans[plnum]),
            free_hz=np.array([]),
            vframe_kms=0.0,
            chan_hz=1030.0,
        )

    class _SB(list):
        def timeaverage(self, **k):
            raise RuntimeError("stop before writing")

    sdf = SimpleNamespace(
        getfs=lambda **k: _SB([SimpleNamespace(scan=6, tsys=np.array([17.0]))])
    )
    monkeypatch.setattr(rfi_clean, "clean_scans_inplace", fake_clean)
    monkeypatch.setattr(rfi_clean, "session_kurtosis_inplace", fake_sk)
    cfg = SimpleNamespace(
        rfi_clean={},
        line_protect_list=lambda w: ([], []),
        window_of=lambda i: "W",
        cache_dir=None,
    )
    todo = [("M31-16", "M31-16", [6], 1, 0), ("M31-16", "M31-16", [6], 1, 1)]
    rows = rfi_clean.reduce_todo(cfg, sdf, "s16", todo, verbose=False)
    masks = {r["plnum"]: r["comb_masks_mhz"] for r in rows}
    assert masks[0] == masks[1] == "1668.0728-1668.1727"
    # with join=0 the union is kept but the 40 kHz gap stays open
    cfg.rfi_clean = {"session_kurtosis": {"join": 0}}
    rows = rfi_clean.reduce_todo(cfg, sdf, "s16", todo, verbose=False)
    assert {r["comb_masks_mhz"] for r in rows} == {
        "1668.0728-1668.1062;1668.1459-1668.1727"
    }


def test_fill_runs_linear_bridges_comb_and_keeps_broad_line():
    """A comb plateau on a broad line is replaced by the line, not a hole."""
    from types import SimpleNamespace

    x = np.arange(600.0)
    line = 5e-3 * np.exp(-0.5 * ((x - 300) / 80) ** 2)  # broad line, 5 mK
    y = line.copy()
    y[280:330] += 12e-3  # comb plateau
    mask = np.zeros(x.size, bool)
    mask[278:332] = True
    sp = SimpleNamespace(
        _data=np.ma.array(y, mask=np.zeros(x.size, bool)), mask=None
    )
    assert rfi_clean.fill_runs_linear(sp, mask) == 54
    out = np.ma.getdata(sp._data)
    assert np.all(np.isfinite(out)) and not np.ma.getmaskarray(sp._data).any()
    # a chord under the curvature: < 0.5 mK per channel, < 2% of the line's
    # integral
    assert np.max(np.abs(out[mask] - line[mask])) < 0.5e-3
    assert abs(out.sum() - line.sum()) < 0.02 * line.sum()
    assert np.array_equal(out[~mask], y[~mask])
    # a run at the band edge takes the one-sided level
    sp = SimpleNamespace(
        _data=np.ma.array(np.r_[np.zeros(5) + 9, np.ones(20)]), mask=None
    )
    rfi_clean.fill_runs_linear(sp, np.r_[np.ones(5, bool), np.zeros(20, bool)])
    assert np.allclose(np.ma.getdata(sp._data)[:5], 1.0)


# ----------------------------------- compiled versions against the numpy ones


def _window_kurtosis(x, kw):
    """Direct computation, one window at a time, about the window's mean."""
    k = np.zeros(x.size)
    for i in range(kw, x.size - kw):
        w = x[i - kw : i + kw + 1]
        if np.isfinite(w).all() and np.ptp(w) > 0:
            d = w - w.mean()
            k[i] = np.mean(d**4) / np.var(w, ddof=1) ** 2 - 3
    return k


@pytest.mark.parametrize("axis, maxm", [(1, 64), (0, 32)])
def test_st_pass_compiled_matches_numpy(axis, maxm):
    pytest.importorskip("numba")
    rng = np.random.default_rng(5)
    n_new = 0
    for _ in range(30):
        shape = (int(rng.integers(1, 45)), int(rng.integers(1, 700)))
        r = rng.standard_t(3, shape)  # heavy tails: hits at every length
        r[rng.random(shape) < 0.02] = np.nan
        r[rng.random(shape) < 0.001] = np.inf
        mask = rng.random(shape) < 0.05
        before = r.copy(), mask.copy()
        a = sumthreshold.st_pass(r, mask, 5.0, maxm, 1.5, axis)
        b = sumthreshold._st_pass_np(r, mask, 5.0, maxm, 1.5, axis)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(r, before[0])  # inputs untouched
        np.testing.assert_array_equal(mask, before[1])
        n_new += int((a & ~mask).sum())
    assert n_new > 1000


def test_st_pass_accepts_non_contiguous_input():
    rng = np.random.default_rng(6)
    r = rng.standard_t(3, (300, 40))
    mask = rng.random(r.shape) < 0.05
    for axis in (0, 1):
        np.testing.assert_array_equal(
            sumthreshold.st_pass(r.T, mask.T, 5.0, 16, 1.5, axis),
            sumthreshold._st_pass_np(r.T, mask.T, 5.0, 16, 1.5, axis),
        )


@pytest.mark.parametrize("kw", [1, 5, 50])
@pytest.mark.parametrize("extra", [2, 3, 50, 101, 102, 777])
def test_running_kurtosis_matches_direct_at_every_channel(kw, extra):
    """Sizes around whole numbers of blocks, with NaN and inf channels."""
    rng = np.random.default_rng(extra)
    x = 1e6 * (1 + 0.02 * rng.standard_normal(2 * kw + extra))
    if extra > 100:
        x[[extra // 3, extra // 3 + 1]] = np.nan
        x[-3] = np.inf
    np.testing.assert_allclose(
        kurtosis.running_kurtosis(x, kw),
        _window_kurtosis(x, kw),
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.parametrize("spike", [1e3, 1e6, 1e9])
def test_running_kurtosis_keeps_precision_after_a_strong_spike(spike):
    """Windows without the spike must not feel it (cumulative sums do)."""
    rng = np.random.default_rng(7)
    x = 1 + 1e-3 * rng.standard_normal(3000)
    clean = kurtosis.running_kurtosis(x, 50)
    y = x.copy()
    y[1000] += spike
    k = kurtosis.running_kurtosis(y, 50)
    away = np.abs(np.arange(x.size) - 1000) > 50
    np.testing.assert_allclose(k[away], clean[away], rtol=1e-8, atol=1e-8)
    assert np.all(k[950:1051] > 90)  # one spike in 101 channels: ~ m


def test_running_kurtosis_is_zero_for_flat_windows():
    x = np.full(500, 3.7e6)
    assert np.all(kurtosis.running_kurtosis(x, 50) == 0)


def test_clean_block_same_with_and_without_numba(monkeypatch):
    pytest.importorskip("numba")
    data, intnum, sig, cal, expo = _scan()
    data[:, 700] *= 1.5  # steady birdie
    data[20:28, 1200:1230] *= 1.2  # burst
    data[5, 300:303] = np.nan
    freq = np.broadcast_to(
        1.667e9 + 1e3 * np.arange(data.shape[1]), data.shape
    )

    def run():
        d = data.copy()
        out = rfi_clean.clean_block(
            d,
            intnum,
            sig,
            cal,
            expo,
            freq,
            [(1.6675e9, 1.6678e9)],
            sumthreshold.ST_DEFAULTS,
            kurtosis.KURT_DEFAULTS,
        )
        return d, out

    d1, o1 = run()
    monkeypatch.setattr(sumthreshold, "_numba", None)
    monkeypatch.setattr(kurtosis, "_numba", None)
    d2, o2 = run()
    assert o1["st"].any() and o1["kurt"].any()
    np.testing.assert_array_equal(o1["st"], o2["st"])
    np.testing.assert_array_equal(o1["kurt"], o2["kurt"])
    np.testing.assert_array_equal(d1, d2)


# ------------------------------------------- names used up to 1.1.0


def test_flagging_package_exposes_its_three_modules():
    from ohreduce import flagging

    assert flagging.sumthreshold is sumthreshold
    assert flagging.kurtosis is kurtosis
    assert flagging.rfi_clean is rfi_clean


def test_old_module_name_still_works_with_a_warning():
    import importlib
    import sys

    sys.modules.pop("ohreduce.simple", None)
    with pytest.warns(FutureWarning, match="ohreduce.flagging"):
        simple = importlib.import_module("ohreduce.simple")
    assert simple.write_source_pickle is rfi_clean.write_source_pickle
    assert simple.kurtosis_bad is kurtosis.kurtosis_bad
    assert simple.st_flag2d is sumthreshold.st_flag2d
    assert simple.SIMPLE_DEFAULTS is rfi_clean.RFI_CLEAN_DEFAULTS
    with pytest.raises(AttributeError):
        simple.no_such_name


def test_old_setting_name_still_works_with_a_warning(tmp_path):
    import dataclasses

    from tests.test_config import make_cfg

    with pytest.warns(FutureWarning, match="rfi_clean"):
        cfg = make_cfg(tmp_path, simple_flagging={"tsys_max": 40.0})
    assert cfg.rfi_clean == {"tsys_max": 40.0}
    # replace() keeps the setting, and either name can change it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dataclasses.replace(cfg, project="X").rfi_clean == cfg.rfi_clean
        assert dataclasses.replace(cfg, rfi_clean=None).rfi_clean is None
    with pytest.warns(FutureWarning):
        assert dataclasses.replace(cfg, simple_flagging={}).rfi_clean == {}
    with pytest.warns(FutureWarning):
        off = dataclasses.replace(cfg, simple_flagging=None)
    assert off.rfi_clean is None
    with pytest.raises(ValueError, match="cannot both be on"):
        make_cfg(tmp_path, rfi_clean={}, staged_flagging=True)


def test_cache_made_under_the_old_setting_name_is_not_stale(tmp_path):
    import json

    from ohreduce import calibrate
    from tests.test_config import make_cfg

    cfg = make_cfg(tmp_path, rfi_clean={})
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    calibrate._write_fingerprint(cfg, "s01")
    fp = calibrate._fingerprint_path(cfg, "s01")
    stored = json.loads(fp.read_text())
    stored["config"]["simple_flagging"] = stored["config"].pop("rfi_clean")
    fp.write_text(json.dumps(stored))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert calibrate._check_fingerprint(cfg, "s01")
    stored["config"]["simple_flagging"] = {"tsys_max": 40.0}
    fp.write_text(json.dumps(stored))
    with pytest.warns(UserWarning, match="rfi_clean changed"):
        assert not calibrate._check_fingerprint(cfg, "s01")
