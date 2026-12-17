"""Review tests for calibrate.py and config.py (no data tree needed).

Fast unit tests with synthetic arrays and small fakes standing in for dysh
objects.  They cover helpers that had no direct test before (config
validation edges and derived paths, the stage-1 statistics, topocentric
masks and fsw throw, cache naming, source/scan discovery, NaN-filling,
the stage-6 line guard, and the cache-level passes) and pin the defects
found in an internal code review (2026-10-15) as ``xfail(strict=True)``: each of those
tests describes the CORRECT behavior and starts passing once the bug is
fixed, at which point strict mode makes the suite fail until the xfail
marker is removed.
"""
import pickle

import astropy.units as u
import numpy as np
import pandas as pd
import pytest

from ohreduce import calibrate
from ohreduce.calibrate import (_is_outlier_high, _line_guard,
                                _nan_fill_masked, _protect_mask_topo,
                                _scan_waterfall, _sources_scans,
                                apply_recurring_carriers,
                                build_global_catalogue, cache_path,
                                detect_bad_dumps, fs_throw_hz,
                                topocentric_rfi_mask)
from ohreduce.staged_flagging import C_KMS, partner_line_index
from tests.test_config import make_cfg


# --------------------------------------------------------------------------
# Small fakes for dysh objects
# --------------------------------------------------------------------------

class FakeSpec:
    """Minimal stand-in for a dysh Spectrum: ``_data`` (masked) + ``mask``.

    Module-level so it can be pickled by the cache tests.
    """

    def __init__(self, data, mask=None, session="s01"):
        """Wrap ``data`` (nchan,) [K] as a masked array with ``mask``."""
        m = np.zeros(len(data), bool) if mask is None else np.asarray(mask)
        self._data = np.ma.array(np.asarray(data, float), mask=m)
        self.mask = m


class FakeAxisSpec:
    """Spectrum stand-in whose ``with_frame`` returns a given LSRK axis."""

    def __init__(self, f_lsr_hz):
        """Store the LSRK frequency axis [Hz] to hand back."""
        self._f = np.asarray(f_lsr_hz, float)

    def with_frame(self, frame):
        """Return an object with ``spectral_axis`` = the stored axis (Hz)."""
        out = FakeAxisSpec(self._f)
        out.spectral_axis = self._f * u.Hz
        return out


class FakeGetspec:
    """One integration as returned by FSScan.getspec: only ``flux``."""

    def __init__(self, y):
        """Hold spectrum ``y`` as a Quantity in K."""
        self.flux = np.asarray(y, float) * u.K


class FakeScan:
    """FSScan stand-in for _scan_waterfall: ``len`` and ``getspec(i)``."""

    def __init__(self, rows, broken=()):
        """``rows`` (ndump, nchan); ``getspec`` raises for ``broken`` ints."""
        self.rows = np.asarray(rows, float)
        self.broken = set(broken)

    def __len__(self):
        """Number of integrations."""
        return len(self.rows)

    def getspec(self, i):
        """Integration ``i``, or an exception for a broken one."""
        # Simulate an unreadable dump for the integrations listed as broken.
        if i in self.broken:
            raise RuntimeError("unreadable dump")
        return FakeGetspec(self.rows[i])


# --------------------------------------------------------------------------
# config.py
# --------------------------------------------------------------------------

def test_config_coerces_string_paths_to_path(tmp_path):
    """sdfits_dir/reduced_dir given as str become Path objects."""
    # Setup: make the sdfits dir, then pass both paths as plain strings.
    (tmp_path / "sdfits").mkdir()
    cfg = make_cfg(tmp_path, sdfits_dir=str(tmp_path / "sdfits"),
                   reduced_dir=str(tmp_path / "R"))
    # Assert: coerced, and derived paths work on them.
    assert cfg.sdfits_dir == tmp_path / "sdfits"
    assert cfg.cache_dir == tmp_path / "R" / "cache"


def test_config_defaults_reproduce_historical_behavior(tmp_path):
    """Optional fields default to the single-pass, unstaged pipeline."""
    cfg = make_cfg(tmp_path)
    assert cfg.baseline_order == 3
    assert cfg.r0_kpc == 8.178 and cfg.v0_kms == 220.0
    assert cfg.flag_neg_in_protect is False
    assert cfg.source_filter is None and cfg.scan_selector is None
    assert cfg.rfi_topo_hz == () and cfg.global_carriers_hz == ()
    assert cfg.staged_flagging is False and cfg.staged_params is None


@pytest.mark.parametrize("protect", [(25.0, -130.0), (-130.0, 200.0),
                                     (10.0, 10.0)])
def test_config_rejects_bad_protect_window(tmp_path, protect):
    """Reversed, empty, or over-wide protect_kms is rejected."""
    # Each parametrized window must fail validation with a protect message.
    with pytest.raises(ValueError, match="protect"):
        make_cfg(tmp_path, protect_kms=protect)


def test_config_accepts_protect_equal_to_analysis_edges(tmp_path):
    """protect_kms may touch analysis_kms (inclusive bounds)."""
    cfg = make_cfg(tmp_path, protect_kms=(-260.0, 160.0))
    assert cfg.protect_kms == (-260.0, 160.0)


def test_ref_restfreq_unknown_ifnum_raises_keyerror(tmp_path):
    """An IF outside every window raises KeyError."""
    cfg = make_cfg(tmp_path)
    # IF 7 is in no window: KeyError, not a silent default.
    with pytest.raises(KeyError):
        cfg.ref_restfreq(7)


def test_raw_dirs_globs_project_sessions_sorted(tmp_path):
    """raw_dirs lists only this project's *.raw.vegas dirs, sorted."""
    # Setup: two sessions out of order, plus a foreign project and a file
    # without the raw.vegas suffix.
    cfg = make_cfg(tmp_path)
    # Make dirs out of order, plus a foreign project and a non-raw name.
    for n in ("TEST_01_02.raw.vegas", "TEST_01_01.raw.vegas",
              "OTHER_01.raw.vegas", "TEST_01_03.fits"):
        (cfg.sdfits_dir / n).mkdir()
    # Action + assert.
    assert [p.name for p in cfg.raw_dirs] == ["TEST_01_01.raw.vegas",
                                              "TEST_01_02.raw.vegas"]


def test_config_is_not_hashable(tmp_path):
    """Frozen but holds dicts: hash() fails (review B-N6, pinned as is)."""
    cfg = make_cfg(tmp_path)
    # Frozen dataclass holding dicts: hashing must raise TypeError.
    with pytest.raises(TypeError):
        hash(cfg)


# --------------------------------------------------------------------------
# Stage-1 statistics
# --------------------------------------------------------------------------

def test_is_outlier_high_is_one_sided_and_ignores_nan():
    """Only high outliers flag; NaN never flags."""
    # Setup: noise-like values, one high, one low, one NaN.
    x = np.array([1.0, 1.1, 0.9, 1.05, 0.95, 50.0, -50.0, np.nan])
    # Action.
    out = _is_outlier_high(x, 5.0)
    # Assert: only the +50 entry.
    assert out.tolist() == [False] * 5 + [True, False, False]


def test_is_outlier_high_constant_input_flags_nothing():
    """Zero MAD (constant input) must not flag everything above median."""
    x = np.array([2.0] * 9 + [3.0])
    assert not _is_outlier_high(x, 5.0).any()


def test_detect_bad_dumps_window_test_works_on_its_own():
    """The science-window statistic flags a dump by itself.

    The whole-band rms/peak tests are disabled (huge thresholds) and the
    broad test is off, so only win_idx can flag anything.
    """
    # Setup: 64 x 512 noise; dump 7 gets +6 sigma over 8 window channels.
    rng = np.random.default_rng(11)
    wf = rng.normal(0, 1.0, (64, 512))
    wf[7, 250:258] += 6.0
    off = dict(sigma_rms=1e9, sigma_peak=1e9, broad_width=0)
    # Action: without and with the window.
    no_win = detect_bad_dumps(wf, win_idx=None, **off)
    with_win = detect_bad_dumps(wf, win_idx=np.arange(240, 270), **off)
    # Assert: nothing without the window; dump 7 (and only a few) with it.
    assert not no_win.any()
    assert with_win[7]
    assert with_win.sum() <= 2


def test_detect_bad_dumps_tolerates_masked_channels_and_dumps():
    """All-NaN channels/dumps (prior masks) do not crash or flag."""
    # Setup: noise with two masked channels and one fully masked dump.
    rng = np.random.default_rng(5)
    wf = rng.normal(0, 1.0, (32, 256))
    wf[:, 100:102] = np.nan
    wf[3, :] = np.nan
    # Action.
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        bad = detect_bad_dumps(wf, win_idx=np.arange(90, 130))
    # Assert: the masked dump is not "bad" (NaN statistics never flag).
    assert bad.shape == (32,)
    assert not bad[3]
    assert bad.sum() <= 1


def test_scan_waterfall_skips_broken_and_blank_dumps():
    """Unreadable and all-NaN dumps are dropped; intnums keep true indices."""
    # Setup: 6 dumps; #1 raises, #4 is all NaN.
    rows = np.arange(6 * 4, dtype=float).reshape(6, 4)
    rows[4] = np.nan
    so = FakeScan(rows, broken={1})
    # Action.
    wf, ref, intnums = _scan_waterfall(so)
    # Assert: rows 0, 2, 3, 5 survive, ref is the first one read.
    assert intnums == [0, 2, 3, 5]
    assert np.array_equal(wf, rows[[0, 2, 3, 5]])
    assert np.array_equal(ref.flux.value, rows[0])


def test_scan_waterfall_returns_none_when_nothing_readable():
    """A scan with no readable dump gives (None, None, [])."""
    so = FakeScan(np.full((3, 4), np.nan))
    assert _scan_waterfall(so) == (None, None, [])


def test_scan_waterfall_caps_at_max_int():
    """Only the first max_int dumps are read (review B-R4, pinned as is)."""
    so = FakeScan(np.ones((200, 4)))
    wf, _, intnums = _scan_waterfall(so)
    assert wf.shape == (128, 4)
    assert intnums[-1] == 127


# --------------------------------------------------------------------------
# Topocentric masks, fsw throw, cache naming, source discovery
# --------------------------------------------------------------------------

def test_topocentric_mask_halfwidth_is_inclusive():
    """Channels exactly at center +- halfwidth are masked."""
    f = np.array([99.0, 100.0, 101.0, 102.0, 103.0])
    m = topocentric_rfi_mask(f, ((101.0, 1.0),))
    assert m.tolist() == [False, True, True, True, False]


def test_topocentric_mask_zero_throw_adds_no_ghosts():
    """throw_hz=0 (falsy) masks only the carrier, like None."""
    f = np.arange(0.0, 50.0)
    m = topocentric_rfi_mask(f, ((25.0, 0.5),), throw_hz=0.0)
    assert np.flatnonzero(m).tolist() == [25]


def test_topocentric_mask_restricted_entry_needs_a_session():
    """A session-restricted entry is ignored when session is None."""
    f = np.arange(0.0, 10.0)
    m = topocentric_rfi_mask(f, ((5.0, 0.1, frozenset({"s01"})),))
    assert not m.any()


@pytest.mark.xfail(strict=True, reason="review finding B-N1: a bare-string "
                   "session list is substring-matched ('s0' in 's06')")
def test_session_restriction_given_as_bare_string():
    """An entry restricted to "s06" must not mask session "s0"."""
    f = np.array([1e9])
    m = topocentric_rfi_mask(f, ((1e9, 1.0, "s06"),), session="s0")
    assert not m.any()


def test_fs_throw_strips_padded_sig_and_filters_pol():
    """SIG values with padding parse; only the requested plnum counts."""
    # Setup: pl0 throw 2 MHz, pl1 rows with a different (wrong) throw.
    idx = pd.DataFrame(dict(
        SCAN=[1, 1, 1, 1], IFNUM=[0, 0, 0, 0], PLNUM=[0, 0, 1, 1],
        SIG=["T ", " F", "T", "F"],
        CRVAL1=[1.667e9, 1.665e9, 1.667e9, 1.660e9]))
    # Action + assert.
    assert fs_throw_hz(idx, [1], 0, 0) == pytest.approx(2.0e6)
    assert fs_throw_hz(idx, [1], 0, 1) == pytest.approx(7.0e6)


def test_cache_path_format(tmp_path):
    """Pickle name is {session}_{name}_if{ifnum}_pl{plnum}.pkl in cache_dir."""
    cfg = make_cfg(tmp_path)
    cp = cache_path(cfg, "s05", "108+1", 2, 1)
    assert cp == cfg.cache_dir / "s05_108+1_if2_pl1.pkl"
    # The staged sidecar convention keeps the stem.
    assert cp.with_suffix(".topo.npy").name == "s05_108+1_if2_pl1.topo.npy"


def test_sources_scans_default_and_custom_filter():
    """Default keeps OH_* objects; OBJECT is stripped; scans unique+sorted."""
    # Setup: an index-like mapping with padded OBJECTs and repeated scans.
    sdf = {"OBJECT": np.array(["OH_1 ", "OH_1", "3C286", "OH_2", "OH_1"]),
           "SCAN": np.array([7, 5, 3, 9, 7])}
    # Action + assert: default predicate.
    assert _sources_scans(sdf) == {"OH_1": [5, 7], "OH_2": [9]}
    # Action + assert: custom predicate selects the calibrator only.
    assert _sources_scans(sdf, lambda s: s == "3C286") == {"3C286": [3]}


# --------------------------------------------------------------------------
# Masking helpers used by the staged path
# --------------------------------------------------------------------------

def test_nan_fill_masked_unions_masks_and_counts_total():
    """Existing + extra mask -> NaN in data, mask updated, total returned."""
    # Setup: channel 1 already masked; mask channel 3 extra.
    spec = FakeSpec([1.0, 2.0, 3.0, 4.0, 5.0],
                    mask=[False, True, False, False, False])
    extra = np.array([False, False, False, True, False])
    # Action.
    n = _nan_fill_masked(spec, extra)
    # Assert: both channels NaN in the raw data and in the mask.
    data = np.ma.getdata(spec._data)
    assert n == 2
    assert np.isnan(data[[1, 3]]).all() and np.isfinite(data[[0, 2, 4]]).all()
    assert spec.mask.tolist() == [False, True, False, True, False]


def test_protect_mask_topo_covers_every_line_of_the_if(tmp_path):
    """Both OH main lines' protect windows are masked in a shared IF."""
    # Setup: an IF holding OH1665 and OH1667; LSRK axis spanning both.
    rest = {"OH1665": 1.66540184e9, "OH1667": 1.66735903e9}
    cfg = make_cfg(tmp_path, windows={
        "IF12": {"ifnums": [1], "lines": ["OH1665", "OH1667"]}},
        restfreqs=rest, protect_kms=(-10.0, 10.0),
        analysis_kms=(-100.0, 100.0))
    f = np.linspace(1.6650e9, 1.6680e9, 3001)
    # Action.
    m = _protect_mask_topo(cfg, FakeAxisSpec(f), 1)
    # Assert: channels at v = 0 for each line are protected; far ones not.
    for r in rest.values():
        assert m[np.argmin(np.abs(f - r))]
    assert not m[np.argmin(np.abs(f - 1.6664e9))]


def _two_line_setup(nchan=4000):
    """Shared-IF LSRK axis [Hz], rests, partner map, and channel width."""
    rests = [1.66540184e9, 1.66735903e9]
    f = np.linspace(1.6648e9, 1.6680e9, nchan)
    partner = partner_line_index(f, rests, (-50.0, 50.0))
    return f, rests, partner


def test_line_guard_spares_a_line_seen_in_both_main_lines():
    """A same-velocity line in OH1665 and OH1667 lifts the mask."""
    # Setup: noise + a 10-sigma line at v=0 in both lines (same pol).
    f, rests, partner = _two_line_setup()
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1.0, f.size)
    c1667 = int(np.argmin(np.abs(f - rests[1])))
    c1665 = int(np.argmin(np.abs(f - rests[0])))
    y[c1667] += 10.0
    y[c1665] += 10.0
    cols = np.zeros(f.size, bool)
    cols[c1667] = True
    # Action.
    out = _line_guard({0: y}, partner, f, rests, cols)
    # Assert.
    assert out[c1667]


def test_line_guard_does_not_spare_a_one_line_carrier():
    """A spike at one main line only (a carrier) stays masked."""
    # Setup: the 1667 spike alone.
    f, rests, partner = _two_line_setup()
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1.0, f.size)
    c1667 = int(np.argmin(np.abs(f - rests[1])))
    y[c1667] += 10.0
    cols = np.zeros(f.size, bool)
    cols[c1667] = True
    # Action + assert.
    assert not _line_guard({0: y}, partner, f, rests, cols).any()


def test_line_guard_without_partner_spares_nothing():
    """Single-line IF (partner all -1 or None): guard is a no-op."""
    f = np.linspace(1.612e9, 1.613e9, 100)
    cols = np.ones(100, bool)
    y = {0: np.ones(100)}
    assert not _line_guard(y, None, f, [1.6122e9], cols).any()
    assert not _line_guard(y, np.full(100, -1), f, [1.6122e9], cols).any()


# --------------------------------------------------------------------------
# Cache-level passes
# --------------------------------------------------------------------------

def _write_staged_pickle(cfg, session, name, ifnum, plnum, f_topo, y):
    """Write a frozen-schema payload with FakeSpec and its .topo.npy."""
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_path(cfg, session, name, ifnum, plnum)
    pay = dict(spec=FakeSpec(y), session=session, source="OH_x", name=name,
               ifnum=ifnum, plnum=plnum, exposure=1.0, tsys=20.0, n_int=10,
               n_flagged=0)
    # Pickle the payload where cache_path says the cache lookup expects it.
    with open(cp, "wb") as fh:
        pickle.dump(pay, fh)
    np.save(cp.with_suffix(".topo.npy"), np.asarray(f_topo, float))
    return cp


def test_apply_recurring_carriers_masks_once_and_respects_sessions(tmp_path):
    """Masks on the sidecar axis, only in listed sessions, idempotently."""
    # Setup: two sessions sharing a topocentric axis; carrier for s01 only.
    cfg = make_cfg(tmp_path)
    f = np.arange(100.0, 110.0)
    _write_staged_pickle(cfg, "s01", "p1", 0, 0, f, np.ones(10))
    cp2 = _write_staged_pickle(cfg, "s02", "p1", 0, 0, f, np.ones(10))
    carriers = ((104.0, 0.6, frozenset({"s01"})),)
    # Action: apply twice.
    n1 = apply_recurring_carriers(cfg, carriers, verbose=False)
    n2 = apply_recurring_carriers(cfg, carriers, verbose=False)
    # Assert: one channel newly masked the first time, none the second,
    # and the s02 pickle untouched.
    assert (n1, n2) == (1, 0)
    # Reload s02's payload: every channel must still be finite (unmasked).
    with open(cp2, "rb") as fh:
        assert np.isfinite(np.ma.getdata(pickle.load(fh)["spec"]._data)).all()


def test_build_global_catalogue_empty_cache_returns_empty(tmp_path):
    """No candidate CSVs and no stage-5 table -> ((), empty DataFrame)."""
    cfg = make_cfg(tmp_path)
    cfg.cache_dir.mkdir(parents=True)
    cat, table = build_global_catalogue(cfg, verbose=False)
    assert cat == () and table.empty


@pytest.mark.xfail(strict=True, reason="review finding B-R2: channel width "
                   "is read from the first pickle; IndexError without one")
def test_build_global_catalogue_without_pickles(tmp_path):
    """Candidate CSVs alone (pickles cleaned out) should not crash."""
    # Setup: one flagged candidate in two sessions' CSVs, no pickles.
    cfg = make_cfg(tmp_path)
    cfg.cache_dir.mkdir(parents=True)
    # The same flagged carrier in both sessions' candidate CSVs.
    for s in ("s01", "s02"):
        pd.DataFrame(dict(freq_hz=[1.6667e9], flagged=[True],
                          session=[s])).to_csv(
            cfg.cache_dir / f"{s}_carrier_candidates.csv", index=False)
    # Action: should build (or at least decline cleanly), not IndexError.
    cat, table = build_global_catalogue(cfg, verbose=False)
    assert isinstance(cat, tuple)


# --------------------------------------------------------------------------
# reduce_session / _reduce_staged orchestration (dysh replaced by fakes)
# --------------------------------------------------------------------------

def _fake_session(monkeypatch, cfg, objects=("OH_a",), scans=(1,)):
    """Patch GBTFITSLoad with an index-like dict; return the raw path."""
    path = cfg.sdfits_dir / f"{cfg.project}_05.raw.vegas"
    path.mkdir(exist_ok=True)
    obj = np.repeat(np.array(objects), len(scans))
    scn = np.tile(np.array(scans), len(objects))
    monkeypatch.setattr(calibrate, "GBTFITSLoad",
                        lambda p: {"OBJECT": obj, "SCAN": scn})
    return path


def test_cache_hit_ignores_config_changes(tmp_path, monkeypatch):
    """Existing pickles skip the session whatever the config (review B-R1).

    Still the behaviour by design (pickles are never invalidated
    implicitly); a second pass with new global carriers is a no-op unless
    overwrite=True.  The fingerprint tests below cover the warning.
    """
    # Setup: pickles for both pols already cached; config now asks for
    # stage 6 carriers.
    cfg = make_cfg(tmp_path, staged_flagging=True,
                   global_carriers_hz=((1.6667e9, 1e3),),
                   object_to_name=lambda s: s.lower())
    path = _fake_session(monkeypatch, cfg)
    cfg.cache_dir.mkdir(parents=True)
    # Pre-create both pols' cache files so the session looks already done.
    for p in (0, 1):
        cache_path(cfg, "s05", "oh_a", 0, p).touch()
    called = []
    monkeypatch.setattr(calibrate, "_reduce_staged",
                        lambda *a, **k: called.append(a) or ({}, None))
    # Action.
    rows = calibrate.reduce_session(cfg, path, verbose=False)
    # Assert: nothing reduced; overwrite=True does reduce.
    assert rows == [] and called == []
    calibrate.reduce_session(cfg, path, overwrite=True, verbose=False)
    assert len(called) == 1


def test_reduce_session_derives_session_label(tmp_path, monkeypatch):
    """'{project}_05.raw.vegas' is reduced as session 's05'."""
    # Setup: empty cache, staged reducer recording its session argument.
    cfg = make_cfg(tmp_path, staged_flagging=True,
                   object_to_name=lambda s: s.lower())
    path = _fake_session(monkeypatch, cfg)
    seen = []
    monkeypatch.setattr(calibrate, "_reduce_staged",
                        lambda cfg, sdf, session, *a, **k:
                        seen.append(session) or ({}, None))
    # Action + assert.
    calibrate.reduce_session(cfg, path, verbose=False)
    assert seen == ["s05"]


def test_staged_partial_cache_rereduces_both_pols(tmp_path, monkeypatch):
    """With pl0 cached and pl1 missing, both pols must be reduced together."""
    # Setup: only the pl0 pickle exists.
    cfg = make_cfg(tmp_path, staged_flagging=True,
                   object_to_name=lambda s: s.lower())
    path = _fake_session(monkeypatch, cfg)
    cfg.cache_dir.mkdir(parents=True)
    cache_path(cfg, "s05", "oh_a", 0, 0).touch()
    seen = []
    monkeypatch.setattr(calibrate, "_reduce_staged",
                        lambda cfg, sdf, session, src, name, scans, ifnum,
                        plnums, *a, **k: seen.append(plnums) or ({}, None))
    # Action.
    calibrate.reduce_session(cfg, path, verbose=False)
    # Assert: the group's mask must cover pl0 and pl1.
    assert seen == [(0, 1)]


def _reduced_once(tmp_path, monkeypatch, **cfgkw):
    """Reduce the fake session once (writing the stage-1 fingerprint), then
    pre-create both pols' pickles so the next call is a cache hit."""
    cfg = make_cfg(tmp_path, staged_flagging=True,
                   object_to_name=lambda s: s.lower(), **cfgkw)
    path = _fake_session(monkeypatch, cfg)
    monkeypatch.setattr(calibrate, "_reduce_staged",
                        lambda *a, **k: ({}, None))
    calibrate.reduce_session(cfg, path, verbose=False)
    for p in (0, 1):
        cache_path(cfg, "s05", "oh_a", 0, p).touch()
    return cfg, path


def test_cache_hit_with_changed_config_warns(tmp_path, monkeypatch):
    """B-R1: a cache hit under a changed stage-1 config warns, naming the
    changed field, instead of silently reusing stale pickles."""
    from dataclasses import replace
    cfg, path = _reduced_once(tmp_path, monkeypatch)
    cfg2 = replace(cfg, global_carriers_hz=((1.6667e9, 1e3),))
    with pytest.warns(UserWarning, match="global_carriers_hz"):
        rows = calibrate.reduce_session(cfg2, path, verbose=False)
    assert rows == []          # still skipped: the warning is the fix


def test_partial_rerun_under_new_config_keeps_warning(tmp_path, monkeypatch):
    """Re-reducing only a missing pickle under a new config must not record
    the new config: the other pickles are still stale, so warn again."""
    from dataclasses import replace
    cfg, path = _reduced_once(tmp_path, monkeypatch)
    cfg2 = replace(cfg, rfi_topo_hz=((1.6205e9, 2e3),))
    for p in (0, 1):
        cache_path(cfg, "s05", "oh_a", 0, p).unlink()
    cache_path(cfg, "s05", "oh_b", 0, 0).touch()   # unrelated, harmless
    with pytest.warns(UserWarning, match="rfi_topo_hz"):
        calibrate.reduce_session(cfg2, path, verbose=False)
    with pytest.warns(UserWarning, match="rfi_topo_hz"):
        calibrate.reduce_session(cfg2, path, verbose=False)


def test_cache_hit_with_same_config_is_silent(tmp_path, monkeypatch):
    """No warning when the cached session was made with the same config."""
    import warnings
    cfg, path = _reduced_once(tmp_path, monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calibrate.reduce_session(cfg, path, verbose=False)


def test_cache_without_fingerprint_is_silent(tmp_path, monkeypatch):
    """Caches written before fingerprints existed (no sidecar) never warn."""
    import warnings
    cfg = make_cfg(tmp_path, staged_flagging=True,
                   object_to_name=lambda s: s.lower())
    path = _fake_session(monkeypatch, cfg)
    cfg.cache_dir.mkdir(parents=True)
    for p in (0, 1):
        cache_path(cfg, "s05", "oh_a", 0, p).touch()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert calibrate.reduce_session(cfg, path, verbose=False) == []


class _ShortScan:
    """A folded scan with only 3 integrations (too short for stage 1)."""

    def __init__(self):
        """Calibrated data: 3 dumps x 64 channels of zeros."""
        self.calibrated = np.ma.zeros((3, 64))


class _ShortSdf:
    """GBTFITSLoad stand-in whose getfs yields one short scan."""

    _index = None

    def getfs(self, **kw):
        """Return a 'ScanBlock' (a list) with one short scan."""
        return [_ShortScan()]


def test_reduce_staged_survives_a_source_with_only_short_scans(tmp_path):
    """A source whose only scan is short is skipped, not a crash."""
    cfg = make_cfg(tmp_path)
    out, cand = calibrate._reduce_staged(cfg, _ShortSdf(), "s01", "OH_x",
                                         "x", [1], 0, (0, 1), 0)
    assert out == {} and cand is None
