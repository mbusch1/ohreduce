"""scan_selector: per-(source, ifnum) scan filtering for mixed-tuning IFs.

Pins down calibrate.select_scans: no selector means "keep every scan",
the selector receives (sdf, src, scans, ifnum) unchanged, an empty
result means "skip this (source, IF)", and the output is coerced to int.
"""
import pytest

from ohreduce.calibrate import select_scans
from tests.test_config import make_cfg


def test_config_default_none(tmp_path):
    """The default config has no scan selector (historical behavior)."""
    cfg = make_cfg(tmp_path)
    assert cfg.scan_selector is None


def test_select_scans_noop_without_selector(tmp_path):
    """Without a selector the scan list comes back unchanged."""
    cfg = make_cfg(tmp_path)
    scans = [5, 6, 7]
    assert select_scans(cfg, None, "M31-1", scans, 0) == scans


def test_select_scans_applies_selector(tmp_path):
    """The selector gets the caller's arguments and its result is used."""
    # Setup: a selector that checks what it is passed and keeps even scans.
    def keep_even(sdf, src, scans, ifnum):
        """Keep even scan numbers; assert the arguments are passed through."""
        assert sdf == "SDF"
        assert src == "M31-1"
        assert ifnum == 0
        return [s for s in scans if s % 2 == 0]

    cfg = make_cfg(tmp_path, scan_selector=keep_even)
    # Action + assert.
    assert select_scans(cfg, "SDF", "M31-1", [5, 6, 7, 8], 0) == [6, 8]


def test_select_scans_empty_means_skip(tmp_path):
    """An empty selector result is returned as [] (caller skips the IF)."""
    cfg = make_cfg(tmp_path, scan_selector=lambda sdf, src, scans, ifnum: [])
    assert select_scans(cfg, None, "M31-1", [5, 6], 0) == []


def test_select_scans_casts_to_int(tmp_path):
    """String/float scan numbers from a selector come back as int."""
    # Setup: a selector returning a str and a float.
    cfg = make_cfg(tmp_path,
                   scan_selector=lambda sdf, src, scans, ifnum: ["7", 8.0])
    # Action.
    out = select_scans(cfg, None, "M31-1", [7, 8], 0)
    # Assert: values and types.
    assert out == [7, 8]
    assert all(isinstance(s, int) for s in out)
