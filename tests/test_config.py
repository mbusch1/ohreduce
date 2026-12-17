"""ProjectConfig: construction-time validation and derived paths.

Pins down the contract that every other module relies on: the cache /
pre- / post-baseline directories hang off reduced_dir, the velocity
reference of a multi-line IF is its LAST line, bad configs fail at
construction (missing rest frequency, protect window outside the analysis
span, missing sdfits_dir), and the instance is immutable.

``make_cfg`` is also imported by other test modules as the minimal valid
config factory.
"""

from pathlib import Path
import pytest
from ohreduce.config import ProjectConfig


def make_cfg(tmp_path, **over):
    """Build a minimal valid ProjectConfig under ``tmp_path``.

    One window (IF0, OH 1667), AGBT19A_484-like velocity ranges [km/s],
    and an existing empty ``sdfits`` dir so validation passes.  Keyword
    arguments override any field.
    """
    # sdfits_dir must exist or __post_init__ raises.
    (tmp_path / "sdfits").mkdir(exist_ok=True)
    kw = dict(
        project="TEST_01",
        sdfits_dir=tmp_path / "sdfits",
        reduced_dir=tmp_path / "Reduced",
        windows={"IF0": {"ifnums": [0], "lines": ["OH1667"]}},
        restfreqs={"OH1667": 1.66735903e9},
        protect_kms=(-130.0, 25.0),
        analysis_kms=(-260.0, 160.0),
        pol_name={0: "YY", 1: "XX"},
        object_to_name=lambda s: s.strip(),
        positions=["p1"],
    )
    kw.update(over)
    return ProjectConfig(**kw)


def test_derived_paths(tmp_path):
    """cache/prebaseline/postbaseline are fixed subdirs of reduced_dir."""
    cfg = make_cfg(tmp_path)
    assert cfg.cache_dir == tmp_path / "Reduced" / "cache"
    assert cfg.pre_dir == tmp_path / "Reduced" / "prebaseline"
    assert cfg.post_dir == tmp_path / "Reduced" / "postbaseline"


def test_ref_restfreq_uses_last_line(tmp_path):
    """Every IF of a two-line window is velocity-referenced to its last
    line."""
    # Setup: the shared OH main-line IF pair, 1667 listed last.
    cfg = make_cfg(
        tmp_path,
        windows={"IF12": {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]}},
        restfreqs={"OH1665": 1.66540184e9, "OH1667": 1.66735903e9},
    )
    # Assert: both IFs report the OH 1667 rest frequency [Hz].
    assert cfg.ref_restfreq(1) == 1.66735903e9
    assert cfg.ref_restfreq(2) == 1.66735903e9


def test_missing_restfreq_rejected(tmp_path):
    """A window line without a restfreqs entry fails at construction."""
    # The error must name the line that lacks a rest frequency.
    with pytest.raises(ValueError, match="OH1665"):
        make_cfg(
            tmp_path, windows={"IF0": {"ifnums": [0], "lines": ["OH1665"]}}
        )


def test_protect_inside_analysis(tmp_path):
    """protect_kms extending below analysis_kms is rejected."""
    # -300 km/s is below the analysis span's lower edge.
    with pytest.raises(ValueError, match="protect"):
        make_cfg(tmp_path, protect_kms=(-300.0, 25.0))


def test_missing_sdfits_dir_rejected(tmp_path):
    """A non-existent sdfits_dir is rejected rather than failing later."""
    # The bad path is caught at construction, naming sdfits_dir.
    with pytest.raises(ValueError, match="sdfits"):
        make_cfg(tmp_path, sdfits_dir=tmp_path / "nope")


def test_frozen(tmp_path):
    """Fields cannot be reassigned after construction (frozen dataclass)."""
    cfg = make_cfg(tmp_path)
    # Any assignment on the frozen dataclass must raise.
    with pytest.raises(Exception):
        cfg.project = "X"
