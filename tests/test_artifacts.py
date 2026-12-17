"""Known-artifact catalogue and the substitution policy.

Some position x line products carry a diagnosed instrumental feature inside
the protected window, where the reducer deliberately never flags.  Rather
than re-flag (which would cost the window protection its meaning), the
catalogue names those pairs so a caller can exclude them or substitute a
product from an independent reduction.

Pins down: the CSV schema, the provenance and window validation, the
(position, line) pair set, the inclusive velocity windows, and the three
resolve_spectrum outcomes.
"""

import numpy as np
import pytest

from ohreduce.artifacts import (
    load_known_artifacts,
    artifact_pairs,
    in_artifact_window,
    resolve_spectrum,
)

# A valid two-row catalogue (quoted fields with commas included).
SCHEMA = (
    "position,line,v_kms_peak,v_kms_lo,v_kms_hi,reason,source_document\n"
    '38+46,OH1667,-14.47,-27.0,-10.0,"Broad RFI dip, rfi_mask=0","doc A"\n'
    '34+45,OH1665,6.65,5.16,8.13,"Window-protection artifact","doc B, sec 5"\n'
)


@pytest.fixture
def catalogue(tmp_path):
    """Path to SCHEMA written as known_artifacts.csv."""
    p = tmp_path / "known_artifacts.csv"
    p.write_text(SCHEMA)
    return p


def test_loads_the_documented_schema(catalogue):
    """Both rows load, columns in the documented order."""
    df = load_known_artifacts(catalogue)
    assert len(df) == 2
    assert list(df.columns) == [
        "position",
        "line",
        "v_kms_peak",
        "v_kms_lo",
        "v_kms_hi",
        "reason",
        "source_document",
    ]


def test_rejects_a_row_missing_its_justification(tmp_path):
    """Every entry must carry a reason and a source -- an artifact list without
    provenance is unauditable."""
    p = tmp_path / "bad.csv"
    p.write_text(
        "position,line,v_kms_peak,v_kms_lo,v_kms_hi,reason,"
        "source_document\n38+46,OH1667,-14.5,-27.0,-10.0,,\n"
    )
    # Blank reason and source: the error must name the reason column.
    with pytest.raises(ValueError, match="reason"):
        load_known_artifacts(p)


def test_rejects_an_inverted_window(tmp_path):
    """v_kms_lo >= v_kms_hi is refused with a ValueError naming the column."""
    p = tmp_path / "bad.csv"
    p.write_text(
        "position,line,v_kms_peak,v_kms_lo,v_kms_hi,reason,"
        'source_document\n38+46,OH1667,-14.5,-10.0,-27.0,"r","s"\n'
    )
    # Swapped lo/hi bounds: the error must name v_kms_lo.
    with pytest.raises(ValueError, match="v_kms_lo"):
        load_known_artifacts(p)


def test_pairs_are_position_line_tuples(catalogue):
    """artifact_pairs returns a set of (str position, str line)."""
    assert artifact_pairs(load_known_artifacts(catalogue)) == {
        ("38+46", "OH1667"),
        ("34+45", "OH1665"),
    }


def test_in_artifact_window_marks_only_the_catalogued_range(catalogue):
    """Only velocities inside -27..-10 km/s are marked for 38+46 OH1667."""
    df = load_known_artifacts(catalogue)
    v = np.array([-30.0, -20.0, -14.47, -5.0, 6.65])
    m = in_artifact_window(df, "38+46", "OH1667", v)
    assert list(m) == [False, True, True, False, False]


def test_in_artifact_window_is_all_false_for_a_clean_pair(catalogue):
    """An uncatalogued pair gives an all-False mask (safe to apply blindly)."""
    df = load_known_artifacts(catalogue)
    m = in_artifact_window(df, "31+47", "OH1667", np.linspace(-40, 40, 11))
    assert not m.any()


def test_resolve_uses_the_fallback_for_a_catalogued_pair(catalogue):
    """Catalogued pair + fallback available -> the fallback spectrum."""
    df = load_known_artifacts(catalogue)
    v = np.linspace(-40, 40, 9)
    primary, fallback = (v, np.ones(9)), (v, np.full(9, 2.0))
    vv, yy, src = resolve_spectrum("38+46", "OH1667", primary, fallback, df)
    assert src == "fallback" and np.allclose(yy, 2.0)


def test_resolve_keeps_the_primary_for_a_clean_pair(catalogue):
    """Uncatalogued pair -> the primary, even if a fallback exists."""
    df = load_known_artifacts(catalogue)
    v = np.linspace(-40, 40, 9)
    primary, fallback = (v, np.ones(9)), (v, np.full(9, 2.0))
    vv, yy, src = resolve_spectrum("31+47", "OH1667", primary, fallback, df)
    assert src == "primary" and np.allclose(yy, 1.0)


def test_resolve_falls_back_to_primary_when_no_fallback_exists(catalogue):
    """A catalogued pair with no substitute must degrade to the primary and say
    so, never return None and never silently drop the sightline."""
    df = load_known_artifacts(catalogue)
    v = np.linspace(-40, 40, 9)
    vv, yy, src = resolve_spectrum(
        "38+46", "OH1667", (v, np.ones(9)), None, df
    )
    assert src == "primary_no_fallback" and np.allclose(yy, 1.0)
