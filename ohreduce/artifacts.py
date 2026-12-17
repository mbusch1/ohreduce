"""Known-artifact catalogue and the substitution policy.

Usage::

    from ohreduce import artifacts

    df = artifacts.load_known_artifacts("known_artifacts.csv")
    bad = artifacts.in_artifact_window(df, "108+1", "OH1667", v)  # bool over v
    v, y, source = artifacts.resolve_spectrum("108+1", "OH1667",
                                              primary=(v1, y1),
                                              fallback=(v2, y2), df=df)

The reducer never flags inside ``cfg.protect_kms`` -- that protection is what
lets a weak line survive to the final average, and it is deliberate.  The
cost is that an instrumental feature landing at science velocities survives
too.  Re-flagging inside the window would take the protection back and, where
a second independent reduction exists, would also destroy the independence
that makes cross-validation meaningful.

The alternative this module implements: name the affected position x line
pairs in an auditable catalogue, then either exclude them from ensemble
analyses or substitute the same sightline from an independent reduction that
does remove the feature.  A catalogue entry is only admissible with a
``reason`` and a ``source_document``; an artifact list without provenance
cannot be reviewed, so ``load_known_artifacts`` refuses one.

Schema (CSV):
    position, line, v_kms_peak, v_kms_lo, v_kms_hi, reason, source_document

Velocities are LSRK radio km/s.  Used by downstream analysis scripts, not
by the reduction chain itself.
"""

import numpy as np
import pandas as pd

# Required catalogue columns, in output order.
COLUMNS = [
    "position",
    "line",
    "v_kms_peak",
    "v_kms_lo",
    "v_kms_hi",
    "reason",
    "source_document",
]


def load_known_artifacts(path):
    """Read and validate a known-artifact catalogue.

    Raises ``ValueError`` on a missing column, an entry without a reason or
    source document, or an inverted velocity window.

    Returns a DataFrame with exactly ``COLUMNS`` (extra columns dropped).
    Gotchas: a NaN ``v_kms_lo``/``v_kms_hi`` is NOT rejected (NaN
    comparisons are False), and position/line are parsed by pandas'
    type inference, so a numeric-looking position like "34.50" becomes a
    float.
    """
    df = pd.read_csv(path)
    # Schema check: all required columns present; extras are dropped.
    missing = [c for c in COLUMNS if c not in df.columns]
    # A catalogue missing a column cannot be applied safely: refuse it.
    if missing:
        raise ValueError(
            f"known-artifact catalogue {path} is missing "
            f"column(s) {missing}; expected {COLUMNS}"
        )
    df = df[COLUMNS].copy()

    # Provenance check: empty or whitespace-only reason/source is refused.
    for col in ("reason", "source_document"):
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        # Unexplained exclusions are refused, naming the offending rows.
        if blank.any():
            rows = df.index[blank].tolist()
            raise ValueError(
                f"known-artifact catalogue {path}: row(s) {rows} have an "
                "empty "
                f"'{col}'. Every entry needs a reason and a source document "
                "-- "
                "an unexplained exclusion cannot be reviewed."
            )

    # Velocity window must be non-empty (lo < hi).
    bad = df["v_kms_lo"] >= df["v_kms_hi"]
    # An inverted or zero-width window would mask nothing: refuse it.
    if bad.any():
        rows = df.index[bad].tolist()
        raise ValueError(
            f"known-artifact catalogue {path}: row(s) {rows} have "
            "v_kms_lo >= v_kms_hi (inverted or empty window)"
        )
    return df


def artifact_pairs(df):
    """The set of ``(position, line)`` pairs the catalogue names.

    Both elements are converted to str, so callers should compare with
    string position/line names.
    """
    return {(str(r.position), str(r.line)) for r in df.itertuples()}


def in_artifact_window(df, position, line, v):
    """Boolean mask over ``v``: True inside a catalogued window for this pair.

    A pair with no catalogue entry yields all-False, so callers can apply this
    unconditionally.

    ``v`` is a velocity array (km/s); windows are inclusive at both ends,
    and several rows for the same pair are OR-ed together.  Returns a bool
    array shaped like ``v``.
    """
    v = np.asarray(v, float)
    mask = np.zeros(v.shape, bool)
    # Rows for this (position, line), compared as strings.
    sel = df[
        (df.position.astype(str) == str(position))
        & (df.line.astype(str) == str(line))
    ]
    # OR in each catalogued velocity window (inclusive at both ends).
    for r in sel.itertuples():
        mask |= (v >= float(r.v_kms_lo)) & (v <= float(r.v_kms_hi))
    return mask


def resolve_spectrum(position, line, primary, fallback, df):
    """Choose between a primary and a fallback spectrum for one pair.

    ``primary`` and ``fallback`` are ``(v, y)`` tuples, or None when absent.
    A catalogued pair takes the fallback; everything else keeps the primary.

    Returns ``(v, y, source)`` where source is one of ``"primary"``,
    ``"fallback"``, or ``"primary_no_fallback"`` -- a catalogued pair with no
    substitute available degrades to the primary and says so, rather than
    silently dropping the sightline.  A fourth value, ``"missing"`` (with
    v = y = None), is returned when the spectrum that would be used is
    absent: no primary for an uncatalogued pair (the fallback is NOT used
    then), or neither spectrum for a catalogued pair.
    """
    catalogued = (str(position), str(line)) in artifact_pairs(df)
    # Clean pair: always the primary reduction.
    if not catalogued:
        # No primary spectrum for a clean pair: report it missing, no fallback.
        if primary is None:
            return None, None, "missing"
        return primary[0], primary[1], "primary"
    # Catalogued pair: prefer the independent reduction ...
    if fallback is not None:
        return fallback[0], fallback[1], "fallback"
    # ... else degrade to the primary, labelled so the caller can see it.
    if primary is None:
        return None, None, "missing"
    return primary[0], primary[1], "primary_no_fallback"
