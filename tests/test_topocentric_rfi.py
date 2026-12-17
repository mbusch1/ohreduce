"""Tests for the fixed-topocentric RFI mask and the frequency-switch throw.

Both helpers live in ``ohreduce.calibrate`` but exist for staged flagging:
``topocentric_rfi_mask`` turns ``rfi_topo_hz`` / catalogue entries
``(center_hz, halfwidth_hz[, sessions])`` into a channel mask on a
topocentric axis (optionally with the two fold ghosts at +-throw), and
``fs_throw_hz`` reads that throw from the SIG=T / SIG=F CRVAL1 of an
SDFITS index.  All inputs are synthetic.
"""

import numpy as np
import pandas as pd

from ohreduce.calibrate import fs_throw_hz, topocentric_rfi_mask


def test_mask_covers_carrier_and_both_fold_ghosts():
    """With a throw, the carrier AND its ghosts at +-throw are masked, nothing
    else.

    A carrier present in both FS phases folds into negative copies one
    throw either side; all three +-halfwidth windows must be masked, and
    the exact count (3 x 13 channels at 1 kHz for +-6 kHz) pins the
    inclusive ``<= half`` edge.
    """
    # 1 kHz channels covering 1.660-1.680 GHz; one carrier, 4 MHz throw.
    f = 1.660e9 + np.arange(20000) * 1000.0  # 1 kHz channels
    m = topocentric_rfi_mask(f, ((1.667555e9, 6e3),), throw_hz=4e6)
    # Carrier and both ghosts fully covered, and only those 39 channels.
    for c0 in (1.667555e9, 1.663555e9, 1.671555e9):
        assert m[np.abs(f - c0) <= 6e3].all()
    assert m.sum() == 3 * 13


def test_mask_without_throw_masks_only_the_carrier():
    """Without a throw (e.g. not frequency-switched) only the carrier is
    masked."""
    # Same carrier, no throw: a single 13-channel window.
    f = 1.660e9 + np.arange(20000) * 1000.0
    m = topocentric_rfi_mask(f, ((1.667555e9, 6e3),))
    assert m.sum() == 13


def test_empty_rfi_list_masks_nothing():
    """An empty carrier list is valid config and must mask no channel."""
    f = np.linspace(1.66e9, 1.67e9, 100)
    assert not topocentric_rfi_mask(f, ()).any()


def test_fs_throw_from_sig_ref_crval1():
    """The throw is |median CRVAL1(SIG=T) - median CRVAL1(SIG=F)| for the
    IF/pol.

    Pins the sign convention (absolute value) and that both scans are used.
    """
    # Two scans, each with a SIG=T and a SIG=F row 4 MHz apart.
    idx = pd.DataFrame(
        dict(
            SCAN=[5, 5, 6, 6],
            IFNUM=[1] * 4,
            PLNUM=[0] * 4,
            SIG=["T", "F", "T", "F"],
            CRVAL1=[1.66468e9, 1.66868e9, 1.66468e9, 1.66868e9],
        )
    )
    assert fs_throw_hz(idx, [5, 6], 1, 0) == 4e6


def test_fs_throw_is_none_without_both_phases():
    """Only one phase (not frequency-switched): the throw is None, not 0.

    None makes the callers skip fold-ghost masking altogether.
    """
    idx = pd.DataFrame(
        dict(SCAN=[5], IFNUM=[1], PLNUM=[0], SIG=["T"], CRVAL1=[1.6e9])
    )
    assert fs_throw_hz(idx, [5], 1, 0) is None


def test_session_restricted_entry_masks_only_its_sessions():
    """A 3-tuple entry applies only in its listed sessions; a 2-tuple
    everywhere.

    This lets a carrier that wanders between sessions be masked tightly at
    its measured position (stage 5 / recurring carriers) instead of widely.
    """
    # One session-restricted entry (s01, s02) and one unrestricted entry.
    f = 1.660e9 + np.arange(20000) * 1000.0
    rfi = ((1.667552e9, 3e3, {"s01", "s02"}), (1.668140e9, 2e3))
    m1 = topocentric_rfi_mask(f, rfi, session="s01")
    m9 = topocentric_rfi_mask(f, rfi, session="s09")
    # Restricted entry: masked in s01, absent in s09; unrestricted: both.
    assert m1[np.abs(f - 1.667552e9) <= 3e3].all()
    assert not m9[np.abs(f - 1.667552e9) <= 3e3].any()
    assert m9[np.abs(f - 1.668140e9) <= 2e3].all()  # unrestricted entry always
