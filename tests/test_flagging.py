"""Stage-1 per-dump RFI flagging (calibrate.detect_bad_dumps).

Synthetic unit-variance noise waterfalls (64 dumps x 512 channels) pin
down the three behaviors that matter: a clean waterfall stays (almost)
unflagged, a single-channel spike flags its dump, and a broad low-level
transient across the band flags its dump.
"""
import numpy as np
from ohreduce.calibrate import detect_bad_dumps

# Fixed seed: the false-positive budget below is checked on one realisation.
RNG = np.random.default_rng(3)


def make_waterfall(ndump=64, nchan=512):
    """Gaussian noise waterfall (ndump, nchan), sigma = 1 (arbitrary K)."""
    return RNG.normal(0, 1.0, (ndump, nchan))


def test_clean_waterfall_unflagged():
    """Pure noise flags at most one dump (false-positive budget)."""
    wf = make_waterfall()
    bad = detect_bad_dumps(wf, win_idx=np.arange(200, 300))
    assert bad.sum() <= 1          # false-positive budget


def test_spike_dump_flagged():
    """A 500-sigma single-channel spike inside the window flags its dump."""
    # Setup: one hot cell in dump 10, channel 250 (inside win_idx).
    wf = make_waterfall()
    wf[10, 250] = 500.0            # single-channel spike
    # Action + assert.
    bad = detect_bad_dumps(wf, win_idx=np.arange(200, 300))
    assert bad[10]


def test_broad_transient_flagged():
    """A broad Gaussian bump (sigma 40 channels, 30x noise) flags its dump."""
    # Setup: wide transient centred on channel 256 in dump 20 only.
    wf = make_waterfall()
    wf[20, :] += np.exp(-((np.arange(512) - 256) ** 2) / (2 * 40.0 ** 2)) * 30
    # Action + assert.
    bad = detect_bad_dumps(wf, win_idx=np.arange(200, 300))
    assert bad[20]
