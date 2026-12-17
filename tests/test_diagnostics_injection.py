"""baseline_study must accept a project's own injected-line parameters.

Defaults stay at the AGBT19A_484 values (5 mK / 60 km/s FWHM / -70 km/s,
W_WIN (-130,-10)) so the existing regression harness is untouched.
"""

import inspect

from ohreduce import diagnostics


def test_injection_parameters_are_arguments_with_legacy_defaults():
    """inj_amp_k / inj_fwhm / inj_v0 / w_win exist with legacy defaults."""
    # Inspect the signature rather than running the (data-bound) study.
    sig = inspect.signature(diagnostics.baseline_study)
    p = sig.parameters
    # Each parameter is exposed ...
    for n in ("inj_amp_k", "inj_fwhm", "inj_v0", "w_win"):
        assert n in p, f"{n} must be an argument of baseline_study"
    # ... and defaults to the module constant with the historical value.
    assert p["inj_amp_k"].default == diagnostics.INJ_AMP_K == 0.005
    assert p["inj_fwhm"].default == diagnostics.INJ_FWHM == 60.0
    assert p["inj_v0"].default == diagnostics.INJ_V0 == -70.0
    assert p["w_win"].default == diagnostics.W_WIN == (-130.0, -10.0)


def test_w_helper_honors_an_explicit_window():
    """_w integrates only inside the window it is given (1 km/s grid)."""
    import numpy as np

    # Setup: a 1 K box of 10 channels at v = 0..9 km/s.
    v = np.arange(-200.0, 200.0, 1.0)
    y = np.where((v >= 0) & (v < 10), 1.0, 0.0)  # 10 channels: v = 0..9
    # A window around the box gives 10 K km/s; the default window,
    # which excludes it, gives 0.
    assert diagnostics._w(v, y, win=(-5.0, 20.0)) == 10.0
    assert diagnostics._w(v, y, win=(-130.0, -10.0)) == 0.0
