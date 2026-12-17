"""dysh 1.0.1 frame-bug workarounds (ohreduce.dysh_compat), without dysh.

checked_average: repairs an average whose axis dysh rebuilt topocentrically,
leaves a correct axis alone, passes a single spectrum through, and rejects
an empty list.  restore_lsrk_axis: copies axis and observer.
frame_aware_average: the nan_policy "skip"/"any" semantics and argument
validation.  All spectra are small fakes that mimic just the attributes the
module touches.
"""
import numpy as np
import pytest
import astropy.units as u
from ohreduce.dysh_compat import checked_average, restore_lsrk_axis

# A 64-channel LSRK axis near 1665 MHz, and the topocentric axis the buggy
# dysh average would hand back (shifted by a ~25.9 km/s VFRAME).
F_LSRK = np.linspace(1.664e9, 1.665e9, 64)
F_TOPO = F_LSRK * (1 + 25866.0 / 2.998e8)   # what the dysh bug returns


class FakeSpec:
    """Spectrum stand-in whose average() reproduces (bug=True) or not
    (bug=False) the dysh axis rebuild; counts axis restores."""

    def __init__(self, axis_hz, bug=True):
        """Store the axis (Hz) and whether average() is buggy."""
        self._axis = np.asarray(axis_hz) * u.Hz
        self.observer = "lsrk-observer"
        self._bug = bug
        self.restore_count = 0

    @property
    def spectral_axis(self):
        """The stored axis (Quantity, Hz)."""
        return self._axis

    @spectral_axis.setter
    def spectral_axis(self, v):        # mirrors avg._spectral_axis assignment
        """Replace the stored axis."""
        self._axis = v

    def average(self, others, weights="tsys", align=True):
        """Buggy: return a spectrum on F_TOPO; fixed: on our own axis."""
        out_axis = F_TOPO if self._bug else self._axis.value
        return FakeSpec(out_axis, bug=self._bug)


# restore_lsrk_axis / checked_average set private names; expose them on the fake
def _set_spectral_axis(self, v):
    """Setter for FakeSpec._spectral_axis that counts restores."""
    self.restore_count += 1
    setattr(self, "_axis", v)

FakeSpec._spectral_axis = property(
    lambda self: self._axis,
    _set_spectral_axis)
FakeSpec._observer = property(
    lambda self: self.observer,
    lambda self, v: setattr(self, "observer", v))


def test_buggy_average_is_repaired():
    """A topocentrically rebuilt axis is replaced by the reference LSRK axis."""
    ref = FakeSpec(F_LSRK, bug=True)
    avg = checked_average([ref, FakeSpec(F_LSRK, bug=True)])
    assert np.allclose(avg.spectral_axis.to_value(u.Hz), F_LSRK)
    assert avg.restore_count >= 1


def test_fixed_dysh_left_alone():
    """A correct axis is NOT touched (no double correction on fixed dysh)."""
    ref = FakeSpec(F_LSRK, bug=False)
    avg = checked_average([ref, FakeSpec(F_LSRK, bug=False)])
    assert np.allclose(avg.spectral_axis.to_value(u.Hz), F_LSRK)
    assert avg.restore_count == 0


def test_single_spectrum_passthrough():
    """One input is returned as the very same object."""
    ref = FakeSpec(F_LSRK)
    assert checked_average([ref]) is ref


def test_empty_list_raises():
    """No inputs is a ValueError, not an IndexError from specs[0]."""
    # An empty list must fail with the explicit ValueError.
    with pytest.raises(ValueError):
        checked_average([])


def test_restore_sets_axis_and_observer():
    """restore_lsrk_axis copies both the axis and the observer."""
    ref = FakeSpec(F_LSRK)
    avg = FakeSpec(F_TOPO)
    out = restore_lsrk_axis(avg, ref)
    assert np.allclose(out.spectral_axis.to_value(u.Hz), F_LSRK)
    assert out.observer == ref.observer


# --- frame_aware_average NaN policy -----------------------------------------

class _FluxSpec:
    """Minimal stand-in: stored axis, flux, meta, and a dysh-like average()."""
    def __init__(self, y, axis=F_LSRK):
        """Flux ``y`` (K) on ``axis`` (Hz), TSYS 20 K, EXPOSURE 100 s."""
        self._spectral_axis = np.asarray(axis) * u.Hz
        self.observer = "lsrk"
        self._observer = "lsrk"
        self._data = np.asarray(y, float)
        self.meta = {"TSYS": 20.0, "EXPOSURE": 100.0}

    @property
    def spectral_axis(self):
        """The stored axis (Quantity, Hz)."""
        return self._spectral_axis

    @property
    def flux(self):
        """The data as a Quantity in K (no mask, unlike real dysh)."""
        return self._data * u.K

    def average(self, others, weights="tsys", align=True):
        """Return a zero spectrum; frame_aware_average overwrites its data."""
        return _FluxSpec(np.zeros_like(self._data))


def test_nan_policy_any_masks_a_channel_masked_in_one_input():
    """'skip' fills a one-input gap from the other input (the step that
    fakes a line); 'any' NaNs it; unmasked channels are the plain mean."""
    from ohreduce.dysh_compat import frame_aware_average
    # Setup: two equal-weight inputs with different offsets; A masked.
    a = np.full(64, 0.40)                     # session A sits 0.3 K above B
    b = np.full(64, 0.10)
    a[30:33] = np.nan                         # A masked, B not
    # Action: both policies.
    skip = frame_aware_average([_FluxSpec(a), _FluxSpec(b)], nan_policy="skip")
    anyp = frame_aware_average([_FluxSpec(a), _FluxSpec(b)], nan_policy="any")
    # Assert.
    assert np.isclose(skip._data[31], 0.10)   # the offset step that fakes a line
    assert np.isclose(skip._data[10], 0.25)
    assert np.isnan(anyp._data[30:33]).all()
    assert np.isclose(anyp._data[10], 0.25)


def test_nan_policy_rejects_unknown_values():
    """A nan_policy other than 'skip'/'any' is a ValueError."""
    from ohreduce.dysh_compat import frame_aware_average
    # A misspelled policy must raise rather than fall back to "skip".
    with pytest.raises(ValueError):
        frame_aware_average([_FluxSpec(np.ones(64)), _FluxSpec(np.ones(64))],
                            nan_policy="bogus")
