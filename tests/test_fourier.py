"""Unit tests for ohreduce.fourier on a synthetic 16 MHz band.

Pins down that (1) the Lomb-Scargle delay spectrum puts a synthetic
cosine ripple at the right delay (us) and find_ripples reports it,
(2) harmonic_filter removes such a ripple, and (3) harmonic_filter does
not eat signal inside the protected (mask=False) window.
"""
import numpy as np
from ohreduce.fourier import delay_spectrum_arrays, find_ripples, harmonic_filter

# Fixed seed so the noise realisation (and the tests) are deterministic;
# F is a 4096-channel axis in Hz around the OH main lines.
RNG = np.random.default_rng(7)
F = np.linspace(1.657e9, 1.673e9, 4096)          # 16 MHz band


def test_delay_spectrum_finds_synthetic_ripple():
    """A 4 mK ripple at 0.64 us is found within 0.05 us of the truth."""
    # Setup: ripple cos(2 pi f tau) (f in Hz, tau in s) plus 0.5 mK noise.
    tau_true = 0.64e-6                            # 0.64 us -> 1.56 MHz period
    y = 0.004 * np.cos(2 * np.pi * F * tau_true) + RNG.normal(0, 5e-4, F.size)
    mask = np.ones(F.size, bool)                  # all channels line-free
    # Action: periodogram, then peak finding at 5 sigma.
    tau, amp = delay_spectrum_arrays(F, y, mask)
    peaks = find_ripples(tau, amp, nsigma=5.0)
    # find_ripples returns (tau_us, amp) tuples, not bare floats (verbatim
    # source return shape); unpack the delay component.
    assert any(abs(p[0] - 0.64) < 0.05 for p in peaks)


def test_harmonic_filter_removes_ripple():
    """Notching the known delay removes most of the ripple variance."""
    # Setup: same ripple + noise, every channel line-free.
    tau_true = 0.64e-6
    ripple = 0.004 * np.cos(2 * np.pi * F * tau_true)
    y = ripple + RNG.normal(0, 5e-4, F.size)
    mask = np.ones(F.size, bool)
    # Action / assert: rms falls by more than 2x (ripple rms 2.8 mK vs
    # noise 0.5 mK, so a working notch leaves ~noise only).
    yf, amps, delays = harmonic_filter(F, y, mask, [0.64])
    assert np.std(yf) < 0.5 * np.std(y)


def test_harmonic_filter_protects_masked_signal():
    """Injected Gaussian inside the protected (mask=False) region survives."""
    # Setup: 5 mK Gaussian (sigma 0.4 MHz) at 1665 MHz inside a +/-2 MHz
    # protected region; no ripple at all, so any change is leakage.
    sig = 0.005 * np.exp(-((F - 1.665e9) ** 2) / (2 * (4e5) ** 2))
    y = sig + RNG.normal(0, 5e-4, F.size)
    mask = np.abs(F - 1.665e9) > 2e6              # protect +/-2 MHz
    # Action: notch 0.64 us anyway.
    yf, *_ = harmonic_filter(F, y, mask, [0.64])
    # Assert: the filtered-minus-noise area in the protected region equals
    # the injected area to 2% (integrated over frequency).
    prot = ~mask
    w_in = np.trapezoid(sig[prot], F[prot])
    w_out = np.trapezoid((yf - (y - sig))[prot], F[prot])
    assert abs(w_out / w_in - 1.0) < 0.02         # >=98% recovery
