"""Review tests for the analysis layer, fourier.py and diagnostics.py.

Fast, synthetic-data unit tests (no local data tree) written during the
2026-10 code review.  They pin down hand-computable physics:

  * flat-rotation-curve kinematics (R_gal, distance, Omega, Oort A),
  * the optically thin OH column density and its unit chain
    (K km/s -> cm^-2 -> Msun/pc^2), Haslam continuum scaling,
  * the LTE main-line ratios (1667/1665 = 9/5, 1720/1667 = 1/9),
  * the delay axis (us) of the Fourier ripple diagnostic,
  * the exponential scale-height geometry z = d sin(b),
  * NaN-aware smoothing and the injection-window integral,

and document each confirmed review finding with a
``@pytest.mark.xfail(strict=True, reason="review finding: ...")`` test, so
the suite stays green while the bug is open and turns red (XPASS) as soon
as it is fixed -- at which point the marker should be removed.
"""

import types

import numpy as np
import pandas as pd
import pytest

from ohreduce.analysis import kinematics as K

R0 = 8.178  # kpc, kinematics default
V0 = 220.0  # km/s, kinematics default


def _cfg(tmp_path=None, protect_kms=(-130.0, 25.0), positions=("A",)):
    """Duck-typed stand-in for ProjectConfig with only what analysis uses.

    The analysis functions read ``protect_kms``, ``r0_kpc``, ``v0_kms``,
    ``positions`` and ``reduced_dir``; nothing else is needed.
    """
    return types.SimpleNamespace(
        protect_kms=protect_kms,
        r0_kpc=R0,
        v0_kms=V0,
        positions=list(positions),
        reduced_dir=tmp_path,
    )


# ===================================================================
# kinematics
# ===================================================================


def test_rgal_of_v_hand_computed_l90():
    """At l = 90, b = 0 the flat curve gives R = R0 V0 / (V0 + v)."""
    # Hand value: v = -50 km/s -> R = 8.178 * 220 / 170 = 10.5834 kpc.
    R = K.rgal_of_v(np.array([-50.0]), 90.0, 0.0)
    assert R[0] == pytest.approx(R0 * V0 / 170.0, rel=1e-12)


def test_rgal_of_v_latitude_enters_as_cos_b():
    """The LOS projection factor is sin(l) cos(b): check at b = 60 deg."""
    # Setup: at b = 60, s = sin(90) cos(60) = 0.5, so V0 s = 110 km/s.
    v = -20.0
    # Action / assert: R = R0 * 110 / (110 - 20).
    R = K.rgal_of_v(np.array([v]), 90.0, 60.0)
    assert R[0] == pytest.approx(R0 * 110.0 / 90.0, rel=1e-12)


def test_rgal_of_v_beyond_circular_speed_is_nan():
    """|v| larger than V0 sin(l) cos(b) (denominator <= 0) gives NaN."""
    R = K.rgal_of_v(np.array([-230.0]), 90.0, 0.0)
    assert np.isnan(R[0])


def test_dist_of_rgal_anticentre_and_l90():
    """Hand-checkable geometry: l = 180 -> d = R - R0; l = 90 -> Pythagoras."""
    # Anticentre: Sun, GC and cloud are collinear.
    assert K.dist_of_rgal(np.array([12.0]), 180.0, 0.0)[0] == pytest.approx(
        12.0 - R0, rel=1e-12
    )
    # l = 90: right angle at the Sun, d^2 = R^2 - R0^2.
    assert K.dist_of_rgal(np.array([10.0]), 90.0, 0.0)[0] == pytest.approx(
        np.sqrt(100.0 - R0**2), rel=1e-12
    )


def test_dist_of_rgal_divides_by_cos_b():
    """The in-plane distance is converted to LOS distance by 1/cos(b)."""
    d0 = K.dist_of_rgal(np.array([12.0]), 180.0, 0.0)[0]
    d30 = K.dist_of_rgal(np.array([12.0]), 180.0, 30.0)[0]
    assert d30 == pytest.approx(d0 / np.cos(np.radians(30.0)), rel=1e-12)


def test_v_rgal_d_chain_consistent_with_cosine_rule():
    """v -> R -> d reproduces R through R^2 = R0^2 + d^2 - 2 R0 d cos l."""
    # Setup: an outer-Galaxy cloud toward (130, 0).
    glon = 130.0
    R = K.rgal_of_v(np.array([-60.0]), glon, 0.0)[0]
    # Action: its distance.
    d = K.dist_of_rgal(np.array([R]), glon, 0.0)[0]
    # Assert: the cosine rule closes.
    R_back = np.sqrt(R0**2 + d**2 - 2 * R0 * d * np.cos(np.radians(glon)))
    assert R_back == pytest.approx(R, rel=1e-12)


def test_omega_kappa_oort_flat_curve():
    """Flat curve: Omega = V/R, kappa = sqrt(2) Omega, Oort A = Omega / 2."""
    om = K.omega_of_r(10.0)
    assert om == pytest.approx(22.0)
    assert K.kappa_of_r(10.0) == pytest.approx(np.sqrt(2.0) * om)
    assert K.oort_a(10.0) == pytest.approx(om / 2.0)


def test_rgal_of_v_third_quadrant_outer_galaxy():
    """l = 200: R = 12 kpc gas at v = +24 km/s must map back to 12 kpc."""
    # Setup: forward velocity from the (branch-free) inverse.
    v = K.v_of_rgal(12.0, 200.0, 0.0)
    # Action / assert: the round trip should recover R (currently NaN).
    assert K.rgal_of_v(np.array([v]), 200.0, 0.0)[0] == pytest.approx(12.0)


def test_dist_of_rgal_negative_for_forbidden_velocity():
    """v = +5 km/s toward l = 108 has no physical distance -> expect NaN."""
    # Setup: R slightly inside the solar circle (unreachable at l = 108).
    R = K.rgal_of_v(np.array([5.0]), 108.0, 1.0)
    # Action / assert: currently returns -0.71 kpc.
    d = K.dist_of_rgal(R, 108.0, 1.0)
    assert not (d[0] < 0)


def test_kappa_solid_body_is_two_omega():
    """Solid-body rotation (dV/dR = V/R) has kappa = 2 Omega exactly."""
    R = 8.0
    om = K.omega_of_r(R)
    assert K.kappa_of_r(R, dvdr=V0 / R) == pytest.approx(2.0 * om)


# ===================================================================
# columns: OH column density, unit conversions, continuum
# ===================================================================


def test_column_coefficients_and_sigma_conversions():
    """C(1665) = C(1667) * 9/5; Sigma factors match 2 m_H, m_H in Msun/pc^2."""
    from ohreduce.analysis import columns as C

    # Integrated-intensity coefficient (not the tau_0 * FWHM form 2.39e14):
    # first principles from A_1667 = 7.778e-11 s^-1, 16 sublevels, g_u = 5.
    k, h, c = 1.380649e-16, 6.62607e-27, 2.99792458e10
    nu = 1667.35903e6
    c1667 = 8 * np.pi * k * nu**2 / (h * c**3 * 7.778e-11) * 1e5 * 16 / 5
    assert C.C_LINE["OH1667"] == pytest.approx(c1667, rel=0.02)
    # LTE line-strength ratio between the main lines.
    assert C.C_LINE["OH1665"] / C.C_LINE["OH1667"] == pytest.approx(
        9.0 / 5.0, rel=2e-3
    )
    # m_H = 1.6735e-24 g; 1 Msun/pc^2 = 1.98892e33 g / (3.0857e18 cm)^2.
    msun_pc2_g_cm2 = 1.98892e33 / 3.0857e18**2
    assert C.SIG_PER_NH2 == pytest.approx(
        2 * 1.6735e-24 / msun_pc2_g_cm2, rel=1e-3
    )
    assert C.SIG_PER_NHI == pytest.approx(
        1.6735e-24 / msun_pc2_g_cm2, rel=1e-3
    )


def test_channel_table_column_density_hand_calc(monkeypatch, tmp_path):
    """dN(OH) = 2.24e14 Tex/(Tex-Tc) (Ta / eta_mb) dv, summed by hand."""
    from ohreduce import products
    from ohreduce.analysis import columns as C

    # Setup: 1 km/s grid, a 0.1 K box over -70..-61 km/s (10 channels);
    # Tc fixed at 3 K (so Tex/(Tex-Tc) = 5/2) by stubbing the map lookup.
    v = np.arange(-150.0, 51.0, 1.0)
    ta = np.where((v >= -70.0) & (v <= -61.0), 0.1, 0.0)
    monkeypatch.setattr(products, "read_post", lambda *a, **k: (v, ta))
    monkeypatch.setattr(C, "tc_1666", lambda *a, **k: 3.0)

    # Action.
    t = C.channel_table(
        _cfg(tmp_path), "A", lambda n: (108.0, 1.0), haslam_path="unused"
    )

    # Assert: N(OH) = 2.24e14 * 2.5 * (0.1 K / 0.88) * 10 km/s.
    n_oh = 2.24e14 * 2.5 * (0.1 / 0.88) * 10.0
    assert t["dNoh_cm2"].sum() == pytest.approx(n_oh, rel=1e-12)
    # H2 via X(OH) = 1e-7 and the recorded Tc / dv bookkeeping.
    assert t["dNH2_cm2"].sum() == pytest.approx(n_oh / 1e-7, rel=1e-12)
    assert (t["Tc_K"] == 3.0).all() and (t["dv"] == 1.0).all()
    # Default vrange is protect_kms (-130, 25).
    assert t["v_kms"].min() == -130.0 and t["v_kms"].max() == 25.0


def test_tc_1666_scales_haslam_with_cmb(tmp_path):
    """Tc = (T408 - 2.725) (1666/408)^-2.7 + 2.725 on a uniform map."""
    pytest.importorskip("astropy_healpix")
    from astropy.io import fits
    from ohreduce.analysis.columns import tc_1666

    # Setup: tiny NSIDE = 1 (12-pixel) RING map, 30 K everywhere.
    col = fits.Column(name="TEMPERATURE", format="E", array=np.full(12, 30.0))
    hdu = fits.BinTableHDU.from_columns([col])
    hdu.header["NSIDE"] = 1
    hdu.header["ORDERING"] = "RING"
    path = tmp_path / "haslam_tiny.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    # Action / assert.
    want = (30.0 - 2.725) * (1666.0 / 408.0) ** -2.7 + 2.725
    assert tc_1666(108.0, 1.0, path) == pytest.approx(want, rel=1e-6)


def test_binned_profile_sums_by_radius():
    """Channels are summed into R bins; NaN/out-of-range R is dropped."""
    from ohreduce.analysis.columns import binned_profile

    # Setup: two channels in [8, 10), one in [10, 12), one NaN, one at 30.
    t = pd.DataFrame(
        dict(
            name="A",
            b=2.0,
            R_kpc=[8.5, 9.5, 10.5, np.nan, 30.0],
            dN=[1.0, 2.0, 4.0, 100.0, 100.0],
        )
    )
    # Action.
    out = binned_profile([t], "dN", np.array([8.0, 10.0, 12.0]))
    # Assert: two rows with the expected mid-radii and sums.
    assert list(out["R_mid"]) == [9.0, 11.0]
    assert list(out["N_cm2"]) == [3.0, 4.0]


# ===================================================================
# ratios: LTE expectations on synthetic spectra
# ===================================================================


def _lte_reader(amps):
    """read_post stub: Gaussian at -60 km/s, peak amps[line] K, 1 km/s grid.

    A tiny alternating +/-1e-5 K pattern gives a non-zero off-window rms.
    """
    v = np.arange(-200.0, 101.0, 1.0)
    shape = np.exp(-0.5 * ((v + 60.0) / 5.0) ** 2)
    jitter = 1e-5 * (-1.0) ** np.arange(v.size)

    def read_post(cfg, name, line, *a, **k):
        return v, amps[line] * shape + jitter

    return read_post


def test_peak_ratios_lte_values(monkeypatch, tmp_path):
    """Thin LTE spectra give T65/T67 = 5/9 = 0.56 and T20/T67 = 1/9 = 0.11."""
    from ohreduce import products
    from ohreduce.analysis.ratios import peak_ratios

    # Setup: 1667 : 1665 : 1720 = 9 : 5 : 1 (in units of 0.1 K).
    monkeypatch.setattr(
        products,
        "read_post",
        _lte_reader({"OH1667": 0.9, "OH1665": 0.5, "OH1720": 0.1}),
    )
    # Action.
    df = peak_ratios(_cfg(tmp_path))
    # Assert: peak found at -60 km/s and both ratios at their LTE values.
    assert df["vpk"].iloc[0] == pytest.approx(-60.0)
    assert df["r_65_67"].iloc[0] == pytest.approx(0.56)
    assert df["r_20_67"].iloc[0] == pytest.approx(0.11)
    assert (tmp_path / "line_ratios.csv").exists()


def test_ratio_vs_rgal_recovers_lte_9_over_5(monkeypatch, tmp_path):
    """Integrated W67/W65 per R_gal bin equals LTE_RATIO = 1.8."""
    from ohreduce import products
    from ohreduce.analysis import ratios

    # Setup: same 9:5 main-line spectra toward (108, +1).
    monkeypatch.setattr(
        products, "read_post", _lte_reader({"OH1667": 0.9, "OH1665": 0.5})
    )
    # Action.
    df = ratios.ratio_vs_rgal(_cfg(tmp_path), lambda n: (108.0, 1.0))
    # Assert: at least one detected bin, every ratio is 9/5.
    assert len(df) > 0
    assert np.allclose(df["ratio"], ratios.LTE_RATIO, rtol=1e-3)


@pytest.mark.xfail(
    strict=True,
    reason="review finding D-R7: ratios._smooth "
    "zero-fills NaNs, biasing smoothed values near flags",
)
def test_ratios_smooth_is_nan_aware():
    """A flat 1 K spectrum with one NaN should still smooth to 1 K."""
    from ohreduce.analysis.ratios import _smooth

    y = np.ones(30)
    y[15] = np.nan
    s = _smooth(y, 5)
    # Neighbours of the flagged channel currently read 0.8 K.
    assert np.allclose(s[5:13], 1.0) and np.allclose(s[13:18], 1.0)


# ===================================================================
# fourier: delay axis units
# ===================================================================


def test_delay_axis_units_and_amplitude():
    """A 1.25 MHz-period ripple appears at tau = 0.8 us with its amplitude.

    Delay (us) is 1 / period (MHz); the PSD -> amplitude conversion should
    return the semi-amplitude (3 mK) even with a masked 2 MHz gap.  Over
    this 10 MHz band (8 ripple cycles) the order-5 detrend and the masked
    gap absorb ~5-7% of the amplitude, hence the 10% tolerance (on the
    16 MHz band of test_fourier.py the recovery is ~99%).
    """
    from ohreduce.fourier import delay_spectrum_arrays

    # Setup: noiseless ripple on a 1662-1672 MHz axis (Hz), phase 0.7 rad,
    # with the central 2 MHz masked as a "line window".
    f = np.linspace(1.662e9, 1.672e9, 3000)
    y = 0.003 * np.cos(2 * np.pi * f / 1.25e6 + 0.7)
    mask = np.abs(f - 1.667e9) > 1e6
    # Action.
    tau, amp = delay_spectrum_arrays(f, y, mask)
    # Assert: peak delay within two grid steps, amplitude to 10%.
    k = int(np.argmax(amp))
    assert tau[k] == pytest.approx(0.8, abs=2 * (tau[1] - tau[0]))
    assert amp[k] == pytest.approx(0.003, rel=0.10)


def test_find_ripples_separates_two_runs():
    """Two separate above-threshold runs give two peaks at their maxima."""
    from ohreduce.fourier import find_ripples

    # Setup: flat floor with tiny jitter and two bumps.
    tau = np.linspace(0.05, 3.0, 300)
    amp = 1e-4 * (1 + 0.01 * np.sin(np.arange(300)))
    amp[100:104] = [1e-3, 3e-3, 2e-3, 1e-3]
    amp[200:202] = [2e-3, 1e-3]
    # Action / assert.
    peaks = find_ripples(tau, amp, nsigma=5.0)
    assert [p[0] for p in peaks] == [tau[101], tau[200]]


def test_harmonic_filter_refuses_slow_delays():
    """Delays below MIN_NOTCH_DELAY_US are skipped: data returned as a copy."""
    from ohreduce.fourier import harmonic_filter

    f = np.linspace(1.662e9, 1.672e9, 500)
    y = np.cos(np.arange(500.0))
    yf, model, used = harmonic_filter(f, y, np.ones(500, bool), [0.2])
    assert used == [] and np.array_equal(yf, y) and not model.any()
    assert yf is not y


# ===================================================================
# scale height: z = d sin(b) geometry
# ===================================================================


def test_scaleheight_recovers_known_h(monkeypatch, tmp_path):
    """W(b) built as W0 exp(-d sin(b) / h) gives back h = 250 pc."""
    from ohreduce import products
    from ohreduce.analysis import scaleheight as S

    # Setup: window (-100, -60) km/s toward l = 108 -> one distance d.
    cfg = _cfg(tmp_path, positions=("108+1", "108+2", "108+4", "108+5"))
    d, _ = S.window_distance(cfg, -100.0, -60.0)
    h_true = 250.0
    v = np.arange(-200.0, 151.0, 1.0)
    jitter = 1e-5 * (-1.0) ** np.arange(v.size)

    def amp(name):
        # Box height so W falls exponentially with z = d sin(b) (pc).
        b = float(name.split("+")[1])
        return 0.01 * np.exp(-d * 1e3 * np.sin(np.radians(b)) / h_true)

    def read_post(cfg_, name, *a, **k):
        return v, np.where((v >= -100) & (v <= -60), amp(name), 0.0) + jitter

    def hi_loader(name):
        return pd.DataFrame(
            {
                "v_lsr_kms": v,
                "Tb_K": 100 * amp(name) * ((v >= -100) & (v <= -60)),
            }
        )

    monkeypatch.setattr(products, "read_post", read_post)
    # Action.
    res = S.run(
        cfg,
        hi_loader,
        lambda n: (108.0, float(n.split("+")[1])),
        windows={"w": (-100.0, -60.0)},
    )["w"]
    # Assert: z uses d sin(b), the run is monotonic and both fits find h.
    assert np.allclose(res["z"], d * 1e3 * np.sin(np.radians([1, 2, 4, 5])))
    assert res["monotonic"]
    assert res["h"] == pytest.approx(h_true, rel=1e-3)
    assert res["h_hi"] == pytest.approx(h_true, rel=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="review finding D-R4: a single position "
    "passes the vacuous monotonic test and curve_fit raises",
)
def test_scaleheight_single_position_does_not_crash(monkeypatch, tmp_path):
    """run() with one position should report, not raise."""
    from ohreduce import products
    from ohreduce.analysis import scaleheight as S

    v = np.arange(-200.0, 151.0, 1.0)
    y = np.where((v > -100) & (v < -60), 0.01, 0.0) + 1e-5
    monkeypatch.setattr(products, "read_post", lambda *a, **k: (v, y))
    hi = pd.DataFrame({"v_lsr_kms": v, "Tb_K": np.ones_like(v)})
    S.run(
        _cfg(tmp_path), lambda n: hi, lambda n: (108.0, 2.0), positions=["A"]
    )


# ===================================================================
# terminal / decompose / diagnostics helpers
# ===================================================================


def test_boxsmooth_ignores_nans():
    """boxsmooth averages only finite channels; all-NaN windows stay NaN."""
    from ohreduce.analysis.terminal import boxsmooth

    # Setup: flat 2 K with one NaN, and a fully blank stretch.
    y = np.full(20, 2.0)
    y[5] = np.nan
    y[12:18] = np.nan
    # Action: width-3 boxcar.
    s = boxsmooth(y, 3)
    # Assert: neighbours of the single NaN keep 2 K; the blank core is NaN.
    assert np.allclose(s[3:8], 2.0)
    assert np.isnan(s[14]) and np.isnan(s[15])


def test_default_off_kms_custom_pad():
    """default_off_kms pads protect_kms by an arbitrary (lo, hi) guard."""
    from ohreduce.analysis import default_off_kms

    assert default_off_kms(
        _cfg(protect_kms=(-10.0, 40.0)), pad=(5.0, 7.0)
    ) == (-15.0, 47.0)


# Was an xfail for review finding D-R1 (np.std noise went NaN); fixed
# 2026-10-15 by switching load_oh to mad_sigma.
def test_load_oh_noise_nan_in_offline_channel(monkeypatch):
    """A single flagged channel far from the window must not void the noise."""
    from ohreduce import products
    from ohreduce.analysis.decompose import load_oh

    v = np.arange(-200.0, 151.0, 1.0)
    t = 0.001 * np.cos(v)
    t[5] = np.nan  # v = -195 km/s, off-line
    monkeypatch.setattr(products, "read_post", lambda *a, **k: (v, t))
    _, _, noise = load_oh(_cfg(), "A")
    assert np.isfinite(noise)


def test_w_win_holds_98_percent_of_default_injection():
    """Documents finding D-R9: perfect recovery reads 0.981 with W_WIN."""
    from ohreduce import diagnostics as D

    # Setup: the default injected Gaussian, sampled at 0.1 km/s.
    v = np.arange(-300.0, 200.0, 0.1)
    sig = D.INJ_FWHM / 2.3548
    g = D.INJ_AMP_K * np.exp(-0.5 * ((v - D.INJ_V0) / sig) ** 2)
    w_true = D.INJ_AMP_K * sig * np.sqrt(2 * np.pi)
    # Action / assert: windowed area / full area = erf(2.355 / sqrt 2).
    assert D._w(v, g) / w_true == pytest.approx(0.9815, abs=1e-3)


def test_diagnostics_exports_orders():
    """The AGBT19A_484 caller needs ohreduce.diagnostics.ORDERS."""
    from ohreduce import diagnostics

    assert list(diagnostics.ORDERS) == list(range(1, 9))


@pytest.mark.xfail(
    strict=True,
    reason="review finding D-R8: "
    "plot_baseline_study has colours only for default lambdas",
)
def test_plot_baseline_study_accepts_custom_lambda():
    """A lambda outside the four defaults should still plot."""
    pytest.importorskip("matplotlib")
    from ohreduce.diagnostics import plot_baseline_study

    df = pd.DataFrame(
        dict(
            lam=[0.5, 0.5],
            order=[1, 2],
            recovery=[1.0, 1.0],
            rms_off_mK=[1.0, 1.0],
        )
    )
    plot_baseline_study(df)


def test_dist_of_rgal_zero_velocity_is_local_gas():
    """v = 0 at 90 < l < 270 is R = R0, d = 0: zero, not NaN or negative."""
    # Dense grid: at about a third of these longitudes the far root rounds
    # to ~ -1e-12 kpc, which must not become NaN.
    glon = np.linspace(90.5, 269.5, 2001)
    R = np.array([K.rgal_of_v(np.array([0.0]), li, 3.0)[0] for li in glon])
    d = K.dist_of_rgal(R, glon, 3.0)
    assert np.all(np.isfinite(d)) and np.allclose(d, 0.0, atol=1e-9)


def test_rgal_of_v_fourth_quadrant_round_trip():
    """l = 300 (sin l < 0): outer-Galaxy gas at R = 11 kpc round-trips."""
    v = K.v_of_rgal(11.0, 300.0, 1.0)
    R = K.rgal_of_v(np.array([v]), 300.0, 1.0)[0]
    assert R == pytest.approx(11.0)
    assert K.dist_of_rgal(np.array([R]), 300.0, 1.0)[0] > 0


def test_channel_table_rejects_old_multiplier_convention(
    monkeypatch, tmp_path
):
    """eta_mb is an efficiency (Ta is divided by it); the pre-2026-12-17
    multiplier 1.05 must fail loudly, not give columns 17% too low."""
    from ohreduce import products
    from ohreduce.analysis import columns as C

    v = np.arange(-150.0, 51.0, 1.0)
    monkeypatch.setattr(products, "read_post", lambda *a, **k: (v, 0.0 * v))
    monkeypatch.setattr(C, "tc_1666", lambda *a, **k: 3.0)
    assert C.ETA_MB == 0.88
    with pytest.raises(ValueError, match="efficiency"):
        C.channel_table(
            _cfg(tmp_path),
            "A",
            lambda n: (108.0, 1.0),
            eta_mb=1.05,
            haslam_path="unused",
        )
