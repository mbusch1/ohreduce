"""
Molecular/atomic surface mass density vs galactocentric radius.

Usage::

    from ohreduce.analysis import columns

    def name_to_galactic(name):                   # project-specific
        l, b = name.split("+")
        return float(l), float(b)

    t = columns.channel_table(
        cfg, "108+1", name_to_galactic,
        haslam_path="haslam408_dsds_Remazeilles2014_ns2048.fits")
    t[["v_kms", "R_kpc", "d_kpc", "dNH2_cm2"]]       # one row per channel
    summary = columns.surface_density_summary(
        cfg, name_to_galactic, hi_loader=load_hi,    # optional HI / CO loaders
        haslam_path="haslam408_dsds_Remazeilles2014_ns2048.fits")
    # also writes reduced_dir/surface_density_vs_Rgal.csv

Extracted verbatim (arithmetic unchanged) from the AGBT19A_484 project's
``reduction/surfdens.py``.  Method (Busch et al. 2021 style, outer galaxy
so kinematic distances are single-valued):

  * flat rotation curve (``cfg.r0_kpc``, ``cfg.v0_kms``):
        R(v) = R0 V0 sin(l)cos(b) / (V0 sin(l)cos(b) + v)
  * OH -> H2:  dN(OH)/dv = C_1667 [Tex/(Tex-Tc)] Ta   (per km/s), then
        N(H2) = N(OH) / X_OH,  X_OH = 1e-7   (Busch+2021)
    Tc = Haslam 408 MHz scaled to 1666 MHz with beta=-2.7 + CMB, exactly as
    the Eos pipeline; Tex = 5 K fiducial.
  * CO -> H2:  N(H2) = X_CO W(CO),  X_CO = 2e20 cm^-2 (K km/s)^-1
  * HI:        N(HI) = 1.82e18 W(HI)  (optically thin)
  * mass surface densities include no He correction (multiply by 1.36 for
    total gas); Sigma quoted is the LINE-OF-SIGHT column in each R bin
    converted to Msun/pc^2, plus a first-order face-on estimate
    Sigma_faceon = Sigma_los * sin|b| (valid only if the sightline crosses
    the full gas layer inside the bin -- treat as indicative at b=1-5 deg).

Two things that were module-level project state in the source become
explicit injected parameters here (no module-level project state, and two
projects must be usable in one session):

  * ``name_to_galactic``: a callable ``name -> (l_deg, b_deg)``.  In the
    AGBT19A_484 project this parses names like ``"108+1"``; it stays a
    project extra (not a ``ProjectConfig`` field) because the name format
    is project-specific, so callers pass their own function.
  * ``haslam_path``: the filesystem path to the Haslam 408 MHz map used by
    ``tc_1666``.  The source hardcoded
    ``Path.home() / "haslam408_dsds_Remazeilles2014_ns2048.fits"``;
    projects should pass that same path explicitly (it is not baked into
    this module so the library stays project-independent).
  * ``loader`` (in ``channel_table_external``) and ``hi_loader`` /
    ``co_loader`` (in ``surface_density_summary``): callables
    ``name -> DataFrame`` that replace the source's direct
    ``C.HI_DIR`` / ``C.CO_DIR`` CSV reads (HI4PI / FCRAO extraction is
    per-project I/O).  When a loader is omitted in
    ``surface_density_summary`` that tracer is skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import products

# Column-density coefficients, cm^-2 (K km/s)^-1.
# Optically thin OH: N(OH) = C Tex Int(tau dv) with C(1667) = 2.24e14
# cm^-2 K^-1 (km/s)^-1; C(1665) = C(1667) * 9/5 because the 1665 line
# is 5/9 as strong in LTE.  With Ta = (Tex - Tc) tau (thin), Tex Int(tau
# dv) = Tex/(Tex - Tc) Int(Ta dv), which is how channel_table uses them.
# Value: Liszt & Lucas 1996 (A&A 314, 917), the standard citation.
# CORRECTED 2026-11-27 (was 2.39e14 / 4.30e14): 2.39e14 is the coefficient
# of N = 2.39e14 Tex tau_0 dV_FWHM (Dawson+2014, Nguyen+2018), i.e. it
# multiplies the PEAK optical depth times the FWHM of a Gaussian.  For an
# integral, divide by sqrt(pi/(4 ln 2)) = 1.0645: 2.39e14 / 1.0645 = 2.245e14.
# First principles (A_1667 = 7.778e-11 s^-1, 16 ground-state sublevels,
# g_u = 5, high-Tex LTE, Rayleigh-Jeans) give 2.22e14.  All N(OH) from this
# module were ~6% too high before the fix.
C_LINE = {"OH1667": 2.24e14, "OH1665": 4.032e14}
X_OH = 1.0e-7  # N(OH)/N(H2)
X_CO = 2.0e20  # cm^-2 (K km/s)^-1
C_HI = 1.82e18  # cm^-2 (K km/s)^-1
TEX_K = 5.0  # fiducial OH excitation temperature
#: GBT main-beam efficiency at 18-21 cm (Boothroyd et al. 2011, A&A 536, A81:
#: eta_mb = 0.88, aperture efficiency 0.65).  Tmb = Ta / ETA_MB.
ETA_MB = 0.88

# N -> Sigma conversions (no He): Msun/pc^2 per cm^-2
# (2 m_H = 3.347e-24 g; 1 Msun/pc^2 = 2.089e-4 g/cm^2; ratio 1.602e-20.)
SIG_PER_NH2 = 1.601e-20  # 2 m_H
SIG_PER_NHI = 0.8005e-20  # 1 m_H


def tc_1666(l, b, haslam_path, beta=-2.7, nu_mhz=1666.0):  # noqa: E741
    """Continuum at the OH frequency from Haslam 408 MHz (Eos continuum.py).

    ``haslam_path`` is the path to the Haslam 408 MHz HEALPix FITS map;
    the AGBT19A_484 project passes
    ``Path.home() / "haslam408_dsds_Remazeilles2014_ns2048.fits"``.

    Parameters: ``l``, ``b`` Galactic coordinates (deg, scalars);
    ``beta`` synchrotron temperature spectral index; ``nu_mhz`` target
    frequency (MHz).  Returns the continuum brightness temperature Tc (K)
    at ``nu_mhz``: Tc = (T408 - 2.725) (nu/408)^beta + 2.725, i.e. the
    map value minus the CMB is scaled as synchrotron and the CMB added
    back.  Nearest-pixel lookup (no beam matching).  Needs the optional
    ``astropy_healpix`` package.
    """
    # The map path is mandatory (project-independent library).
    if haslam_path is None:
        raise ValueError("haslam_path is required (Haslam 408 MHz map FITS)")
    # Heavy/optional imports kept local so the module imports headless.
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits as _fits
    from astropy_healpix import HEALPix

    # Read the HEALPix table and its pixelisation metadata.
    with _fits.open(haslam_path) as hdul:
        data = hdul[1].data["TEMPERATURE"].ravel()
        nside = hdul[1].header["NSIDE"]
        order = hdul[1].header.get("ORDERING", "RING").strip().upper()
    # Nearest HEALPix pixel to (l, b).
    hp = HEALPix(
        nside=nside,
        order="ring" if order == "RING" else "nested",
        frame="galactic",
    )
    idx = hp.skycoord_to_healpix(
        SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic")
    )
    t408 = float(data[idx])
    # Power-law scaling of the non-CMB part from 408 MHz to nu_mhz.
    return (t408 - 2.725) * (nu_mhz / 408.0) ** beta + 2.725


def channel_table(
    cfg,
    name,
    name_to_galactic,
    line="OH1667",
    pol="II",
    vrange=None,
    tex=TEX_K,
    eta_mb=ETA_MB,
    haslam_path=None,
):
    """Per-channel R_gal, d, dN(OH), dN(H2) for one position/line.

    Reads the 1 km/s postbaseline product (``products.read_post``,
    kms1=True) and, for every channel in ``vrange`` (km/s, default
    ``cfg.protect_kms``), computes

        Tmb    = Ta / eta_mb                                     [K]
        dN(OH) = C_LINE[line] * Tex/(Tex - Tc) * Tmb * dv        [cm^-2]
        dN(H2) = dN(OH) / X_OH                                   [cm^-2]
        R      = kinematics.rgal_of_v(v, l, b)                   [kpc]
        d      = kinematics.dist_of_rgal(R, l, b)                [kpc]

    with Tc from ``tc_1666`` and Tex = ``tex`` (K).  ``name_to_galactic``
    maps the position name to (l, b) in deg.  Returns one DataFrame row
    per channel (columns name, l, b, v_kms, Ta_K, R_kpc, d_kpc,
    dNoh_cm2, dNH2_cm2, dv, Tc_K).

    ``eta_mb`` is the main-beam efficiency itself (default 0.88, Boothroyd et
    al. 2011); Ta is DIVIDED by it.  Until 2026-12-17 this argument was a
    multiplier (default 1.05 ~ 1/0.95); a value > 1 is that old convention and
    raises ValueError.  Gotchas (review finding D-R3): Tex/(Tex - Tc) blows up
    or flips sign if Tc >= Tex (inner-Galaxy plane).  Positive-velocity
    channels in the second quadrant get R < R0 and d_kpc = NaN (no physical
    distance).
    """
    if not 0.0 < eta_mb <= 1.0:
        raise ValueError(
            f"eta_mb={eta_mb} is not an efficiency: channel_table now DIVIDES "
            "Ta by "
            "eta_mb (default 0.88, Boothroyd et al. 2011). Before 2026-12-17 "
            "it "
            "multiplied by eta_mb (1.05 ~ 1/0.95); pass the efficiency "
            "instead."
        )
    # The continuum map is required for Tc.
    if haslam_path is None:
        raise ValueError("haslam_path is required (Haslam 408 MHz map FITS)")
    from .kinematics import rgal_of_v, dist_of_rgal

    l, b = name_to_galactic(name)
    v, ta = products.read_post(cfg, name, line, pol)
    # Restrict to the science (protected) window by default.
    if vrange is None:
        vrange = cfg.protect_kms
    sel = (v >= vrange[0]) & (v <= vrange[1])
    v, ta = v[sel], ta[sel]
    # Channel width (km/s); positive because products are v-ascending.
    dv = float(np.median(np.diff(v)))
    tc = tc_1666(l, b, haslam_path)
    # Ta -> Tmb: divide by the main-beam efficiency.
    tmb = ta / eta_mb
    dNoh = C_LINE[line] * (tex / (tex - tc)) * tmb * dv  # cm^-2 per channel
    # Kinematic radius and distance of every channel (flat curve).
    R = rgal_of_v(v, l, b, cfg.r0_kpc, cfg.v0_kms)
    d = dist_of_rgal(R, l, b, cfg.r0_kpc)
    return pd.DataFrame(
        dict(
            name=name,
            l=l,
            b=b,
            v_kms=v,
            Ta_K=ta,
            R_kpc=R,
            d_kpc=d,
            dNoh_cm2=dNoh,
            dNH2_cm2=dNoh / X_OH,
            dv=dv,
            Tc_K=tc,
        )
    )


def channel_table_external(
    cfg, name, loader, name_to_galactic, tracer="HI", vrange=None
):
    """Per-channel R_gal and dN for an externally-loaded tracer (HI or CO).

    ``loader(name) -> DataFrame`` replaces the source's direct
    ``C.HI_DIR`` / ``C.CO_DIR`` CSV read; it must return columns
    ``v_lsr_kms`` and ``Tb_K`` (HI) or ``Tmb_K`` (CO).

    Optically thin conversions: HI dN(HI) = 1.82e18 Tb dv; CO
    dN(H2) = X_CO Tmb dv with X_CO = 2e20 cm^-2 (K km/s)^-1.  Any
    ``tracer`` other than "HI" is treated as CO.  Returns a DataFrame
    with name, l, b, v_kms, T_K, R_kpc, dv and ``dNHI_cm2`` (HI) or
    ``dNH2_cm2`` (CO), one row per finite channel in ``vrange`` (km/s,
    default ``cfg.protect_kms``), sorted by velocity.  No distance column.
    """
    from .kinematics import rgal_of_v

    l, b = name_to_galactic(name)
    df = loader(name)
    # Pick the brightness column and conversion factor per tracer.
    if tracer == "HI":
        v, t = df["v_lsr_kms"].values, df["Tb_K"].values
        coeff, col = C_HI, "dNHI_cm2"
    else:
        v, t = df["v_lsr_kms"].values, df["Tmb_K"].values
        coeff, col = X_CO, "dNH2_cm2"
    # No range given: integrate over the project's protected science window.
    if vrange is None:
        vrange = cfg.protect_kms
    # Window crop, dropping blanked channels; then sort ascending so dv
    # is positive whatever the loader's channel order.
    sel = (v >= vrange[0]) & (v <= vrange[1]) & np.isfinite(t)
    v, t = v[sel], t[sel]
    srt = np.argsort(v)
    v, t = v[srt], t[srt]
    dv = float(np.median(np.diff(v)))
    R = rgal_of_v(v, l, b, cfg.r0_kpc, cfg.v0_kms)
    out = pd.DataFrame(
        dict(name=name, l=l, b=b, v_kms=v, T_K=t, R_kpc=R, dv=dv)
    )
    out[col] = coeff * t * dv
    return out


def binned_profile(tables, ncol, rbins):
    """Sum per-channel columns into R_gal bins; returns per-position rows.

    ``tables`` is an iterable of per-channel DataFrames (from
    ``channel_table`` / ``channel_table_external``), ``ncol`` the column
    to sum (cm^-2 per channel), ``rbins`` the bin EDGES in kpc.  Returns a
    DataFrame with one row per (position, non-empty bin): name, b, R_mid
    (kpc) and N_cm2 (NaN-skipping sum, cm^-2).  Channels with NaN R or R
    outside [rbins[0], rbins[-1]) are dropped.
    """
    rows = []
    # One position (one table) at a time.
    for t in tables:
        name = t["name"].iloc[0]
        b = t["b"].iloc[0]
        # Bin index per channel; NaN or out-of-range R lands at -1 or
        # len(rbins) - 1, outside the loop below, so it is ignored.
        idx = np.digitize(t["R_kpc"].values, rbins) - 1
        # One output row per non-empty R_gal bin for this position.
        for i in range(len(rbins) - 1):
            m = idx == i
            # Empty bins produce no row (not a zero row).
            if not m.any():
                continue
            N = float(np.nansum(t.loc[m, ncol]))
            rows.append(
                dict(
                    name=name,
                    b=b,
                    R_mid=0.5 * (rbins[i] + rbins[i + 1]),
                    N_cm2=N,
                )
            )
    return pd.DataFrame(rows)


def surface_density_summary(
    cfg,
    name_to_galactic,
    rbins=None,
    line="OH1667",
    pol="II",
    hi_loader=None,
    co_loader=None,
    haslam_path=None,
):
    """Sigma vs R_gal for OH-H2, and (when loaders given) CO-H2 and HI.

    A tracer is skipped entirely when its loader is ``None`` (HI4PI / FCRAO
    extraction is per-project I/O, so a project without one of these
    products simply omits the corresponding loader).

    For every position in ``cfg.positions`` builds the per-channel tables,
    bins N(H2) or N(HI) in R_gal (``rbins`` edges in kpc, default 8..26
    kpc in 2 kpc steps), and converts to mass surface density:
    ``Sigma_los_Msun_pc2`` = N * m (no He) and ``Sigma_faceon_Msun_pc2`` =
    Sigma_los * |sin b| (first-order deprojection, see module docstring).
    Returns the concatenated table with a ``tracer`` column ("OH-H2",
    "HI", "CO-H2") and writes ``cfg.reduced_dir/surface_density_vs_Rgal.csv``.
    """
    # No bins given: 8..26 kpc edges in 2 kpc steps.
    if rbins is None:
        rbins = np.arange(8.0, 28.0, 2.0)
    # (binned table, Msun/pc^2 per cm^-2) pairs, one per tracer.
    frames = []
    # OH -> H2 is always computed.
    oh = binned_profile(
        [
            channel_table(
                cfg, n, name_to_galactic, line, pol, haslam_path=haslam_path
            )
            for n in cfg.positions
        ],
        "dNH2_cm2",
        rbins,
    )
    frames.append((oh, SIG_PER_NH2))
    # Optional comparison tracers.
    if hi_loader is not None:
        hi = binned_profile(
            [
                channel_table_external(
                    cfg, n, hi_loader, name_to_galactic, "HI"
                )
                for n in cfg.positions
            ],
            "dNHI_cm2",
            rbins,
        )
        frames.append((hi, SIG_PER_NHI))
    # CO is converted to N(H2) via X_CO, so it shares the H2 mass factor.
    if co_loader is not None:
        co = binned_profile(
            [
                channel_table_external(
                    cfg, n, co_loader, name_to_galactic, "CO"
                )
                for n in cfg.positions
            ],
            "dNH2_cm2",
            rbins,
        )
        frames.append((co, SIG_PER_NH2))
    # Column -> mass surface density, line-of-sight and face-on.
    for df, conv in frames:
        df["Sigma_los_Msun_pc2"] = df["N_cm2"] * conv
        df["Sigma_faceon_Msun_pc2"] = df["Sigma_los_Msun_pc2"] * np.abs(
            np.sin(np.radians(df["b"]))
        )
    # Label rows by tracer before stacking.
    oh["tracer"] = "OH-H2"
    # Only tag the comparison tables that were actually built above.
    if hi_loader is not None:
        hi["tracer"] = "HI"
    # Same for CO (the name `co` only exists when a CO loader was given).
    if co_loader is not None:
        co["tracer"] = "CO-H2"
    allp = pd.concat([df for df, _ in frames], ignore_index=True)
    allp.to_csv(cfg.reduced_dir / "surface_density_vs_Rgal.csv", index=False)
    return allp
