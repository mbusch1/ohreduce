"""Tests for ohreduce.analysis.beam (target-beam spectra from ancillary
cubes)."""

import numpy as np
import pytest
from astropy.io import fits

from ohreduce.analysis.beam import beam_spectrum, pixel_spectrum

L0, B0 = 4.0, 5.0  # field centre (Galactic deg)


def _cube(
    tmp_path,
    data_fn,
    *,
    cdelt_arcmin=0.15,
    n=200,
    beam_arcmin=0.5,
    proj="CAR",
    crval3=-180000.0,
    cunit3=True,
    galactic=True,
    name="cube.fits",
    offset=(0.0, 0.0),
    radesys=None,
):
    """Synthetic (v, y, x) cube on a GLON/GLAT (or RA/Dec) grid;
    data_fn(dx_arcmin, dy_arcmin) -> map."""
    nv = 5
    h = fits.Header()
    if galactic:
        h["CTYPE1"], h["CTYPE2"] = f"GLON-{proj}", f"GLAT-{proj}"
        h["CRVAL1"], h["CRVAL2"] = L0 + offset[0], B0 + offset[1]
    else:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        c = SkyCoord(L0 * u.deg, B0 * u.deg, frame="galactic").icrs
        h["CTYPE1"], h["CTYPE2"] = f"RA---{proj}", f"DEC--{proj}"
        h["CRVAL1"], h["CRVAL2"] = c.ra.deg, c.dec.deg
        if radesys:
            h["RADESYS"], h["EQUINOX"] = radesys, 2000.0
    h["CRPIX1"] = h["CRPIX2"] = (n + 1) / 2
    h["CDELT1"], h["CDELT2"] = -cdelt_arcmin / 60, cdelt_arcmin / 60
    h["CTYPE3"], h["CRVAL3"], h["CRPIX3"], h["CDELT3"] = (
        "VRAD",
        crval3,
        1.0,
        1000.0,
    )
    if cunit3:
        h["CUNIT3"] = "m/s"
    h["BMAJ"] = h["BMIN"] = beam_arcmin / 60
    h["OBJECT"] = "TEST"
    yy, xx = np.mgrid[:n, :n]
    dx = (
        xx - (n - 1) / 2
    ) * cdelt_arcmin  # arcmin; CDELT1 < 0, so +x points to -l
    dy = (yy - (n - 1) / 2) * cdelt_arcmin
    m = data_fn(dx, dy)
    cube = np.repeat(m[None], nv, axis=0).astype("f4")
    p = tmp_path / name
    fits.PrimaryHDU(cube, h).writeto(p)
    return p


def test_uniform_cube_returns_value(tmp_path):
    p = _cube(tmp_path, lambda x, y: np.full_like(x, 2.0))
    s = beam_spectrum(p, L0, B0, 7.6)
    assert np.allclose(s.T, 2.0, rtol=1e-4)
    assert s.coverage == pytest.approx(1.0, abs=0.01)
    assert s.kernel_arcmin == pytest.approx(np.sqrt(7.6**2 - 0.5**2))
    assert s.object == "TEST"


def test_kernel_matches_gaussian_source(tmp_path):
    fw = 0.5
    p = _cube(
        tmp_path,
        lambda x, y: 10.0 * np.exp(-4 * np.log(2) * (x**2 + y**2) / fw**2),
        cdelt_arcmin=0.05,
        n=400,
        beam_arcmin=fw,
    )
    s = beam_spectrum(p, L0, B0, 7.6)
    # source flux spread over the 7.6' beam (kernel FWHM sqrt(7.6^2-0.5^2),
    # source FWHM 0.5 -> total 7.6)
    assert s.T[0] == pytest.approx(10.0 * (fw / 7.6) ** 2, rel=0.03)


def test_coarse_cube_interpolates(tmp_path):
    # linear gradient in l: bilinear interpolation must be exact
    p = _cube(
        tmp_path,
        lambda x, y: 1.0 + 0.1 * x,
        cdelt_arcmin=1.92,
        n=30,
        beam_arcmin=9.5,
    )
    s = beam_spectrum(
        p, L0 - 0.7 / 60, B0, 7.6
    )  # 0.7' toward -l = +x, off-grid
    assert s.kernel_arcmin == 0.0
    assert s.coverage == 1.0
    assert s.T[0] == pytest.approx(
        1.0 + 0.1 * (0.7 * np.cos(np.radians(B0))), rel=2e-3
    )


def test_edge_coverage(tmp_path):
    p = _cube(
        tmp_path, lambda x, y: np.full_like(x, 1.0), n=200, cdelt_arcmin=0.15
    )
    edge_l = L0 + (100 * 0.15 / 60) / np.cos(
        np.radians(B0)
    )  # pointing on the +l map edge
    s = beam_spectrum(p, edge_l, B0, 7.6)
    assert 0.4 < s.coverage < 0.6
    assert np.allclose(
        s.T, 1.0, rtol=1e-3
    )  # NaN-free normalisation inside the map


def test_missing_cunit3_is_mps(tmp_path):
    p = _cube(tmp_path, lambda x, y: np.full_like(x, 1.0), cunit3=False)
    s = beam_spectrum(p, L0, B0, 7.6)
    assert s.v_kms[0] == pytest.approx(-180.0)
    assert np.diff(s.v_kms)[0] == pytest.approx(1.0)


def test_gls_projection_radec(tmp_path):
    p = _cube(
        tmp_path, lambda x, y: np.full_like(x, 2.0), proj="GLS", galactic=False
    )
    s = beam_spectrum(p, L0, B0, 7.6)
    assert np.allclose(s.T, 2.0, rtol=1e-4)
    assert s.coverage == pytest.approx(1.0, abs=0.01)
    assert s.center_offset_arcmin < 0.2


def test_nan_pixels_excluded(tmp_path):
    def f(x, y):
        m = np.full_like(x, 3.0)
        m[x > 1.0] = np.nan
        return m

    p = _cube(tmp_path, f)
    s = beam_spectrum(p, L0, B0, 7.6)
    assert np.allclose(s.T, 3.0, rtol=1e-4)


def test_pixel_spectrum_nearest(tmp_path):
    p = _cube(tmp_path, lambda x, y: x, cdelt_arcmin=0.15, n=200)
    v, t = pixel_spectrum(p, L0, B0)
    assert abs(t[0]) <= 0.15
    assert v[0] == pytest.approx(-180.0)


def test_fk5_equinox_header(tmp_path):
    # APEX cubes carry RADESYS='FK5', EQUINOX=2000: frame attributes must not
    # break the offsets
    p = _cube(
        tmp_path,
        lambda x, y: np.full_like(x, 2.0),
        proj="GLS",
        galactic=False,
        radesys="FK5",
    )
    s = beam_spectrum(p, L0, B0, 7.6)
    assert np.allclose(s.T, 2.0, rtol=1e-4)
    assert s.coverage == pytest.approx(1.0, abs=0.01)
