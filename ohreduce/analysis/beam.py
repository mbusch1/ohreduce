"""Spectra of ancillary (HI, CO, ...) cubes at the resolution of a single-dish
beam.

    from ohreduce.analysis.beam import beam_spectrum, pixel_spectrum
    s = beam_spectrum("cloud_CO.fits", l_deg, b_deg, target_fwhm_arcmin=7.6)
    s.v_kms, s.T, s.coverage

``beam_spectrum`` weights the cube with a circular Gaussian of FWHM
sqrt(target^2 - cube_beam^2) centred on (l, b), so that the spectrum has the
target resolution (e.g. the 7.6' GBT 18-cm beam).  If the cube beam is already
as large as the target (e.g. GBT HI, 9.5'), no further smoothing is applied:
the cube is bilinearly interpolated at (l, b) and ``kernel_arcmin`` is 0.
``coverage`` is the in-cube kernel weight over the analytic total (1 for
interpolation); the part of the kernel outside the cube or on blank (NaN)
pixels is excluded from the normalisation, i.e. the spectrum is the weighted
mean of the available pixels.

Any celestial WCS (CAR, GLS, ...; RA/Dec or GLON/GLAT) is handled through
astropy; offsets and pixel areas are measured in the tangent plane at (l, b),
so oblique projections are exact.  The spectral axis must be linear (VRAD
etc.); CUNIT3 defaults to m/s.  Output velocities in km/s.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["BeamSpectrum", "beam_spectrum", "pixel_spectrum"]

FOURLN2 = 4.0 * np.log(2.0)
GAUSS_AREA = np.pi / FOURLN2  # integral of a peak-1 Gaussian = 1.1331 FWHM^2


@dataclass
class BeamSpectrum:
    v_kms: np.ndarray
    T: np.ndarray
    coverage: float
    kernel_arcmin: float
    cube_beam_arcmin: float
    object: str
    center_offset_arcmin: float


def _read(path):
    from astropy.io import fits

    with fits.open(Path(path), memmap=False) as hd:
        h = hd[0].header.copy()
        d = np.asarray(hd[0].data, dtype=float)
    while d.ndim > 3:  # drop degenerate Stokes/extra axes
        d = d[0]
    return h, d


def _velocity_kms(h):
    n = h["NAXIS3"]
    v = h["CRVAL3"] + (np.arange(n) + 1 - h["CRPIX3"]) * h["CDELT3"]
    unit = str(h.get("CUNIT3", "m/s")).strip().lower()
    if unit in ("m/s", "m s-1", ""):
        return v / 1e3
    if unit in ("km/s", "km s-1"):
        return v
    raise ValueError(f"unsupported CUNIT3 {unit!r}")


def _target(h, l_deg, b_deg):
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    w = WCS(h).celestial
    tgt = SkyCoord(l_deg * u.deg, b_deg * u.deg, frame="galactic")
    return w, tgt


def _offsets(w, tgt, ny, nx):
    """Tangent-plane offsets (arcmin) of every pixel centre from tgt, shape
    (ny, nx) each."""
    yy, xx = np.mgrid[:ny, :nx]
    sky = w.pixel_to_world(xx, yy)
    # offset frame centred on tgt (not spherical_offsets_to, which rejects e.g.
    # FK5 equinox attributes)
    off = sky.transform_to(tgt.skyoffset_frame())
    return off.lon.to_value("arcmin"), off.lat.to_value("arcmin")


def _center_offset(w, tgt, ny, nx):
    c = w.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
    return float(c.separation(tgt).arcmin)


def beam_spectrum(path, l_deg, b_deg, target_fwhm_arcmin=7.6):
    """Spectrum of cube ``path`` at Galactic (l_deg, b_deg) with the target
    beam; see module docstring."""
    h, d = _read(path)
    v = _velocity_kms(h)
    nz, ny, nx = d.shape
    w, tgt = _target(h, l_deg, b_deg)
    if "BMAJ" not in h:
        import warnings

        warnings.warn(
            f"{path}: no BMAJ in the header; treating the cube beam as 0, so "
            "the full "
            f"{target_fwhm_arcmin}' kernel is applied on top of its real beam",
            stacklevel=2,
        )
    cube_beam = float(h.get("BMAJ", 0.0)) * 60.0
    obj = str(h.get("OBJECT", "")).strip()
    off = _center_offset(w, tgt, ny, nx)
    if cube_beam >= target_fwhm_arcmin:
        x, y = (float(q) for q in w.world_to_pixel(tgt))
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        if not (0 <= x0 < nx - 1 and 0 <= y0 < ny - 1):
            raise ValueError(
                f"({l_deg}, {b_deg}) outside the interpolation range of {path}"
            )
        fx, fy = x - x0, y - y0
        wts = np.array(
            [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
        )
        pts = np.stack(
            [
                d[:, y0, x0],
                d[:, y0, x0 + 1],
                d[:, y0 + 1, x0],
                d[:, y0 + 1, x0 + 1],
            ]
        )
        good = np.isfinite(pts)
        num = np.sum(np.where(good, pts, 0.0) * wts[:, None], axis=0)
        den = np.sum(good * wts[:, None], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            T = np.where(den > 0, num / den, np.nan)
        return BeamSpectrum(v, T, 1.0, 0.0, cube_beam, obj, off)
    kernel = float(np.sqrt(target_fwhm_arcmin**2 - cube_beam**2))
    dx, dy = _offsets(w, tgt, ny, nx)
    # pixel solid angle (arcmin^2) from the Jacobian of the tangent-plane
    # offsets
    dxi, dxj = np.gradient(dx)
    dyi, dyj = np.gradient(dy)
    area = np.abs(dxj * dyi - dxi * dyj)
    g = np.exp(-FOURLN2 * (dx**2 + dy**2) / kernel**2)
    coverage = float(np.sum(g * area) / (GAUSS_AREA * kernel**2))
    sel = g > 1e-4
    good = np.isfinite(d[:, sel])
    gw = (g * area)[sel]
    num = np.sum(np.where(good, d[:, sel], 0.0) * gw, axis=1)
    den = np.sum(good * gw, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(den > 0, num / den, np.nan)
    return BeamSpectrum(v, T, coverage, kernel, cube_beam, obj, off)


def pixel_spectrum(path, l_deg, b_deg):
    """(v_kms, T) of the cube pixel nearest to Galactic (l_deg, b_deg), at the
    cube's native resolution."""
    h, d = _read(path)
    w, tgt = _target(h, l_deg, b_deg)
    x, y = (int(round(float(q))) for q in w.world_to_pixel(tgt))
    if not (0 <= x < d.shape[2] and 0 <= y < d.shape[1]):
        raise ValueError(f"({l_deg}, {b_deg}) outside {path}")
    return _velocity_kms(h), d[:, y, x].copy()
