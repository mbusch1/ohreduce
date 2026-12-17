"""The combined spectrum carries each line's true rest frequency.

The SDFITS RESTFREQ is the TUNING frequency chosen at the telescope (e.g.
1617.4 MHz for the 1612 IF, shifted to keep GLONASS out of the band; 1666.4
MHz to fit both main lines in one IF), not a line rest frequency.  After
averaging and before baselining, ``products.save_prebaseline`` re-labels
the dysh Spectrum with each line's rest frequency (dysh ``rest_value``), so
the prebaseline FITS products and dysh velocity axes are those of the line.
"""
import numpy as np
import pytest
import astropy.units as u

from ohreduce import products
from ohreduce.baseline import velocity_kms
from ohreduce.dysh_compat import with_restfreq
from tests.test_config import make_cfg

Spectrum = pytest.importorskip("dysh.spectra.spectrum").Spectrum

# Two lines inside the fake spectrum's band (1402.4-1402.6 MHz), neither
# equal to its header RESTFREQ (1420.405752 MHz): like the 1666.4 MHz IF.
LINES = {"LA": 1.40255e9, "LB": 1.40250e9}


def _fake():
    return Spectrum.fake_spectrum(nchan=256, seed=3)


def test_with_restfreq_relabels_a_copy_only():
    spec = _fake()
    hdr = spec.meta["RESTFREQ"]
    out = with_restfreq(spec, LINES["LA"])
    assert out.rest_value.to_value(u.Hz) == LINES["LA"]
    assert out.meta["RESTFREQ"] == LINES["LA"]
    # The input keeps its header value; flux and frequency axis unchanged.
    assert spec.rest_value.to_value(u.Hz) == hdr
    assert spec.meta["RESTFREQ"] == hdr
    assert np.array_equal(out.spectral_axis.to_value(u.Hz),
                          spec.spectral_axis.to_value(u.Hz))
    assert np.array_equal(out.flux.value, spec.flux.value)


def test_with_restfreq_velocity_matches_explicit_equivalency():
    spec = _fake()
    out = with_restfreq(spec, LINES["LB"])
    v_dysh = out.spectral_axis.to_value(
        u.km / u.s, doppler_convention="radio")
    assert np.allclose(v_dysh, velocity_kms(spec, LINES["LB"]), atol=1e-9)


def test_save_prebaseline_writes_each_line_with_its_restfreq(tmp_path):
    from astropy.io import fits
    cfg = make_cfg(tmp_path,
                   windows={"W": {"ifnums": [0], "lines": ["LA", "LB"]}},
                   restfreqs=LINES)
    spec = _fake()
    hdr = spec.meta["RESTFREQ"]
    products.save_prebaseline(cfg, dict(name="p1", window="W",
                                        per_pol={0: spec}, stokes_i=spec))
    for line, rf in LINES.items():
        for pol in ("YY", "II"):
            with fits.open(cfg.pre_dir / f"p1_{line}_{pol}.fits") as hl:
                hdr1 = hl[1].header
            assert hdr1["RESTFREQ"] == rf and hdr1["RESTFRQ"] == rf, (line, pol)
    # The combine result handed in is not modified.
    assert spec.meta["RESTFREQ"] == hdr
