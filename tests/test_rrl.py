"""Radio recombination line rest frequencies (ohreduce.rrl)."""

import pytest

from ohreduce import rrl


# Published H(n)alpha rest frequencies [MHz] (Lilley & Palmer 1968 tables,
# as quoted in Splatalogue), and C110alpha.
@pytest.mark.parametrize(
    "element,n,mhz",
    [
        ("H", 109, 5008.923),
        ("H", 110, 4874.157),
        ("H", 166, 1424.734),
        ("C", 110, 4876.589),
    ],
)
def test_rrl_freq_matches_published_values_to_1khz(element, n, mhz):
    assert rrl.rrl_freq(n, element) / 1e6 == pytest.approx(mhz, abs=1e-3)


def test_rrl_freq_agbt20b044_carbon_lines():
    # C(n)alpha rest frequencies of the AGBT20B_044 RRL IFs [MHz].
    expect = {
        161: 1561.9816,
        164: 1478.0717,
        158: 1652.3651,
        157: 1684.0394,
        156: 1716.5285,
    }
    for n, mhz in expect.items():
        assert rrl.rrl_freq(n, "C") / 1e6 == pytest.approx(mhz, abs=1e-3)


def test_rrl_freq_beta_line_is_n_to_n_plus_2():
    # H(n)beta: n+2 -> n, about 8x weaker spacing; H158beta ~ 1.73 x H158alpha.
    a = rrl.rrl_freq(158, "H")
    b = rrl.rrl_freq(158, "H", dn=2)
    r = rrl.RYDBERG_HZ["H"]
    assert b == pytest.approx(r * (1 / 158**2 - 1 / 160**2), rel=1e-12)
    assert b > a


def test_rrl_freq_rejects_unknown_element():
    with pytest.raises(ValueError):
        rrl.rrl_freq(150, "Ne")


def test_velocity_offsets_on_carbon_axis():
    # Same gas, radio velocity axis referenced to C(n)alpha: He and H appear
    # at positive velocities.  The standard H-axis offsets are He -122.17 and
    # C -149.56 km/s; on the C axis H sits at +149.5 and He at +27.4.
    assert rrl.velocity_offset_kms("H", ref="C") == pytest.approx(
        149.5, abs=0.1
    )
    assert rrl.velocity_offset_kms("He", ref="C") == pytest.approx(
        27.4, abs=0.1
    )
    assert rrl.velocity_offset_kms("He", ref="H") == pytest.approx(
        -122.17, abs=0.05
    )
    assert rrl.velocity_offset_kms("C", ref="H") == pytest.approx(
        -149.56, abs=0.05
    )
    assert rrl.velocity_offset_kms("C", ref="C") == 0.0


def test_rrl_restfreqs_builds_named_dict():
    d = rrl.rrl_restfreqs([156, 157], elements=("H", "He", "C"))
    assert set(d) == {"H156a", "He156a", "C156a", "H157a", "He157a", "C157a"}
    assert d["C156a"] == rrl.rrl_freq(156, "C")
    db = rrl.rrl_restfreqs([156], elements=("C",), dn=2)
    assert set(db) == {"C156b"}
