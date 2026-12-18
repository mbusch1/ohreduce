"""Shared pytest fixtures.

``agbt19a484_cfg`` is the real AGBT19A_484 project configuration, for the
regression tests that run against the local data tree.  It skips (rather
than fails) on machines without ``/home/mpbusch/AGBT19A_484_outergalaxy``,
and it writes only to ``Reduced_ohreduce_check/``, never the real Reduced/.
"""

from pathlib import Path
import pytest

# Root of the AGBT19A_484 project tree used by the regression tests.
BASE = Path("/home/mpbusch/AGBT19A_484_outergalaxy")


def _object_to_name(obj):
    """'OH_108000p1000' -> '108+1' (copied from project config).

    OBJECT encodes l and b in millidegrees separated by 'p' (b >= 0) or
    'n' (b < 0); the name rounds both to whole degrees.  Note the rounding
    is not one-to-one in general (108000 and 108400 both give "108").
    """
    s = str(obj).strip()
    assert s.startswith("OH_"), s
    body = s[3:]
    # 'p' separator -> positive latitude, 'n' -> negative.
    sign = "+" if "p" in body else "-"
    lpart, bpart = body.replace("n", "p").split("p")
    return f"{float(lpart) / 1000.0:.0f}{sign}{float(bpart) / 1000.0:.0f}"


@pytest.fixture(scope="session")
def agbt19a484_cfg():
    """ProjectConfig mirroring the AGBT19A_484 project (skips without data).

    Three windows: IF0 OH 1612, IF1/IF2 OH 1665+1667 (shared IF pair, 1667 is
    the velocity reference), IF3 OH 1720; velocity ranges in km/s LSRK.
    """
    # Skip, not fail, where the raw data tree is absent (CI, laptops).
    if not (BASE / "sdfits").is_dir():
        pytest.skip("AGBT19A_484 data tree not present")
    from ohreduce.config import ProjectConfig

    return ProjectConfig(
        project="AGBT19A_484",
        sdfits_dir=BASE / "sdfits",
        reduced_dir=BASE / "Reduced_ohreduce_check",  # never the real Reduced/
        windows={
            "IF0_1612": {"ifnums": [0], "lines": ["OH1612"]},
            "IF12_OH": {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]},
            "IF3_1720": {"ifnums": [3], "lines": ["OH1720"]},
        },
        restfreqs={
            "OH1612": 1.61223101e9,
            "OH1665": 1.66540184e9,
            "OH1667": 1.66735903e9,
            "OH1720": 1.72052990e9,
            "HI": 1.42040575e9,
        },
        protect_kms=(-130.0, 25.0),
        analysis_kms=(-260.0, 160.0),
        pol_name={0: "YY", 1: "XX"},
        object_to_name=_object_to_name,
        positions=[
            "108+1",
            "108+2",
            "108+4",
            "108+5",
            "118+3",
            "128+3",
            "138+3",
            "148+3",
            "158+3",
        ],
        # mirrors the project config (2026-07-15): fsw RFI fold ghosts
        # inside the protect window are masked in the real products
        flag_neg_in_protect=True,
        # the frozen reference products are CSV (written before 2026-12-17)
        product_format="csv",
    )
