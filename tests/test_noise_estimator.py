"""One noise estimator for the whole package: ``baseline.mad_sigma``.

Policy (2026-10-15): every rms / noise sigma in ``ohreduce`` is
``mad_sigma`` (1.4826 x the median absolute deviation about the median),
which equals the standard deviation for Gaussian noise but is not inflated
by RFI spikes, line residuals or NaN channels.  These tests pin that:
a source scan forbids the old ad-hoc estimators, and behavioural checks
show the analysis noise is robust to outliers and to a baseline offset.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ohreduce.baseline import mad_sigma, offline_rms

PKG = Path(__file__).resolve().parents[1] / "ohreduce"


def _noise_like_calls(tree):
    """Yield (lineno, text) for std calls and 1.4826 literals in ``tree``."""
    for node in ast.walk(tree):
        # np.std(...) / np.nanstd(...) / x.std() used as a noise estimate.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Only the std family counts; other attribute calls are fine.
            if node.func.attr in ("std", "nanstd"):
                yield node.lineno, ast.unparse(node)
        # A hand-written MAD scale factor outside mad_sigma itself.
        if isinstance(node, ast.Constant) and node.value in (1.4826, 1.483):
            yield node.lineno, repr(node.value)


def test_no_ad_hoc_noise_estimators_in_package():
    """Only mad_sigma may compute a noise sigma.

    Exempt: mad_sigma's own body, and decompose.component_rows, whose
    ``.std(dim)`` is the posterior width of a fitted parameter (an
    uncertainty on a Bayesian estimate, not a spectral noise level).
    """
    offenders = []
    # Walk every module in the package.
    for path in sorted(PKG.rglob("*.py")):
        tree = ast.parse(path.read_text())
        # Exempt function bodies are skipped by line range.
        skip = set()
        # Collect the line ranges of the exempt functions in this module.
        for fn in ast.walk(tree):
            # mad_sigma itself, and the posterior-width helper.
            if isinstance(fn, ast.FunctionDef) and fn.name in (
                "mad_sigma",
                "component_rows",
            ):
                skip.update(range(fn.lineno, fn.end_lineno + 1))
        # Anything left is an ad-hoc estimator.
        for lineno, text in _noise_like_calls(tree):
            # Outside an exempt function: record it as a violation.
            if lineno not in skip:
                offenders.append(
                    f"{path.relative_to(PKG.parent)}:{lineno}: {text}"
                )
    assert not offenders, "use baseline.mad_sigma instead:\n" + "\n".join(
        offenders
    )


def test_mad_sigma_matches_std_for_gaussian_and_ignores_spikes():
    """Gaussian noise: mad_sigma ~ std.  1% of 20-sigma spikes: std
    roughly doubles, mad_sigma moves by only a few percent."""
    # Setup: unit Gaussian noise, then the same noise with 1% spikes.
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 1.0, 20000)
    spiky = y.copy()
    spiky[::100] += 20.0
    # Clean noise: both estimators agree to ~2%.
    assert mad_sigma(y) == pytest.approx(np.std(y), rel=0.02)
    # Spiky noise: std is inflated ~2x, the MAD sigma is not.
    assert np.std(spiky) > 2.0
    assert mad_sigma(spiky) == pytest.approx(1.0, rel=0.05)


def test_mad_sigma_ignores_nan_channels():
    """A flagged (NaN) channel must not turn the noise into NaN."""
    # Setup: Gaussian noise with a few flagged channels.
    rng = np.random.default_rng(1)
    y = rng.normal(0.0, 0.002, 1000)
    y[[3, 500, 999]] = np.nan
    # Assert: finite and on the right scale (K).
    assert mad_sigma(y) == pytest.approx(0.002, rel=0.1)


def test_offline_rms_is_mad_sigma_of_offline_channels():
    """baseline.offline_rms == mad_sigma over channels outside protect_kms."""
    # Setup: noise plus a bright line inside the protect window.
    rng = np.random.default_rng(2)
    v = np.arange(-200.0, 150.0, 1.0)
    y = rng.normal(0.0, 0.003, v.size)
    y[(v > -50) & (v < 0)] += 1.0
    off = (v < -130) | (v > 25)
    # Assert: identical to mad_sigma on the off-window channels.
    assert offline_rms(v, y, (-130.0, 25.0)) == float(mad_sigma(y[off]))


def test_scaleheight_rms_is_offset_invariant(monkeypatch):
    """A residual baseline offset must not inflate the W error (old D-N6).

    The previous estimator was 1.4826 median|y| (about zero), so a
    constant offset raised eW; mad_sigma is about the median and is not.
    """
    from ohreduce import products
    from ohreduce.analysis import scaleheight
    from types import SimpleNamespace

    # Setup: one position, noise only; HI loader returns a flat spectrum.
    rng = np.random.default_rng(3)
    v = np.arange(-250.0, 150.0, 0.5)
    noise = rng.normal(0.0, 0.002, v.size)
    hi = pd.DataFrame({"v_lsr_kms": v, "Tb_K": np.zeros(v.size)})
    # integrals() reads only cfg.protect_kms (via default_off_kms).
    cfg = SimpleNamespace(protect_kms=(-130.0, 25.0))

    def ew(offset):
        """eW for the noise spectrum shifted by ``offset`` K."""
        monkeypatch.setattr(
            products, "read_post", lambda *a, **k: (v, noise + offset)
        )
        rows = scaleheight.integrals(
            cfg, lambda n: hi, lambda n: (108.0, 1.0), -100.0, -50.0, ["A"]
        )
        return rows[0]["eW"]

    # Assert: a 5 mK offset (2.5 sigma) leaves eW unchanged.
    assert ew(0.005) == pytest.approx(ew(0.0), rel=1e-12)
