# tests/test_decompose_guard.py
"""bayes_spec 1.9 Optimize.optimize() raises KeyError(0) when the null
(zero-cloud) hypothesis lands within bic_threshold of the minimum BIC: its
`bics` dict includes the null under key 0, but `models` is keyed 1..N, so
`self.models[0]` blows up.  decompose_spectrum must treat that outcome as
"no decomposition preferred" and return [] instead of crashing (seen on
AGBT19A_484 CO at 108+1/108+5/128+3/138+3, 2026-07)."""

import numpy as np
import pytest


def test_decompose_returns_empty_when_null_model_wins(monkeypatch):
    """A KeyError(0) from Optimize.optimize() yields [] instead of raising."""
    # Setup: skip without bayes_spec; replace Optimize with a stub whose
    # optimize() reproduces the 1.9 KeyError(0) failure.
    bayes_spec = pytest.importorskip("bayes_spec")
    from ohreduce.analysis.decompose import decompose_spectrum

    class FakeOptimize:
        def __init__(self, *a, **k):
            self.best_model = None

        def add_priors(self, *a, **k):
            pass

        def add_likelihood(self, *a, **k):
            pass

        def optimize(self, *a, **k):
            raise KeyError(0)  # bayes_spec 1.9: self.models[0]

    monkeypatch.setattr(bayes_spec, "Optimize", FakeOptimize)

    # Action: decompose a flat (signal-free) spectrum.
    v = np.linspace(-50.0, 50.0, 101)
    t = np.zeros_like(v)
    rows = decompose_spectrum(
        v,
        t,
        0.1,
        prior_line_area=5.0,
        prior_fwhm=3.0,
        prior_velocity=[-30.0, 50.0],
        max_n_clouds=3,
    )
    # Assert: "no decomposition preferred" is reported as an empty list.
    assert rows == []
