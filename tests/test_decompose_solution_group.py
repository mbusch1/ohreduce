# tests/test_decompose_solution_group.py
"""Component extraction must use the label-corrected `solution_0` trace
group (added by bayes_spec model.solve()) when it exists.  Raw
`trace.posterior` means across label-swapped chains mix components: on
AGBT19A_484 CO 108+1 (2026-07-15) a (+4.05, -57.6) swapped pair averaged
to two bogus components at -26.8 +/- 30.8 km/s."""

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
az = pytest.importorskip("arviz")


def _dataset(vel):
    """(chain, draw, cloud) constant-in-draw dataset for velocity/fwhm/area."""
    vel = np.asarray(vel, float)[:, None, :] * np.ones((1, 10, 1))
    dims = ("chain", "draw", "gauss_cloud")
    return xr.Dataset(
        {
            "velocity": (dims, vel),
            "fwhm": (dims, np.full_like(vel, 2.0)),
            "line_area": (dims, np.full_like(vel, 1.0)),
        }
    )


def test_component_rows_prefer_solution_group():
    """With both groups present, rows come from label-corrected solution_0."""
    from ohreduce.analysis.decompose import component_rows

    # posterior: two chains with swapped component labels
    posterior = _dataset([[4.0, -55.0], [-55.0, 4.0]])
    # solution_0: the label-corrected version
    solution = _dataset([[4.0, -55.0], [4.0, -55.0]])
    trace = az.InferenceData(posterior=posterior, solution_0=solution)

    # Action / assert: means equal the true (4, -55) km/s components.
    rows = component_rows(trace, 2)
    assert [r["comp"] for r in rows] == [0, 1]
    assert rows[0]["velocity"] == pytest.approx(4.0)
    assert rows[1]["velocity"] == pytest.approx(-55.0)
    # label-corrected -> no cross-chain mixing variance
    assert rows[0]["velocity_sd"] == pytest.approx(0.0, abs=1e-12)


def test_component_rows_fall_back_to_posterior():
    """Without solution_0, rows are computed from trace.posterior."""
    from ohreduce.analysis.decompose import component_rows

    # Setup: posterior only, chains already consistently labelled.
    posterior = _dataset([[4.0, -55.0], [4.0, -55.0]])
    trace = az.InferenceData(posterior=posterior)

    # Action / assert: per-cloud means are read from the posterior.

    rows = component_rows(trace, 2)
    assert rows[0]["velocity"] == pytest.approx(4.0)
    assert rows[1]["velocity"] == pytest.approx(-55.0)
