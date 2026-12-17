"""bayes_spec Gaussian-decomposition wrapper for OH (and other tracer)
spectra.

bayes_spec: https://github.com/tvwenger/bayes_spec; cite
Wenger, T. V. 2024, JOSS, 9, 7201, doi:10.21105/joss.07201.

Usage (needs the ``bayes`` extra)::

    from ohreduce.analysis import decompose

    v, t, noise = decompose.load_oh(cfg, "108+1")       # 1667 II, cropped, K
    rows = decompose.decompose_spectrum(
        v, t, noise,
        prior_line_area=0.05,          # K km/s
        prior_fwhm=10.0,               # km/s
        prior_velocity=[-60.0, 30.0],  # km/s: [mean, sd]
        max_n_clouds=4)
    # one dict per cloud: velocity, fwhm, line_area and their _sd

Extracted from the AGBT19A_484 project's ``reduction/bayes_decompose.py``:
``load_oh`` (line 33) and the generic core of ``decompose`` (line 91).
Arithmetic is unchanged; what changes is plumbing:

  * ``decompose_spectrum`` takes the data arrays (``v``, ``t``, ``noise``)
    and per-tracer prior/config values directly instead of looking them up
    from a project-level ``TRACERS`` dict and a ``loader`` callable --
    tracer-specific priors and per-tracer loaders (``load_hi``, ``load_co``
    and the ``TRACERS`` table itself) stay per-project.  The
    ``position``/``tracer`` bookkeeping columns the source added to each
    row are dropped here (this function is data-in, rows-out); callers
    that want them can add the columns themselves after the call.
  * Trace persistence is optional: the source always wrote
    ``best.trace.to_netcdf(...)`` under a project-global ``TRACE_DIR``;
    here the caller passes an explicit ``trace_path`` and the trace is
    saved only when one is given.
  * ``bayes_spec`` is an optional dependency (``pip install
    ohreduce[bayes]``) so the import happens inside the function, not at
    module load time -- importing :mod:`ohreduce.analysis.decompose` must
    succeed even when ``bayes_spec`` is not installed.
  * ``bic_threshold`` and ``sample_kwargs`` (hardcoded ``10.0`` and a
    fixed ``sample_kwargs=dict(...)`` in the source's single ``optimize``
    call) are now parameters with those same values as defaults.  The
    ``sample_kwargs`` default's ``nuts_kwargs={"target_accept": 0.9}``
    *nesting* matters: a bare ``target_accept=0.9`` top-level kwarg
    breaks on bayes_spec 1.9 (see the AGBT19A_484
    ``bayes_decompose_fmol.py`` history) -- keep it nested exactly as
    below if this default is ever touched.
"""

from __future__ import annotations

import numpy as np

from .. import products
from ..baseline import mad_sigma

# Historical AGBT19A_484 decomposition window -- identical to that
# project's protect_kms.  Kept for reference/back-compat; load_oh now
# defaults to cfg.protect_kms instead of this constant.
WIN = (-130.0, 25.0)


def load_oh(cfg, name, window=None):
    """(v, t, noise) for one position's OH 1667 II spectrum.

    Verbatim window/noise logic from ``bayes_decompose.load_oh``; the
    source's direct ``{name}_OH1667_II_1kms.csv`` read (with its
    ``Ta_K_clean``/``Ta_K_basesub`` fallback) is exactly what
    :func:`ohreduce.products.read_post` does with ``kms1=True``, so that
    replaces the read.  ``window`` defaults to ``cfg.protect_kms`` (for
    AGBT19A_484 that equals the source's hardcoded ``WIN`` constant, so
    behavior is unchanged there).

    Returns ``v`` (km/s) and ``t`` (K), cropped to ``window``, and
    ``noise`` (K), the robust sigma (:func:`ohreduce.baseline.mad_sigma`,
    1.4826 x MAD) of channels with v < window[0] + 15 or
    v > window[1] - 10 km/s.  NaN (flagged) channels are ignored.
    Gotchas: that noise region reaches 15 / 10 km/s INSIDE the window
    edges (review finding D-R1), and ``t`` may contain NaNs, which
    bayes_spec does not accept.

    Changed 2026-10-15: ``noise`` was ``np.std`` (not robust, and one NaN
    channel made it NaN); for AGBT19A_484 108+1 it moves from 1.091 mK to
    the MAD value pinned in tests/test_analysis_smoke.py.
    """
    # Science window defaults to the project's protected range.
    if window is None:
        window = cfg.protect_kms
    v, t = products.read_post(cfg, name, "OH1667", "II", kms1=True)
    # Robust noise from the low/high ends of the spectrum (verbatim
    # selection); MAD so RFI residuals and NaN channels cannot inflate it.
    noise = float(mad_sigma(t[(v < window[0] + 15) | (v > window[1] - 10)]))
    # Crop to the window that the decomposition will fit.
    m = (v >= window[0]) & (v <= window[1])
    return v[m], t[m], noise


def decompose_spectrum(
    v,
    t,
    noise,
    prior_line_area,
    prior_fwhm,
    prior_velocity,
    max_n_clouds,
    ylabel="Ta_K",
    seed=42,
    bic_threshold=10.0,
    sample_kwargs=None,
    trace_path=None,
    ordered=False,
):
    """Bayesian Gaussian-component decomposition of one spectrum.

    Generic core of ``bayes_decompose.decompose``: fits an increasing
    number of Gaussian clouds (up to ``max_n_clouds``) via
    ``bayes_spec.Optimize``/``GaussModel``, picks the BIC-preferred model,
    and returns one dict per recovered cloud with its posterior mean/sd
    for velocity, fwhm and line_area. Returns ``[]`` if no model with at
    least one cloud is preferred (mirrors the source's
    ``best is None or best.n_clouds == 0 or best.trace is None`` guard).

    ``bayes_spec`` is imported here (not at module level) so this module
    stays importable without the optional ``bayes`` extra installed.

    ``ordered=True`` passes bayes_spec's ordered-velocity prior, which removes
    the label-switching degeneracy by construction: ``prior_velocity`` then
    means [lowest velocity, spacing scale] -- cloud n sits at
    ``prior_velocity[0]`` plus a sum of Gamma(2, 1/prior_velocity[1]) spacings
    -- instead of [mean, sd] of a Normal.

    Parameters: ``v`` (nchan,) velocity in km/s, ``t`` (nchan,) brightness
    in K (``ylabel`` names it), ``noise`` scalar 1-sigma in K;
    ``prior_line_area`` (K km/s), ``prior_fwhm`` (km/s) and
    ``prior_velocity`` (km/s) are passed straight to
    ``GaussModel.add_priors``; ``max_n_clouds`` caps the model search;
    ``seed`` makes the fit reproducible.  Each returned dict has keys
    n_clouds, comp, velocity, velocity_sd, fwhm, fwhm_sd, line_area,
    line_area_sd (see ``component_rows``).  The baseline is a constant
    (``baseline_degree=0``).  With ``approx=True`` bayes_spec selects the
    number of clouds from variational (VI) fits, then re-samples only the
    best model with NUTS (``sample_kwargs``) and solves label switching.
    """
    # Optional dependency: fail with an install hint, not a bare import
    # error.
    try:
        from bayes_spec import SpecData, Optimize
        from bayes_spec.models import GaussModel
    except ImportError as e:
        raise ImportError("pip install ohreduce[bayes]") from e

    # Default sampler settings (target_accept must stay nested inside
    # nuts_kwargs -- see the module docstring).
    if sample_kwargs is None:
        sample_kwargs = dict(
            chains=2,
            draws=500,
            tune=500,
            cores=2,
            nuts_kwargs={"target_accept": 0.9},
        )

    # Build the model family (1..max_n_clouds Gaussians, constant
    # baseline), attach priors and likelihood, then let Optimize fit each
    # and keep the BIC-preferred one.
    data = {"observation": SpecData(v, t, noise, xlabel="VLSR", ylabel=ylabel)}
    opt = Optimize(
        GaussModel,
        data,
        max_n_clouds=max_n_clouds,
        baseline_degree=0,
        seed=seed,
        verbose=False,
    )
    opt.add_priors(
        prior_line_area=prior_line_area,
        prior_fwhm=prior_fwhm,
        prior_velocity=prior_velocity,
        ordered=ordered,
    )
    opt.add_likelihood()
    # Run the BIC-driven search over 0..max_n_clouds cloud models.
    try:
        opt.optimize(
            bic_threshold=bic_threshold,
            approx=True,
            sample_kwargs=sample_kwargs,
        )
    except KeyError:
        # bayes_spec 1.9 bug: when the null (zero-cloud) hypothesis is
        # within bic_threshold of the minimum BIC, optimize() indexes
        # self.models[0], which doesn't exist -> KeyError(0).  That outcome
        # means no decomposition is preferred over the null.
        return []

    # No usable model with >= 1 cloud -> no components.
    best = opt.best_model
    # Null preferred, or no sampled trace: report no components.
    if best is None or best.n_clouds == 0 or best.trace is None:
        return []
    # Optional trace persistence (ArviZ netCDF).
    if trace_path is not None:
        best.trace.to_netcdf(str(trace_path))

    return [
        dict(n_clouds=best.n_clouds, **row)
        for row in component_rows(best.trace, best.n_clouds)
    ]


def component_rows(trace, n_clouds):
    """Per-cloud posterior mean/sd rows from a bayes_spec trace.

    Uses the label-corrected ``solution_0`` group (added by bayes_spec
    ``model.solve()``) when present: raw ``posterior`` means across
    label-swapped chains mix components (velocity means land between the
    true component velocities with huge sd).  Falls back to ``posterior``
    for traces without a solution group (e.g. single-chain VI fits).

    ``trace`` is an ArviZ InferenceData whose variables ``velocity``,
    ``fwhm`` and ``line_area`` have dims (chain, draw, cloud); ``n_clouds``
    is the number of clouds to report.  Returns a list of ``n_clouds``
    dicts (comp, velocity, velocity_sd, fwhm, fwhm_sd, line_area,
    line_area_sd) with mean/sd over chain and draw, units as in the
    model (km/s, km/s, K km/s).
    """
    # Prefer the label-corrected group if bayes_spec produced one.
    p = trace.solution_0 if hasattr(trace, "solution_0") else trace.posterior

    def stat(name_, fn):
        """Reduce variable ``name_`` over (chain, draw) with ``fn``."""
        return fn(p[name_], dim=["chain", "draw"]).values

    rows = []
    # One row per cloud index (the reductions return a per-cloud array).
    for i in range(n_clouds):
        rows.append(
            dict(
                comp=i,
                velocity=float(
                    stat("velocity", lambda x, dim: x.mean(dim))[i]
                ),
                velocity_sd=float(
                    stat("velocity", lambda x, dim: x.std(dim))[i]
                ),
                fwhm=float(stat("fwhm", lambda x, dim: x.mean(dim))[i]),
                fwhm_sd=float(stat("fwhm", lambda x, dim: x.std(dim))[i]),
                line_area=float(
                    stat("line_area", lambda x, dim: x.mean(dim))[i]
                ),
                line_area_sd=float(
                    stat("line_area", lambda x, dim: x.std(dim))[i]
                ),
            )
        )
    return rows
