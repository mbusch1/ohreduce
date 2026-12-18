"""ohreduce: GBT frequency-switched OH reduction and analysis.

Turns raw GBT SDFITS observations of the 18-cm OH lines into calibrated,
RFI-flagged, baseline-subtracted spectra (antenna temperature Ta, K) and
then into science quantities.  Every public function takes a
``ProjectConfig`` as its first argument; see docs/GUIDE.md for a walk-through.

Usage::

    import ohreduce
    from ohreduce import ProjectConfig
    print(ohreduce.__version__)

Modules, in pipeline order:
  config           ProjectConfig: project paths, windows, velocity ranges
  calibrate        stage 1: per-session RFI flagging + Tsys-weighted time
                   average, cached as one pickle per (session, position,
                   IF, pol)
  flagging/        sumthreshold, kurtosis, rfi_clean: the standard RFI cleaning
                   of the raw records (cfg.rfi_clean)
  staged_flagging  the opt-in staged RFI flagger used by calibrate
  combine          stage 2: combine sessions / duplicate IFs / pols per
                   position
  products         writes pre-/post-baseline product files; read_post
                   reads them
  baseline         stage 3: robust polynomial baselines and velocity RFI
                   flags
  dysh_compat      frame-aware averaging (works around a dysh 1.0.1 bug)
  analysis/        kinematics, columns, ratios, terminal, scaleheight,
                   decompose
  diagnostics, fourier, artifacts   QA: baseline-order study, ripple
                   diagnostic, known-artifact catalogue
"""

__version__ = "1.1.0"

# Re-export the two names most user scripts need, so they can write
# ``from ohreduce import ProjectConfig, checked_average``.
from .config import ProjectConfig  # noqa: F401
from .dysh_compat import checked_average  # noqa: F401
