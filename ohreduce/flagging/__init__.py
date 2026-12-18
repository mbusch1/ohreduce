"""RFI cleaning of the raw records (``cfg.rfi_clean``), in three modules.

Usage::

    from ohreduce import flagging

    mask, rms = flagging.sumthreshold.st_flag2d(data)        # plain arrays
    bad = flagging.kurtosis.kurtosis_bad(spectrum)
    flagging.rfi_clean.write_source_pickle(cfg, "M31-5", "IF1_OH")

  sumthreshold  time-variable RFI in an [integration, channel] array
  kurtosis      steady narrowband RFI in one spectrum
  rfi_clean     applies both to GBT data: stage 1 of a project with
                ``cfg.rfi_clean`` set, the cross-session carrier catalogue
                and the per-source pickle
"""

from . import kurtosis, rfi_clean, sumthreshold  # noqa: F401
