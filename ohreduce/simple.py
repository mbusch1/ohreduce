"""Deprecated name: use ``ohreduce.flagging`` instead.

``ohreduce.simple`` (1.1.0) was split into ``flagging.sumthreshold``,
``flagging.kurtosis`` and ``flagging.rfi_clean``.  Every name it had can
still be read here; this module will be removed in 2.0.
"""

import warnings

from .flagging import kurtosis, rfi_clean, sumthreshold

warnings.warn(
    "ohreduce.simple is deprecated and will be removed in 2.0: use "
    "ohreduce.flagging (rfi_clean, kurtosis, sumthreshold)",
    FutureWarning,
    stacklevel=2,
)

SIMPLE_DEFAULTS = rfi_clean.RFI_CLEAN_DEFAULTS


def __getattr__(name):
    """Look ``name`` up in the three modules that replaced this one."""
    for module in (rfi_clean, kurtosis, sumthreshold):
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
