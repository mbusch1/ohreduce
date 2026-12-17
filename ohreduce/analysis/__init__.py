"""Analysis modules (kinematics, columns, ratios, terminal, scaleheight,
decompose).  Shared helpers only in this file.

Usage::

    from ohreduce.analysis import default_off_kms
    off = default_off_kms(cfg)     # emission-free velocity range for noise
"""

# Guard band (km/s) added outside cfg.protect_kms when deriving the
# off-line (emission-free) region used for rms estimates.  For AGBT19A_484
# (protect_kms = (-130, 25)) this reproduces the historical hardcoded
# off window (-160, 50) exactly.
OFF_PAD_KMS = (30.0, 25.0)


def default_off_kms(cfg, pad=OFF_PAD_KMS):
    """Off-line velocity range derived from ``cfg.protect_kms``.

    Channels with v < plo - pad[0] or v > phi + pad[1] are treated as
    emission-free when estimating the noise rms.

    Parameters: ``cfg`` a ProjectConfig (only ``protect_kms`` is used);
    ``pad`` (lo_pad, hi_pad) in km/s, both positive.  Returns the tuple
    (v_lo, v_hi) in km/s.  Used by terminal.terminal_velocities and
    scaleheight.integrals (ratios._off_rms uses its own (20, 25) pad).
    """
    # Widen the protected window by the guard band on each side.
    plo, phi = cfg.protect_kms
    return (plo - pad[0], phi + pad[1])
