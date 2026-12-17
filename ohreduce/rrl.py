"""Radio recombination line (RRL) rest frequencies.

Hydrogen-like Rydberg formula with the reduced-mass correction::

    nu(n, dn) = R_X * (1/n**2 - 1/(n + dn)**2),   R_X = R_inf / (1 + m_e / M_X)

``R_inf`` is the Rydberg frequency (R_inf * c) and ``M_X`` the mass of the ion
core the Rydberg electron orbits: the atomic mass minus one electron (for H
the proton).  This reproduces the Lilley & Palmer (1968) H(n)alpha tables
(e.g. H109alpha 5008.923 MHz) to better than 1 kHz.  Using the full atomic
mass instead puts H about 0.5 kHz too high near 1.7 GHz.

Line keys follow ``f"{element}{n}{greek}"`` with a/b/g/d for dn = 1..4,
e.g. "C156a", "H158a", "He157b".  The same gas seen in H, He and C lands at
different radio velocities on one velocity axis (``velocity_offset_kms``):
on a C(n)alpha axis, He appears at +27.4 km/s and H at +149.5 km/s, for
any n.

Usage::

    from ohreduce import rrl
    restfreqs = {**OH_RESTFREQS,
                 **rrl.rrl_restfreqs([156, 157, 158, 161, 164])}
    rrl.velocity_offset_kms("H", ref="C")     # +149.5
"""

import numpy as np

# Rydberg frequency R_inf * c [Hz] and electron mass [amu] (CODATA 2018).
R_INF_HZ = 3.2898419602508e15
M_E_AMU = 5.48579909065e-4
C_KMS = 299792.458

# Atomic masses [amu] of the atoms whose RRLs are tabulated here (AME 2016).
ATOMIC_MASS_AMU = {"H": 1.00782503207, "He": 4.00260325413, "C": 12.0}

# Reduced-mass Rydberg frequency [Hz] per element: ion core = atom - 1
# electron.
RYDBERG_HZ = {
    el: R_INF_HZ / (1.0 + M_E_AMU / (m - M_E_AMU))
    for el, m in ATOMIC_MASS_AMU.items()
}

# Greek letter of the transition, by dn.
GREEK = {1: "a", 2: "b", 3: "g", 4: "d"}


def rrl_freq(n, element="C", dn=1):
    """Rest frequency [Hz] of the (n + dn) -> n recombination line of
    ``element``.

    ``element`` is one of "H", "He", "C"; ``dn`` = 1 (alpha), 2 (beta), ...
    ``n`` may be an int or an array.  Raises ValueError for another element.
    """
    if element not in RYDBERG_HZ:
        raise ValueError(
            f"unknown RRL element {element!r}; known: {sorted(RYDBERG_HZ)}"
        )
    n = np.asarray(n, float)
    f = RYDBERG_HZ[element] * (1.0 / n**2 - 1.0 / (n + dn) ** 2)
    return float(f) if f.ndim == 0 else f


def line_key(n, element="C", dn=1):
    """Line name used in ``ProjectConfig.restfreqs``, e.g.
    ``line_key(156) == "C156a"``."""
    return f"{element}{int(n)}{GREEK[dn]}"


def rrl_restfreqs(ns, elements=("H", "He", "C"), dn=1):
    """``{line_key: rest frequency [Hz]}`` for every n in ``ns`` and element.

    Meant to be merged into a ProjectConfig's ``restfreqs``.  Take the RRL
    rest frequencies from here, not from the SDFITS RESTFREQ column, which the
    GBT rounds to 1 kHz (up to 0.3 km/s of velocity error at 1.5 GHz).
    """
    return {
        line_key(n, el, dn): rrl_freq(n, el, dn) for n in ns for el in elements
    }


def velocity_offset_kms(element, ref="C"):
    """Radio velocity [km/s] at which ``element``'s line appears on ``ref``'s
    axis.

    For gas at radio velocity v, the ``element`` line of the same n and dn
    appears at ``v * f_el/f_ref + offset`` on the ``ref`` velocity axis, with
    ``offset = c (1 - f_el/f_ref)``.  The ratio f_el/f_ref is the same for
    every n and dn, and the v-scaling differs from 1 by < 6e-4 (a 0.1 km/s
    shift at v = 150 km/s), so the offset alone places the line to that
    precision.  Positive when ``element`` is lighter than ``ref``.
    """
    return C_KMS * (1.0 - RYDBERG_HZ[element] / RYDBERG_HZ[ref])
