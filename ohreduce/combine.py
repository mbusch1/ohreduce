"""Stage 2: combine the cached session spectra of one position.

``combine_position(cfg, name, window)`` loads every cached session payload
of position ``name`` for the IFs of ``window``, drops payloads pointed
more than ``POINTING_TOL_ARCMIN`` from the position's consensus pointing,
averages the rest per polarization in the true LSRK frame
(:func:`ohreduce.dysh_compat.frame_aware_average`, EXPOSURE/TSYS**2
weights), and forms Stokes I ("II").  Hand the result to
``products.save_prebaseline``.

Usage::

    from ohreduce import combine, products

    for window in cfg.windows:
        for name in cfg.positions:
            try:
                res = combine.combine_position(cfg, name, window)
            except RuntimeError:                   # nothing cached for it
                continue
            products.save_prebaseline(cfg, res)

    res["per_pol"]     # {plnum: dysh Spectrum}
    res["stokes_i"]    # dysh Spectrum, the pol average
    res["exposure"]    # {plnum: on-source seconds}
    res["qa"]          # one dict per pol (counts, exposure, flagged dumps)

With ``cfg.staged_flagging`` a channel masked in any input is masked in
the average (``nan_policy="any"``); otherwise masked inputs are skipped
channel by channel.  Exposure is summed per session (the IFs of a window
run simultaneously).

History: extracted from the AGBT19A_484 project's ``reduction/pipeline.py``
(``_load_cache``, ``combine_position``).  Since commit d599c1f the averages
use ``frame_aware_average`` instead of dysh's topocentric
``average(align=True)``; 2026-11-24 fixed the pointing check and the
exposure sum (review C-B2-B4).
"""

from __future__ import annotations

import pickle

import numpy as np

from .dysh_compat import frame_aware_average

# Payloads whose average pointing sits farther than this from the position's
# reference pointing (the payload pointing with the most others within this
# tolerance) are data for some other patch of sky (AGBT21A_088 s06: OBJECT said
# G093-ON-2143 while the telescope was slewing through Cygnus) and are dropped
# with a warning.
POINTING_TOL_ARCMIN = 3.0


def load_cache(cfg, name, ifnums, plnum):
    """All cached session payloads for one position/pol over given IFs.

    Payloads failing the reference-pointing sanity check are excluded, and
    so are the (session, name) pairs in ``cfg.exclude_sessions``.

    ``name`` is the position name, ``ifnums`` a collection of IF numbers,
    ``plnum`` the polarization number.  Returns a list of payload dicts
    (schema frozen by ``calibrate.reduce_session``: spec, session, source,
    name, ifnum, plnum, exposure [s], tsys [K], n_int, n_flagged), sorted
    by file name (i.e. by session, then IF).

    The pointing check only runs with MORE than 2 payloads.  Its reference
    is the payload pointing with the most payloads within
    ``POINTING_TOL_ARCMIN`` (RA differences wrapped at 0/360 deg); on a tie
    the group holding the earliest file (session) wins and the conflict is
    printed.  (Before 2026-11-24 it was the plain median, which dropped
    every payload of an evenly split set and ignored the RA wrap: review
    C-B2/C-B3.)
    """
    out = []
    # (session, name) pairs the config leaves out of every combine.
    excluded = {tuple(e) for e in (getattr(cfg, "exclude_sessions", ()) or ())}
    # File names are {session}_{name}_if{N}_pl{P}.pkl; keep only the IFs
    # belonging to this window.
    for cp in sorted(cfg.cache_dir.glob(f"s*_{name}_if*_pl{plnum}.pkl")):
        ifnum = int(cp.stem.split("_if")[1].split("_")[0])
        # An IF from another window (same position, same pol): skip it.
        if ifnum not in ifnums:
            continue
        # Excluded (session, position): skip it, and say so.
        session = cp.name.split("_", 1)[0]
        if (session, name) in excluded:
            print(
                f"  {name}: {session} if{ifnum}_pl{plnum} excluded by "
                "cfg.exclude_sessions"
            )
            continue
        # Each payload is one session's pickled spectrum plus its QA counts.
        with open(cp, "rb") as f:
            out.append(pickle.load(f))
    # Pointing sanity check: the reference is the payload pointing with
    # the most company within POINTING_TOL_ARCMIN (flat-sky separations in
    # arcmin, RA wrapped), so neither an even split nor RA = 0 breaks it.
    if len(out) > 2:
        ra = np.array([float(p["spec"].meta["CRVAL2"]) for p in out])
        dec = np.array([float(p["spec"].meta["CRVAL3"]) for p in out])
        dra = (ra[:, None] - ra[None, :] + 180.0) % 360.0 - 180.0
        cosd = np.cos(np.radians(0.5 * (dec[:, None] + dec[None, :])))
        pair = 60.0 * np.hypot(dra * cosd, dec[:, None] - dec[None, :])
        company = (pair <= POINTING_TOL_ARCMIN).sum(axis=1)
        best = np.flatnonzero(company == company.max())
        # Ties: the first candidate, i.e. the earliest file (session).
        ref = int(best[0])
        sep = pair[ref]
        keep = sep <= POINTING_TOL_ARCMIN
        # Tied groups that disagree: one survives, so say which.
        if any(not keep[i] for i in best):
            print(
                f"  !! {name}: pointing conflict between equally sized "
                f"groups of payloads; keeping the group of "
                f"{out[ref]['session']} (RA {ra[ref]:.3f}, Dec {dec[ref]:.3f})"
            )
        # Report every dropped payload so the loss is visible in the log.
        for p, s, k in zip(out, sep, keep):
            # Payload kept (within POINTING_TOL_ARCMIN): nothing to report.
            if not k:
                print(
                    f"  !! {name}: dropping {p['session']} if?_pl{plnum} "
                    f"payload pointed {s:.0f}' away "
                    f"(RA {p['spec'].meta['CRVAL2']:.3f}, "
                    f"Dec {p['spec'].meta['CRVAL3']:.3f})"
                )
        out = [p for p, k in zip(out, keep) if k]
    return out


def combine_position(cfg, name, window, plnums=(0, 1), verbose=True):
    """
    Combine all sessions (and duplicate IFs) for one position and window.

    Returns dict: per_pol {plnum: Spectrum}, stokes_i, exposure, qa rows,
    window, name (schema frozen -- regression + run_all rely on it).

    ``window`` is a key of ``cfg.windows``.  Each pol is the radiometer-
    weighted (EXPOSURE/TSYS**2) average of all its session payloads;
    ``stokes_i`` is the same weighted average of the per-pol spectra (so
    it is exactly (XX+YY)/2 only when the two pols have equal weights,
    and it is a single pol if only one pol was cached).  ``exposure`` is
    {plnum: on-source seconds}.  With ``cfg.staged_flagging`` a channel
    NaN in any input is NaN in the output (nan_policy "any"); otherwise
    NaN inputs are skipped per channel.  Raises RuntimeError if nothing
    is cached for this position/window.
    """
    win_cfg = cfg.windows[window]
    per_pol, exposure, qa = {}, {}, []
    # One average per polarization over all sessions and all IFs of the
    # window (the duplicate 1666 IFs are byte-identical, so including both
    # does not bias the average).
    for plnum in plnums:
        payloads = load_cache(cfg, name, win_cfg["ifnums"], plnum)
        specs = [p["spec"] for p in payloads]
        # No cached sessions for this pol: leave it out of the Stokes I
        # average.
        if not specs:
            continue
        # Staged flagging masks channels differently per session, so any
        # masked channel must be masked in the average (see
        # frame_aware_average's nan_policy docstring for the fake-line
        # mechanism this prevents).
        policy = "any" if getattr(cfg, "staged_flagging", False) else "skip"
        avg = frame_aware_average(specs, weights="tsys", nan_policy=policy)
        per_pol[plnum] = avg
        # The IFs of one window run simultaneously (the 1666 band is two
        # byte-identical windows in AGBT19A_484, ifnums 1,2), so they share one
        # on-source clock time: per session, the mean over its IF payloads,
        # then summed over sessions.  Equal to sum/len(ifnums) when every
        # session has every IF, and still right when a payload is missing
        # (C-B4).
        per_session = {}
        for p in payloads:
            per_session.setdefault(p["session"], []).append(p["exposure"])
        exposure[plnum] = float(
            sum(np.nanmean(v) for v in per_session.values())
        )
        # QA row (schema frozen): n_session_spectra counts payloads, so it
        # is 2x the session count for a duplicate-IF window.
        qa.append(
            dict(
                name=name,
                window=window,
                plnum=plnum,
                pol=cfg.pol_name[plnum],
                n_session_spectra=len(specs),
                exposure_s=exposure[plnum],
                n_int=int(np.nansum([p["n_int"] for p in payloads])),
                n_flagged=int(np.nansum([p["n_flagged"] for p in payloads])),
            )
        )
    # No pol had any cached spectra: nothing to combine for this window.
    if not per_pol:
        raise RuntimeError(f"No cached spectra for {name} {window}")

    # Stokes I from the per-pol averages, in plnum order (the first one is
    # the interpolation reference, so its axis becomes the output axis).
    pol_specs = [per_pol[p] for p in sorted(per_pol)]
    policy = "any" if getattr(cfg, "staged_flagging", False) else "skip"
    stokes_i = frame_aware_average(
        pol_specs, weights="tsys", nan_policy=policy
    )

    # One summary line per pol: payload count, exposure (h), dump flagging.
    if verbose:
        # Print one line per pol from the frozen QA rows.
        for row in qa:
            print(
                f"  {name} {window} {row['pol']}: "
                f"{row['n_session_spectra']} session spectra, "
                f"exp={row['exposure_s']/3600:.2f}h, "
                f"{row['n_flagged']}/{row['n_int']} dumps flagged"
            )
    return dict(
        per_pol=per_pol,
        stokes_i=stokes_i,
        exposure=exposure,
        qa=qa,
        window=window,
        name=name,
    )
