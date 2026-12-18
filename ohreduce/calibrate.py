"""Stage 1: per-session RFI flagging and time-averaging, with a pickle cache.

``reduce_session(cfg, raw_dir)`` reduces one raw session directory.  For
every science source x IF x pol it calibrates (dysh ``getfs``, folded),
flags bad dumps and channels, takes the Tsys-weighted time average and
pickles it to ``cfg.cache_dir/{session}_{name}_if{ifnum}_pl{plnum}.pkl``.
Combinations whose pickle already exists are skipped.

Usage::

    from ohreduce import calibrate

    for raw_dir in cfg.raw_dirs:                   # one call per session
        calibrate.reduce_session(cfg, raw_dir)

    # After changing any flagging setting, rebuild that session's cache:
    calibrate.reduce_session(cfg, raw_dir, overwrite=True)

Two-pass staged flagging (``cfg.staged_flagging=True``; the AGBT25A_129
and Eos recipe)::

    import dataclasses
    import pandas as pd

    for raw_dir in cfg.raw_dirs:                   # pass 1
        calibrate.reduce_session(cfg, raw_dir)
    carriers, table = calibrate.stage5_epoch_carriers(cfg)
    cat, clusters = calibrate.build_global_catalogue(cfg, stage5_table=table)
    pd.DataFrame(list(cat), columns=["center_hz", "halfwidth_hz"]).to_csv(
        cfg.reduced_dir / "stage6_catalogue.csv", index=False)

    cfg2 = dataclasses.replace(cfg, global_carriers_hz=tuple(cat))
    for raw_dir in cfg2.raw_dirs:                  # pass 2: re-test carriers
        calibrate.reduce_session(cfg2, raw_dir, overwrite=True)

Each session takes ~1 min and ~1.6 GB of RAM (AGBT25A_129 IF1); sessions
are independent, so several Python processes can split ``cfg.raw_dirs``.

Two paths, chosen by ``cfg.staged_flagging``:

Legacy path (default) -- two stages of RFI excision, exactly as in the
template:
  Stage 1 (this module): per-dump outlier flagging on the calibrated
           folded waterfall, applied via sdf.flag(intnum=...) so
           getfs/timeaverage drop the dumps with proper Tsys/exposure
           weighting.
  Stage 2 (see ``ohreduce.baseline.stage2_channel_mask``): per-channel
           masking on final averages.

The pickle payload schema written by :func:`reduce_session` is FROZEN:
``dict(spec, session, source, name, ifnum, plnum, exposure, tsys, n_int,
n_flagged)`` (the staged path pops its private ``_*`` QA keys before
pickling, so it writes the same schema) -- the regression harness (and
any human re-running a partial session) reads today's cached pickles, so
this dict's keys/types must not change.

Staged path (``cfg.staged_flagging=True``): :func:`_reduce_staged` runs the
stage 1/2/2b/2m/2c/3/4/6 flagger of :mod:`ohreduce.staged_flagging` on the
topocentric axis, writes a ``*.topo.npy`` sidecar (the channel-aligned
topocentric sky-frequency axis, Hz) next to each pickle, and per-session QA
CSVs.  Session-wide passes over that cache follow:
:func:`stage5_epoch_carriers` -> :func:`apply_recurring_carriers`, and
:func:`build_global_catalogue` -> ``cfg.global_carriers_hz`` -> a second
``reduce_session(overwrite=True)``.

The cache is keyed ONLY on (session, position name, ifnum, plnum): changing
the config does not invalidate it -- re-run with ``overwrite=True``.  A
per-session ``{session}.stage1.json`` records the stage-1 config fields
(``STAGE1_FIELDS``) and ``reduce_session`` warns when they differ.

History: extracted from the AGBT19A_484 project's ``reduction/pipeline.py``
(``detect_bad_dumps``, ``_scan_waterfall``, ``_sources_scans``,
``reduce_session``, ``_cache_path``); the flagging arithmetic is unchanged,
only the project-specific lookups became ``cfg`` fields.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# dysh.fits.gbtfitsload does not emit any warnings.warn() at import time
# (verified: `warnings.simplefilter("error")` around this import raises
# nothing), so no suppression -- narrow or global -- is needed here. If a
# future dysh version starts warning at import, wrap only this import in
# `with warnings.catch_warnings(): warnings.filterwarnings("ignore",
# category=<specific category>)` rather than reinstating a module-level
# `warnings.simplefilter("ignore")`.
from dysh.fits.gbtfitsload import GBTFITSLoad

from .baseline import mad_sigma, velocity_kms, window_channel_index

# --------------------------------------------------------------------------
# Robust statistics helper (verbatim from pipeline.py)
# --------------------------------------------------------------------------


def _is_outlier_high(x, nsigma):
    """One-sided robust outlier test:
    ``x > median(x) + nsigma * MAD-sigma(x)``.

    ``x`` is a 1-D array of per-dump statistics (e.g. each dump's rms).
    Only HIGH outliers are flagged -- RFI adds power, it never removes it.
    NaN entries are ignored for the median/sigma and never flagged.  When the
    MAD sigma is 0 or non-finite (constant or all-NaN input) nothing is
    flagged rather than everything.  Returns a bool array shaped like ``x``.
    """
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    sig = float(mad_sigma(x))
    # Degenerate scatter: a zero sigma would flag every value above the
    # median, so treat "no measurable spread" as "no outliers".
    if not np.isfinite(sig) or sig == 0:
        return np.zeros_like(x, dtype=bool)
    return x > med + nsigma * sig


# --------------------------------------------------------------------------
# Stage 1 -- per-dump flagging
# --------------------------------------------------------------------------


def detect_bad_dumps(
    waterfall,
    win_idx=None,
    edge_frac=0.06,
    sigma_rms=5.0,
    sigma_peak=8.0,
    sigma_win=6.0,
    sigma_broad=5.0,
    broad_width=96,
):
    """Flag whole integrations (dumps) that are RFI outliers.

    Stage 1 of both reduction paths.  Each dump is compared with the scan's
    per-channel median spectrum; a dump is bad when ANY of four per-dump
    statistics is a high outlier (``_is_outlier_high``) among the scan's
    dumps:

      * rms     -- MAD-sigma of the residual over the band  (``sigma_rms``)
      * peak    -- max |residual| over the band             (``sigma_peak``)
      * broad   -- max |residual| after a ``broad_width``-channel boxcar,
                   for wide transients that no single channel shows
                                                            (``sigma_broad``)
      * window  -- max |residual| inside the science window ``win_idx``,
                   so a burst at science velocities is caught even when it
                   is small compared with the whole band    (``sigma_win``)

    Parameters
    ----------
    waterfall : array (ndump, nchan)
        Calibrated folded spectra of one scan [K]; NaN = masked.
    win_idx : int array or None
        Channel indices (into the FULL nchan axis) of the protected velocity
        window; ignored when None or <= 3 channels.
    edge_frac : float
        Fraction of channels dropped at EACH band edge for the rms, peak and
        broad tests (the band edges roll off and are noisy).
    sigma_rms, sigma_peak, sigma_win, sigma_broad : float
        Thresholds in robust sigmas of the corresponding dump statistic.
    broad_width : int
        Boxcar width [channels] of the broad test; 0/1 disables it.

    Returns
    -------
    bad : bool array (ndump,)
        True for dumps to excise.  Needs several dumps to be meaningful (the
        callers skip scans with < 4).
    """
    from scipy.ndimage import uniform_filter1d

    wf = np.asarray(waterfall, float)
    ndump, nchan = wf.shape
    # Inner band [lo, hi): drop the roll-off at both edges.
    lo, hi = int(edge_frac * nchan), int((1 - edge_frac) * nchan)

    # Residual of each dump against the per-channel median over time: this
    # removes the bandpass and any steady line or carrier, leaving what
    # changes from dump to dump.
    work = wf[:, lo:hi]
    resid = work - np.nanmedian(work, axis=0)[None, :]

    # Whole-band tests: elevated noise (rms) and single-channel spikes (peak).
    bad = np.zeros(ndump, bool)
    bad |= _is_outlier_high(mad_sigma(resid, axis=1), sigma_rms)
    bad |= _is_outlier_high(np.nanmax(np.abs(resid), axis=1), sigma_peak)

    # Broad-transient test: smoothing over broad_width channels beats down
    # the noise by ~sqrt(broad_width), exposing a low, wide bump.  NaN -> 0
    # because uniform_filter1d would spread NaN over the whole boxcar.
    if broad_width and broad_width > 1 and (hi - lo) > broad_width:
        sm = uniform_filter1d(
            np.nan_to_num(resid), size=int(broad_width), axis=1, mode="nearest"
        )
        bad |= _is_outlier_high(np.nanmax(np.abs(sm), axis=1), sigma_broad)

    # Science-window test on the FULL-axis channels in win_idx (not trimmed
    # by edge_frac), with its own median so the window statistic is not
    # diluted by the rest of the band.
    if win_idx is not None and len(win_idx) > 3:
        w = wf[:, win_idx]
        rw = w - np.nanmedian(w, axis=0)[None, :]
        bad |= _is_outlier_high(np.nanmax(np.abs(rw), axis=1), sigma_win)

    return bad


def _scan_waterfall(so, max_int=128):
    """Waterfall [ndump, nchan] + reference spectrum + intnums for one FSScan.

    Legacy-path helper.  Reads the calibrated, folded integrations of one
    dysh FSScan one by one with ``so.getspec(i)``.

    Parameters
    ----------
    so : dysh FSScan
        One scan of the ScanBlock returned by ``sdf.getfs(..., fold=True)``.
    max_int : int
        Read at most this many integrations.  NOTE integrations beyond it
        are never examined (and so never flagged) by stage 1.

    Returns
    -------
    (waterfall, ref, intnums)
        ``waterfall`` is a float array (n_ok, nchan) [K] of the integrations
        that could be read and are not all-NaN; ``ref`` is the first such
        integration as a dysh Spectrum (still topocentric), used for its
        spectral axis; ``intnums`` lists the integration index of each
        waterfall row, i.e. the ``intnum`` to pass to ``sdf.flag``.
        ``(None, None, [])`` when nothing could be read.
    """
    spectra, intnums, ref = [], [], None
    n = min(len(so), max_int)
    # Read integration by integration so one unreadable dump is skipped
    # instead of losing the whole scan; intnums keeps the true index of
    # each row because skipped dumps leave gaps.
    for i in range(n):
        # dysh may raise on a corrupt or truncated dump; skip only that dump.
        try:
            sp = so.getspec(i)
            y = np.asarray(sp.flux.value, float).squeeze()
        except Exception:
            continue
        # A fully blanked dump carries no information for the statistics.
        if y.size and np.any(np.isfinite(y)):
            spectra.append(y)
            intnums.append(i)
            # Keep the first good dump as the axis template (still
            # topocentric).
            if ref is None:
                ref = sp
    # Every dump unreadable or all-NaN: tell the caller there is no waterfall.
    if not spectra:
        return None, None, []
    return np.vstack(spectra), ref, intnums


# --------------------------------------------------------------------------
# Per-session reduction with caching
# --------------------------------------------------------------------------


def topocentric_rfi_mask(freq_hz, rfi_topo_hz, throw_hz=None, session=None):
    """Boolean channel mask for fixed-topocentric RFI carriers.

    ``freq_hz`` is the spectrum's topocentric sky-frequency axis.  Each entry
    of ``rfi_topo_hz`` is ``(center_hz, halfwidth_hz)``, masked in every
    session, or ``(center_hz, halfwidth_hz, sessions)``, masked only when
    ``session`` (e.g. ``"s06"``) is in ``sessions`` -- so a carrier whose
    centre wanders between sessions can be masked tightly at its measured
    position instead of widely everywhere.  A carrier present in both
    frequency-switch phases also leaves a negative fold ghost at
    ``center +- throw_hz``, so when ``throw_hz`` is given those windows are
    masked too.

    ``sessions`` must be a collection (tuple/set/frozenset): a bare string
    would be tested by substring (``"s0" in "s06"`` is True).  An entry with
    a session list is skipped when ``session`` is None.

    Returns a bool array (nchan,), True where ``|freq - c| <= halfwidth`` for
    any carrier centre ``c`` (and its ghosts).  Units: Hz throughout.
    """
    f = np.asarray(freq_hz, float)
    mask = np.zeros(f.size, bool)
    # Each catalogue entry is one carrier; OR its window(s) into the mask.
    for entry in rfi_topo_hz:
        center, half = entry[0], entry[1]
        # Session-restricted entry that does not apply to this session.
        if len(entry) > 2 and session not in entry[2]:
            continue
        # The carrier itself, plus (for a known throw) both fold images: in
        # a folded fsw spectrum a carrier in the sig phase also shows up,
        # inverted, one throw away -- on either side, depending on the phase.
        centers = [center]
        # Ghosts only for a frequency-switched scan with a known throw.
        if throw_hz:
            centers += [center - throw_hz, center + throw_hz]
        # Mask +-halfwidth around the carrier and around each ghost centre.
        for c0 in centers:
            mask |= np.abs(f - c0) <= half
    return mask


def fs_throw_hz(index, scans, ifnum, plnum):
    """Frequency-switch throw [Hz] from the SIG=T / SIG=F CRVAL1 of an index.

    ``index`` is the GBTFITSLoad row index (``sdf._index``, a DataFrame with
    SCAN, IFNUM, PLNUM, SIG and CRVAL1 columns).  CRVAL1 is the topocentric
    sky frequency [Hz] of the reference pixel in each phase, so the median
    difference between the two phases is the switching throw.  The sign is
    dropped: callers mask ghosts on both sides.

    Returns None when either phase is absent (not a frequency-switched scan).
    """
    # Rows of this IF/pol in the requested scans; both phases share them.
    g = index[
        index["SCAN"].isin(list(scans))
        & (index["IFNUM"] == ifnum)
        & (index["PLNUM"] == plnum)
    ]
    # SIG is stored as the FITS logical "T"/"F" (sometimes space-padded).
    sig = g[g["SIG"].astype(str).str.strip() == "T"]["CRVAL1"]
    ref = g[g["SIG"].astype(str).str.strip() == "F"]["CRVAL1"]
    # Only one phase present: not frequency-switched, so no throw (no ghosts).
    if sig.empty or ref.empty:
        return None
    # Medians are robust to a stray row; with several tunings in one IF the
    # two medians shift together, so their difference is still the throw.
    return float(abs(np.median(sig) - np.median(ref)))


def cache_path(cfg, session, name, ifnum, plnum):
    """Pickle path of one (session, position, IF, pol) session average.

    ``{cache_dir}/{session}_{name}_if{ifnum}_pl{plnum}.pkl``, e.g.
    ``s05_108+1_if1_pl0.pkl``.  This tuple is the WHOLE cache key: nothing
    about the config is in it, so a config change needs ``overwrite=True``
    (``reduce_session`` warns via the ``{session}.stage1.json`` sidecar).
    The staged path's topocentric sidecar is the same path with suffix
    ``.topo.npy``.  combine.load_cache globs this pattern.
    """
    return cfg.cache_dir / f"{session}_{name}_if{ifnum}_pl{plnum}.pkl"


# Config fields stage 1 reads, recorded per session so a later run with a
# different config can warn instead of silently reusing stale pickles
# (review B-R1).  Callables (source_filter, scan_selector, object_to_name)
# cannot be fingerprinted reliably and are NOT covered.
STAGE1_FIELDS = (
    "windows",
    "restfreqs",
    "protect_kms",
    "rfi_topo_hz",
    "staged_flagging",
    "staged_params",
    "global_carriers_hz",
    "rfi_clean",
)


def _stage1_config(cfg):
    """JSON-normalised values of ``STAGE1_FIELDS`` (repr for odd types)."""
    vals = {k: getattr(cfg, k, None) for k in STAGE1_FIELDS}
    return json.loads(json.dumps(vals, sort_keys=True, default=repr))


def _fingerprint_path(cfg, session):
    """Sidecar ``{cache_dir}/{session}.stage1.json`` (not part of the
    frozen pickle schema)."""
    return cfg.cache_dir / f"{session}.stage1.json"


def _check_fingerprint(cfg, session):
    """Warn if this session's cache was made with a different stage-1
    config.  Returns True when the stored fingerprint matches or none
    exists (caches older than fingerprints are never flagged)."""
    fp = _fingerprint_path(cfg, session)
    if not fp.exists():
        return True
    old = json.loads(fp.read_text())["config"]
    # rfi_clean was called simple_flagging up to 1.1.0.
    if "simple_flagging" in old:
        old["rfi_clean"] = old.pop("simple_flagging")
    new = _stage1_config(cfg)
    changed = sorted(
        k for k in set(old) | set(new) if old.get(k) != new.get(k)
    )
    if changed:
        warnings.warn(
            f"{session}: stage-1 cache was made with a different "
            f"config ({', '.join(changed)} changed); cached pickles "
            f"are reused as-is. Re-run with overwrite=True to apply "
            f"the new config.",
            UserWarning,
            stacklevel=3,
        )
    return not changed


def _write_fingerprint(cfg, session):
    """Record the stage-1 config this session's cache was made with."""
    cfg_vals = _stage1_config(cfg)
    digest = hashlib.sha256(
        json.dumps(cfg_vals, sort_keys=True).encode()
    ).hexdigest()
    _fingerprint_path(cfg, session).write_text(
        json.dumps(
            dict(sha256=digest, config=cfg_vals), indent=1, sort_keys=True
        )
    )


def _sources_scans(sdf, source_filter=None):
    """{OBJECT: [scan, ...]} for science objects in a loaded session.

    ``source_filter`` is a predicate on the stripped OBJECT string; None
    keeps the historical OH_* prefix selection (AGBT19A_484 convention).

    The scan lists cover every IF; per-IF filtering (``select_scans``) and
    the IF/pol selection in getfs happen later.  Returns ``{OBJECT (str,
    stripped): sorted list of int scan numbers}``; non-science objects
    (calibrators, pointing, focus) are dropped by the predicate.
    """
    # No predicate given: keep the AGBT19A_484 OH_* science objects.
    if source_filter is None:

        def source_filter(s):
            return s.startswith("OH_")

    # One entry per index row (every integration/IF/pol/phase); the OBJECT
    # strings are space-padded in SDFITS, hence the strip.
    obj = np.array([str(o).strip() for o in np.asarray(sdf["OBJECT"])])
    scans = np.asarray(sdf["SCAN"]).astype(int)
    out = {}
    # Collapse rows to the unique scan numbers of each selected object.
    for src in np.unique(obj):
        # Calibrators, pointing and focus objects fail the predicate: skip
        # them.
        if not source_filter(src):
            continue
        out[src] = [int(s) for s in sorted(np.unique(scans[obj == src]))]
    return out


def select_scans(cfg, sdf, src, scans, ifnum):
    """Apply ``cfg.scan_selector`` to one (source, ifnum)'s scan list.

    Returns the (possibly reduced) list of scans; an empty list means the
    (source, ifnum) has no scans in this tuning and must be skipped.  With
    no selector configured the input list is returned unchanged.

    Called by reduce_session for every (source, ifnum) before any data are
    read.  The selector receives the loaded GBTFITSLoad, the OBJECT string,
    the scan list (shared between ifnums -- a selector must not edit it in
    place) and the ifnum; its output is coerced to a list of int (a float
    scan number is truncated, not rounded).
    """
    sel = getattr(cfg, "scan_selector", None)
    # getattr keeps configs built before scan_selector existed working.
    if sel is None:
        return list(scans)
    return [int(s) for s in sel(sdf, src, scans, ifnum)]


def _line_guard(
    spec_by_pol,
    partner_idx,
    f_lsr,
    rests,
    cols,
    guard_kms=2.0,
    veto_nsigma=3.0,
    hp_size=41,
):
    """Channels of ``cols`` that a REAL line occupies, and so must not be
    masked.

    A catalogued carrier frequency can drift onto a science velocity in some
    session (38+45's OH lines sit 1-2 km/s from the 1665.614 and 1667.555 MHz
    carriers).  A channel is spared when both OH main lines show same-sign
    signal of at least ``veto_nsigma`` within +-``guard_kms`` at the same LSR
    velocity, in any pol -- the partner-line test of stages 4 and 5, which no
    carrier passes.

    Parameters
    ----------
    spec_by_pol : dict
        ``{plnum: session-average spectrum (nchan,)}`` [K], NaN = masked.
    partner_idx : int array (nchan,) or None
        From ``staged_flagging.partner_line_index``; -1 where a channel has
        no partner (outside the windows, or a single-line IF).
    f_lsr : array (nchan,)
        LSRK sky frequency of each channel [Hz] (for the channel width).
    rests : list of float
        Rest frequencies [Hz] of the lines in this IF.
    cols : bool array (nchan,)
        Candidate channels to mask (stage 6's steady carriers).
    guard_kms : float
        Half-width [km/s] of the search for signal around each channel and
        its partner (absorbs drift and channel-grid mismatch).
    veto_nsigma : float
        Same-sign significance [robust sigma] required at BOTH lines.
    hp_size : int
        Running-median width [channels] of the bandpass high-pass.

    Returns a bool array (nchan,): True where the mask must be lifted.
    Always all-False in a single-line IF (no partner to confirm with).
    """
    from .staged_flagging import C_KMS, _highpass

    out = np.zeros(np.asarray(cols, bool).size, bool)
    # Without a partner line there is no test; nothing is spared.
    if partner_idx is None or not np.any(np.asarray(partner_idx) >= 0):
        return out
    # Channel width in km/s (radio convention, mean rest frequency) and the
    # guard half-width in channels, at least one.
    dv = (
        float(np.median(np.abs(np.diff(f_lsr))))
        / float(np.mean(rests))
        * C_KMS
    )
    w = max(int(round(guard_kms / abs(dv))), 1)
    # Per-pol significance spectra: high-pass away the bandpass, then
    # divide by the MAD sigma of the inner 88% of the band (edges excluded).
    # Masked channels become 0 sigma so they can neither confirm nor veto.
    zs = []
    # One z spectrum per pol, built from that pol's session average.
    for y in spec_by_pol.values():
        hp = _highpass(np.asarray(y, float), hp_size)
        n = hp.size
        s = float(mad_sigma(hp[int(0.06 * n) : int(0.94 * n)]))
        zs.append(
            np.nan_to_num(hp / s) if np.isfinite(s) and s > 0 else np.zeros(n)
        )
    # For each candidate: look for same-sign signal in +-w channels around
    # it AND around its partner, in the same pol.  A real OH line (emission
    # or absorption) appears in both main lines at one velocity; a carrier
    # has no image ~350 km/s away.
    for c in np.flatnonzero(np.asarray(cols, bool)):
        j = partner_idx[c]
        # Channel without a partner (outside the windows): cannot be confirmed.
        if j < 0:
            continue
        # Test each pol on its own; one pol showing a real line is enough.
        for z in zs:
            own = z[max(c - w, 0) : c + w + 1]
            oth = z[max(j - w, 0) : j + w + 1]
            # Same-sign signal at BOTH main lines: a real OH line, so lift the
            # mask.
            if (own.max() >= veto_nsigma and oth.max() >= veto_nsigma) or (
                own.min() <= -veto_nsigma and oth.min() <= -veto_nsigma
            ):
                out[c] = True
                break
    return out


def _nan_fill_masked(spec, extra_mask=None):
    """NaN every masked channel of a time-averaged Spectrum, in place.

    ``flux.value`` ignores the mask, and downstream combines read it, so a
    masked channel must carry NaN in the data itself.

    ``spec`` is a dysh Spectrum (modified in place: data, ``_data`` mask and
    ``spec.mask``); ``extra_mask`` is an optional bool array (nchan,) of
    further channels to mask.  Returns the TOTAL number of masked channels
    afterwards (existing mask + extra), not just the newly masked ones.
    """
    d = spec._data
    # Union of the Spectrum's own mask and the caller's extra channels.
    m = np.ma.getmaskarray(d)
    # Caller's extra channels (e.g. the RFI union) join the existing mask.
    if extra_mask is not None:
        m = m | np.asarray(extra_mask, bool)
    # Write NaN into a float copy of the data, then re-wrap it with the mask
    # so both views (masked array and raw values) agree.
    data = np.array(np.ma.getdata(d), float, copy=True)
    data[m] = np.nan
    spec._data = np.ma.array(data, mask=m)
    # Keep the public mask attribute in sync where dysh/specutils allow it;
    # some versions make it read-only, and the data already carry the NaNs.
    try:
        spec.mask = m
    except Exception:
        pass
    return int(m.sum())


def _protect_mask_topo(cfg, spec, ifnum):
    """Channels inside protect_kms of ANY line in this IF, from a topocentric
    Spectrum.

    ``spec`` is one integration still on its topocentric axis (it is not
    modified: ``with_frame`` returns a copy).  The protected velocity window
    is evaluated in LSRK, where ``protect_kms`` is defined, but the result is
    a channel mask, so it applies unchanged to the topocentric data.
    Returns bool (nchan,).  Unlike stage 1's ``ref_restfreq`` window, this
    covers every line of the IF (both OH 1665 and 1667 in a shared IF).
    """
    f_lsr = spec.with_frame("lsrk").spectral_axis.to_value("Hz")
    return _line_protect_mask(cfg, f_lsr, ifnum)


def _line_protect_mask(cfg, f_lsr, ifnum):
    """Channels of an LSRK frequency axis [Hz] inside ANY line's protected
    range.

    Every line of every window containing ``ifnum`` is protected in its own
    radio-velocity frame, with its own range (``cfg.line_protect_kms``: the
    window's per-line ``"protect_kms"`` entry, else ``cfg.protect_kms``),
    plus its fold ghosts at -+throw when the window sets
    ``"protect_ghosts"`` (``cfg.line_protect_list``).
    Returns bool (nchan,).
    """
    from .staged_flagging import C_KMS

    f_lsr = np.asarray(f_lsr, float)
    m = np.zeros(f_lsr.size, bool)
    # Every line of every window that contains this IF.
    for wname, w in cfg.windows.items():
        # Only windows recorded in this IF.
        if ifnum not in w["ifnums"]:
            continue
        # Radio-convention LSRK velocity of each channel w.r.t. each line
        # (and each ghost range, which is on its line's axis).
        for rest, (lo, hi) in zip(*cfg.line_protect_list(wname)):
            v = C_KMS * (rest - f_lsr) / rest
            m |= (v >= lo) & (v <= hi)
    return m


def _reduce_staged(
    cfg,
    sdf,
    session,
    src,
    name,
    scans,
    ifnum,
    plnums,
    fdnum,
    verbose=True,
    capture=None,
):
    """Staged flagging for one (session, source, IF).

    Returns ``({plnum: payload}, candidates)``.

    Detection happens at the finest level where each target is visible, and
    masking at the level where spectra are combined -- a channel flagged in
    any scan or pol is masked in every scan and pol of the session, so the
    time-average never mixes inputs with different coverage (which turns
    their pre-baseline offsets into fake lines).

      1  whole bad dumps                       (per scan, per pol)
      2  per-channel cells on the waterfall    (per scan, per pol)
      2b per channel on each SCAN average, inside the science window: diffuse
         OH is invisible in one scan, so a narrow outlier there is RFI unless
         the partner main line confirms it at the same LSR velocity
      3  dysh ScanBlock.timeaverage honouring the masks (topocentric axis; no
         Spectrum.average, whose frame rebuild is the dysh 1.0.1 bug)
      4  per channel on the SESSION average, both pols; in-window candidates
         kept only when the partner line confirms them (or, in a single-line
         IF, when they are unpolarized)

    Opt-in stages, switched on by keys of ``cfg.staged_params``:
      2m ("moments")      higher-moment burst test over each channel's time
                          series; reported, and excised with excise=True
      2c ("scan_quality") drop whole scans whose window-scale delay power
                          (baseline wander) is too high
      6  (``cfg.global_carriers_hz`` non-empty) re-test the global carrier
         catalogue on this session's waterfalls; bursts are excised per
         dump, steady carriers mask the channel unless ``_line_guard``
         finds a real line there
    Finally the cfg.rfi_topo_hz carriers (and fold ghosts) join the union.

    Parameters
    ----------
    cfg : ProjectConfig
    sdf : GBTFITSLoad
        The loaded session (shared across calls; not flagged by this path).
    session, src, name : str
        Session label ("s05"), OBJECT string, and position name.
    scans : list of int
        Scans of this source in this tuning (after ``select_scans``).
    ifnum, fdnum : int
    plnums : tuple of int
        Pols to reduce TOGETHER: the union mask is shared by exactly these.
    verbose : bool
        Unused here (reduce_session prints the per-pol summaries).
    capture : dict or None
        If a dict, filled with the raw folded waterfalls and every stage's
        masks (for ``ohreduce.waterfall``); None (the default) records
        nothing.  Never changes the result.

    Returns
    -------
    (out, cand)
        ``out`` is ``{plnum: payload}`` where payload is the frozen pickle
        dict (spec = LSRK-framed, NaN-masked session average) plus private
        ``_*`` QA keys that reduce_session pops before pickling;
        ``cand`` is the stage-4 candidate DataFrame (or None).  ``({}, None)``
        when getfs or timeaverage failed for every pol, or when no scan of
        any pol has the >= 4 integrations the flagging stages need (the
        source is skipped with a note instead of aborting the session;
        review B-B1).
    """
    from .staged_flagging import (
        bad_scans_by_delay,
        carrier_waterfall_flags,
        partner_line_index,
        scan_channel_flags,
        scan_delay_ratio,
        session_carrier_mask,
        steady_line_veto,
        sumthreshold_mask,
        waterfall_channel_mask,
        waterfall_moment_flags,
    )
    from dysh.spectra.scan import ScanBlock

    # Per-stage kwargs overrides; {} when staged_params is None.
    params = dict(getattr(cfg, "staged_params", None) or {})
    # Every line in this IF and its rest frequency [Hz] (two for the shared
    # OH 1665/1667 IF, which enables the partner-line test).
    lines = [
        ln
        for w in cfg.windows.values()
        if ifnum in w["ifnums"]
        for ln in w["lines"]
    ]
    rests = [cfg.restfreqs[ln] for ln in lines]
    # Each line's own protected range, in line order (review B-4: the partner
    # map used the global protect_kms while the protect mask used these).
    line_ranges = [
        cfg.line_protect_kms(wn, ln)
        for wn, w in cfg.windows.items()
        if ifnum in w["ifnums"]
        for ln in w["lines"]
    ]
    # Stage-2b kwargs; "steady_veto" (True or a kwargs dict for
    # staged_flagging.steady_line_veto) is consumed here, not passed on.
    s2b = dict(params.get("stage2b", {}))
    veto_kw = s2b.pop("steady_veto", None)
    veto_kw = {} if veto_kw is True else (dict(veto_kw) if veto_kw else None)
    results2b = []  # (flags, z) per scan average, for the veto
    # blocks: {plnum: ScanBlock with masks}; qa: {plnum: per-pol counters}.
    blocks, qa = {}, {}
    moment_rows = []
    # Session-wide channel state, set from the FIRST usable scan and shared
    # by every scan and pol: scanmask (stage 2b union), partner/protect
    # channel maps, and the topocentric/LSRK frequency axes [Hz].
    scanmask = None
    partner = protect = f_topo = f_lsr = None
    # capture: per pol, one record per scan (keyed by the ScanBlock entry)
    cap_scans = {}
    if capture is not None:
        capture["scans"] = {}
    # ---- stages 1, 2, 2b (and 2m, 2c) per pol, scan by scan ----
    for plnum in plnums:
        # Calibrate + fold this pol; flags already in sdf are honoured.
        # A failing pol is skipped and simply absent from the output.
        try:
            sb = sdf.getfs(
                scan=scans,
                fdnum=fdnum,
                ifnum=ifnum,
                plnum=plnum,
                fold=True,
                apply_flags=True,
            )
        except Exception as e:
            print(
                f"  ! getfs failed {session} {name} if{ifnum} pl{plnum}: {e}"
            )
            continue
        n_int = n_bad = n_cells = n_st = 0
        wander = []
        if capture is not None:
            capture["scans"][plnum] = []
        kept = []  # (scan, waterfall after stages 1-2) for the moment test
        for so in sb:
            # cal: masked array (ndump, nchan) [K] of folded calibrated
            # dumps.  Fewer than 4 dumps cannot support the robust per-dump
            # statistics, so such scans are left unflagged (and unused).
            cal = so.calibrated
            # Too few dumps (or no calibrated data): skip this scan.
            if cal is None or len(cal) < 4:
                continue
            wf = np.ma.filled(np.ma.asarray(cal, float), np.nan)
            ref = so.getspec(0)
            # First usable scan: freeze the session's channel geometry.  The
            # topocentric axis is read BEFORE set_frame below changes ref.
            if f_topo is None:
                f_topo = ref.spectral_axis.to_value("Hz")
                f_lsr = ref.with_frame("lsrk").spectral_axis.to_value("Hz")
                protect = _protect_mask_topo(cfg, ref, ifnum)
                partner = partner_line_index(f_lsr, rests, line_ranges)
                scanmask = np.zeros(f_topo.size, bool)
            # Stage 1: whole bad dumps, with the science window placed on
            # this scan's own LSRK velocity axis (reference line of the IF).
            ref.set_frame("lsrk")
            vel = velocity_kms(ref, cfg.ref_restfreq(ifnum))
            win_idx = window_channel_index(
                vel, cfg.protect_ranges(cfg.window_of(ifnum))
            )
            bad = detect_bad_dumps(wf, win_idx=win_idx)  # 1
            # Stage 2: per-cell (dump x channel) flags on the waterfall with
            # the bad dumps already blanked, so they do not set the noise.
            wf2 = np.where(bad[:, None], np.nan, wf)
            m2 = waterfall_channel_mask(wf2, **params.get("stage2", {}))  # 2
            # 2s (opt-in): SumThreshold on the same residual, for moderate RFI
            # extended in frequency or time below the stage-2 cell cut.
            mst = None
            if params.get("sumthreshold") is not None:
                mst = (
                    sumthreshold_mask(wf2, prior=m2, **params["sumthreshold"])
                    & ~m2
                )
                mst[bad] = False
                n_st += int(mst.sum())
            m2s = m2 if mst is None else (m2 | mst)
            # Apply both as a dysh mask on the calibrated data: timeaverage
            # (np.ma.average) then drops them with proper Tsys weighting,
            # and a fully masked dump is also dropped from EXPOSURE.
            cal.mask = np.ma.getmaskarray(cal) | bad[:, None] | m2s
            kept.append((so, np.where(m2s, np.nan, wf2)))
            if capture is not None:
                rec = dict(
                    scan=int(getattr(so, "scan", -1)),
                    wf=wf.astype(np.float32),
                    stage1=bad.copy(),
                    stage2=m2.copy(),
                    sumthreshold=None if mst is None else mst.copy(),
                    moments=None,
                    stage6=None,
                    dropped=False,
                )
                capture["scans"][plnum].append(rec)
                cap_scans[id(so)] = rec
            # QA counters; stage-2 cells are counted only in good dumps.
            n_int += len(bad)
            n_bad += int(bad.sum())
            n_cells += int(m2[~bad].sum())
            # Stage 2b on this scan's average (OR-ed into the session-wide
            # scanmask) and the 2c wander ratio of the same average.  A
            # failure costs only this scan's 2b test; NaN never drops a scan.
            try:  # 2b
                sa = np.ma.filled(
                    np.ma.asarray(so.timeaverage(weights="tsys")._data, float),
                    np.nan,
                )
                fl2b, z2b = scan_channel_flags(
                    sa, protect, partner, return_z=True, **s2b
                )
                scanmask |= fl2b
                results2b.append((fl2b, z2b))
                wander.append(scan_delay_ratio(f_lsr, sa, rests))
            except Exception as e:
                print(
                    f"  ! scan average failed {session} {name} if{ifnum} "
                    f"pl{plnum}: {e}"
                )
                wander.append(np.nan)
        # 2m: higher moments over time (opt-in diagnostic): channels with
        #     sparse bursts below the stage-2 cell cut.  Reported always when
        #     enabled; their burst dumps are excised only with excise=True.
        mp = params.get("moments")
        n_mom = n_mom_cells = 0
        if mp is not None and kept:
            # Copy before popping "excise" so cfg.staged_params is untouched.
            mp = dict(mp)
            excise = bool(mp.pop("excise", False))
            # Pooled over every scan of this pol: sparse bursts show up as
            # skew/kurtosis of a channel's time series.
            mom = waterfall_moment_flags([w for _, w in kept], **mp)
            chans = mom["channels"]
            n_mom = int(chans.sum())
            # Excise only the burst cells (not the channel) of each scan.
            if excise:
                # kept and cell_masks share scan order; OR each scan's burst
                # cells in.
                for (so, _), cm in zip(kept, mom["cell_masks"]):
                    so.calibrated.mask = np.ma.getmaskarray(so.calibrated) | cm
                    n_mom_cells += int(cm.sum())
                    if id(so) in cap_scans:
                        cap_scans[id(so)]["moments"] = cm.copy()
            # One CSV row per flagged channel, for the session report.
            if n_mom and f_topo is not None:
                # Record each moment-flagged channel at its topocentric
                # frequency.
                for c in np.flatnonzero(chans):
                    moment_rows.append(
                        dict(
                            session=session,
                            source=src,
                            name=name,
                            ifnum=ifnum,
                            plnum=plnum,
                            freq_hz=float(f_topo[c]),
                            in_protect=bool(protect[c]),
                            z_skew=float(mom["z_skew"][c]),
                            z_kurt=float(mom["z_kurt"][c]),
                            n=int(mom["n"][c]),
                            excised=excise,
                        )
                    )
        # 2c: drop whole scans with window-scale baseline wander (opt-in):
        # delay power at 5-35 us over the scan's own white floor
        sq = params.get("scan_quality")
        n_drop = 0
        if sq is not None:
            # `usable` is filtered exactly like the loop above, so it lines
            # up one-to-one with `wander`.
            usable = [
                so
                for so in sb
                if so.calibrated is not None and len(so.calibrated) >= 4
            ]
            bad_sc = bad_scans_by_delay(wander, **sq)
            # Rebuild the block without the wandering scans, but never drop
            # them all (a pol with no data at all would be worse).  Short
            # scans are left out of the rebuilt block too.
            if bad_sc.any() and (~bad_sc).sum() >= 1:
                sb = ScanBlock([so for so, b in zip(usable, bad_sc) if not b])
                n_drop = int(bad_sc.sum())
                for so, b in zip(usable, bad_sc):
                    if b and id(so) in cap_scans:
                        cap_scans[id(so)]["dropped"] = True
        blocks[plnum] = sb
        # n_mom = -1 marks "moments stage off" for the report.
        qa[plnum] = dict(
            n_int=n_int,
            n_bad=n_bad,
            n_cells=n_cells,
            n_drop=n_drop,
            n_st=n_st if params.get("sumthreshold") is not None else -1,
            wander=[float(w) for w in wander],
            n_mom=n_mom if mp is not None else -1,
            n_mom_cells=n_mom_cells,
        )
    # getfs failed for every pol: nothing to average.
    if not blocks:
        return {}, None
    # No scan of any pol had >= 4 dumps, so stages 1-2 never ran and there
    # is no topocentric axis: skip this source rather than crash (B-B1).
    if f_topo is None:
        print(
            f"  ! {session} {name} if{ifnum}: no scan with >= 4 integrations; "
            f"skipped"
        )
        return {}, None
    # 6  targeted re-test of the global carrier catalogue, where its time
    #    structure is visible.  A catalogued carrier is a candidate in every
    #    session but present in few (median 0.77 sigma), and masking it
    #    everywhere costs 7-17% of the integration window once a position's
    #    sessions are combined.  Bursts are excised dump by dump; only a
    #    genuinely steady carrier costs the whole channel, in that session.
    stage6 = np.zeros(f_topo.size, bool)
    cat = tuple(getattr(cfg, "global_carriers_hz", ()) or ())
    n6_dump = 0
    if cat:
        # Channels covered by catalogue entries on this session's
        # topocentric axis (no fold ghosts: only the carriers are re-tested).
        cols = np.flatnonzero(
            topocentric_rfi_mask(f_topo, cat, session=session)
        )
        if cols.size:
            # Pool every usable scan of every pol, so the steady/bursty
            # decision sees the session's full integration time.
            wfs, where = [], []
            # Every pol's block (after any 2c scan drops).
            for p, sb in blocks.items():
                # Each scan of this pol's block.
                for so in sb:
                    # Same >= 4 dump filter as stages 1-2, so short scans stay
                    # out.
                    if so.calibrated is not None and len(so.calibrated) >= 4:
                        wfs.append(
                            np.ma.filled(
                                np.ma.asarray(so.calibrated, float), np.nan
                            )
                        )
                        where.append((p, so))
            dumps, steady, _ = carrier_waterfall_flags(
                wfs, cols, **params.get("stage6", {})
            )
            # Bursts: mask the flagged (dump, carrier-channel) cells only.
            for (p, so), dm in zip(where, dumps):
                m = np.ma.getmaskarray(so.calibrated).copy()
                m[:, cols] |= dm
                so.calibrated.mask = m
                n6_dump += int(dm.sum())
                if id(so) in cap_scans:
                    c6 = np.zeros(m.shape, bool)
                    c6[:, cols] = dm
                    cap_scans[id(so)]["stage6"] = c6
            # Steady carriers: candidates for masking the whole channel.
            stage6[cols[steady]] = True
    # 2b veto (opt-in, review B-2): in an IF with no partner line, drop the
    #    channels whose feature is steady over every scan and pol (a line),
    #    leaving them to stages 4 and 6.
    if (
        veto_kw is not None
        and results2b
        and not np.any(np.asarray(partner) >= 0)
    ):
        scanmask = steady_line_veto(results2b, **veto_kw)
    # 3  time-average each pol on the topocentric axis.  The session-wide
    #    stage-2b channels are masked in every scan first, so all scans and
    #    pols enter the average with the same coverage.
    tas = {}
    for p, sb in blocks.items():  # 3
        # Each scan of this pol's block gets the session-wide 2b channels.
        for so in sb:
            # Only scans that went through stages 1-2 (>= 4 dumps) are touched.
            if so.calibrated is not None and len(so.calibrated) >= 4:
                so.calibrated.mask = (
                    np.ma.getmaskarray(so.calibrated) | scanmask[None, :]
                )
        # A failing timeaverage drops only this pol from the session output.
        try:
            tas[p] = sb.timeaverage(weights="tsys")
        except Exception as e:
            print(
                f"  ! timeaverage failed {session} {name} if{ifnum} pl{p}: {e}"
            )
    # No pol could be averaged: no pickle for this (source, IF).
    if not tas:
        return {}, None
    # Inputs for stage 4: the fsw throw [Hz] (from the lowest surviving
    # pol; both pols share the tuning), the LSR/topocentric frequency ratio
    # recorded with the candidates, and each pol's average with NaN holes.
    p0 = sorted(tas)[0]
    lsr_ratio = float(np.nanmedian(f_lsr / f_topo))
    throw = fs_throw_hz(sdf._index, scans, ifnum, p0)
    spec = {
        p: np.ma.filled(np.ma.asarray(tas[p]._data, float), np.nan)
        for p in tas
    }
    masks4, cand = session_carrier_mask(
        f_topo,
        spec,
        protect,
        throw_hz=throw,
        partner_idx=partner,
        **params.get("stage4", {}),
    )  # 4
    rfi = tuple(getattr(cfg, "rfi_topo_hz", ()) or ())
    # ONE mask for all pols: the pols carry different pre-baseline offsets
    # (hundreds of mK), so a channel kept in one pol but masked in the other
    # makes the Stokes-I average jump to the survivor (40+42 OH1667, +200 mK).
    # Stage 6 steady carriers are spared where both OH main lines show a
    # real line at that velocity (a carrier drifted onto the science line).
    if stage6.any():
        stage6 &= ~_line_guard(
            spec,
            partner,
            f_lsr,
            rests,
            stage6,
            **params.get("stage6_guard", {}),
        )
    # Union over stages 2b, 6, 4 (every pol), anything already masked or
    # non-finite in ANY pol, and the configured topocentric carriers.
    union = scanmask.copy() | stage6
    # Fold each pol's stage-4 mask and its masked/non-finite channels in.
    for p, ta in tas.items():
        union |= masks4.get(p, np.zeros(f_topo.size, bool))
        union |= np.ma.getmaskarray(ta._data) | ~np.isfinite(spec[p])
    # Configured topocentric carriers (and their fold ghosts) as well.
    if rfi:
        union |= topocentric_rfi_mask(f_topo, rfi, throw, session=session)
    # Opt-in "prefold": union channels that are pure fold ghosts of a positive
    # carrier are refilled from the clean half-spectrum (ohreduce.prefold).
    # Everything else is untouched; any failure falls back to the union.
    recovered, rec_vals = None, {}
    pf = params.get("prefold")
    if pf is not None and throw:
        from . import prefold as _pf

        try:
            D = _pf.signed_throw_hz(sdf._index, scans, ifnum, p0)
            halves = {
                p: _pf.half_averages(
                    sdf, blocks[p], scans, fdnum, ifnum, p, f_topo, D
                )
                for p in tas
            }
            # Channels masked for a reason other than a ghost are never
            # refilled.
            exclude = scanmask | stage6
            if rfi:
                exclude = exclude | topocentric_rfi_mask(
                    f_topo, rfi, None, session=session
                )
            for p, ta in tas.items():
                exclude = (
                    exclude
                    | np.ma.getmaskarray(ta._data)
                    | ~np.isfinite(spec[p])
                )
            recovered, rec_vals, _, _ = _pf.recover_ghost_channels(
                f_topo,
                spec,
                halves,
                union,
                D,
                exclude=exclude,
                **{**_pf.DEFAULTS, **dict(pf)},
            )
        except Exception as e:
            print(
                f"  ! prefold failed {session} {name} if{ifnum}: {e}; union "
                "kept"
            )
            recovered = None
    if capture is not None:
        capture.update(
            session=session,
            source=src,
            name=name,
            ifnum=ifnum,
            throw_hz=throw,
            f_topo=f_topo,
            f_lsr=f_lsr,
            protect=protect,
            stage2b=scanmask.copy(),
            stage6_steady=stage6.copy(),
            stage4={
                p: masks4.get(p, np.zeros(f_topo.size, bool)).copy()
                for p in tas
            },
            rfi=(
                topocentric_rfi_mask(f_topo, rfi, throw, session=session)
                if rfi
                else np.zeros(f_topo.size, bool)
            ),
            union=union.copy(),
            prefold=None if recovered is None else recovered.copy(),
            average_flagged={},
            params=params,
        )
    # Apply the one union to every pol while still topocentric, THEN move
    # the spectrum to LSRK for the cross-session combine.
    out = {}
    # Per pol: mask, convert to LSRK, and build the cache payload.
    for p, ta in tas.items():
        final = union
        if recovered is not None and recovered.any():
            data = np.array(np.ma.getdata(ta._data), float, copy=True)
            data[recovered] = rec_vals[p][recovered]
            ta._data = np.ma.array(data, mask=np.ma.getmaskarray(ta._data))
            final = union & ~recovered
        n_masked = _nan_fill_masked(ta, final)
        if capture is not None:
            capture["average_flagged"][p] = np.ma.filled(
                np.ma.asarray(ta._data, float), np.nan
            ).copy()
        ta.set_frame("lsrk")
        # Frozen payload keys first; the _* keys are popped by
        # reduce_session (note _n_stage4 is the WHOLE union, not stage 4).
        out[p] = dict(
            spec=ta,
            session=session,
            source=src,
            name=name,
            ifnum=ifnum,
            plnum=p,
            exposure=float(ta.meta.get("EXPOSURE", np.nan)),
            tsys=float(ta.meta.get("TSYS", np.nan)),
            n_int=qa[p]["n_int"],
            n_flagged=qa[p]["n_bad"],
            _f_topo=f_topo,
            _n_masked=n_masked,
            _n_cells=qa[p]["n_cells"],
            _n_stage4=int(union.sum()),
            _n_scan=int(scanmask.sum()),
            _n_drop=qa[p]["n_drop"],
            _wander=qa[p]["wander"],
            _n_stage6=int(stage6.sum()),
            _n_stage6_dump=n6_dump,
            _n_moments=qa[p]["n_mom"],
            _n_moment_cells=qa[p]["n_mom_cells"],
            _moment_rows=[r for r in moment_rows if r["plnum"] == p],
        )
        if recovered is not None:
            out[p]["_prefold"] = recovered.copy()
        if qa[p]["n_st"] >= 0:
            out[p]["_n_sumthreshold"] = qa[p]["n_st"]
    # Tag the stage-4 candidates for the per-session CSV, which
    # build_global_catalogue later reads.
    if cand is not None:
        cand = cand.assign(
            session=session,
            source=src,
            name=name,
            ifnum=ifnum,
            lsr_ratio=lsr_ratio,
        )
    return out, cand


def reduce_session(
    cfg, path, plnums=(0, 1), fdnum=0, overwrite=False, verbose=True
):
    """
    Stage-1 flag + Tsys-weighted time-average every (source, IF, pol) of one
    session; pickle each averaged Spectrum (+ QA metadata) to the cache.

    Parameters
    ----------
    cfg : ProjectConfig
    path : str or Path
        One raw session directory, ``{sdfits_dir}/{project}_NN.raw.vegas``;
        the session label becomes "sNN".
    plnums : tuple of int
        Polarizations to reduce (GBT L-band: 0 and 1).
    fdnum : int
        Feed (beam) number; 0 for the single-beam L-band receiver.
    overwrite : bool
        Re-reduce even when the pickle exists.  The cache is keyed only on
        (session, name, ifnum, plnum), so this is REQUIRED after any config
        change (flagging parameters, rfi_topo_hz, global_carriers_hz, ...).
        A UserWarning names the changed ``STAGE1_FIELDS`` when it is
        forgotten (callables such as scan_selector are not tracked).
    verbose : bool
        Print one summary line per (source, IF, pol).

    Every science OBJECT (``cfg.source_filter``) x every IF in
    ``cfg.windows`` x ``plnums`` whose pickle is missing is reduced:

      * legacy path: stage 1 per scan (``detect_bad_dumps``) applied through
        ``sdf.flag``, then ``getfs(...).timeaverage(weights="tsys")``,
        ``cfg.rfi_topo_hz`` masked on the topocentric axis, then LSRK.
      * staged path (``cfg.staged_flagging``): ``_reduce_staged`` for all
        pols of one (source, IF) together whenever any is missing (one
        shared mask; review B-B2), plus a ``*.topo.npy``
        sidecar per pickle and the carrier-candidate / moment CSVs.

    Writes ``{cache_dir}/{session}_{name}_if{ifnum}_pl{plnum}.pkl`` (frozen
    schema, see module docstring) and ``{cache_dir}/{session}_flags.csv``.
    The per-session CSVs are rewritten from THIS call's rows only.

    Returns the list of flag-row dicts (per scan in the legacy path, per
    pol in the staged path); ``[]`` when every pickle already exists.
    """
    path = Path(path)
    # "AGBT19A_484_05.raw.vegas" -> "s05": the session label in every cache
    # file name and QA table.
    session = path.name.replace(".raw.vegas", "").replace(
        cfg.project + "_", "s"
    )
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    # Every IF named by any window; IFs outside cfg.windows are ignored.
    all_ifnums = sorted({i for w in cfg.windows.values() for i in w["ifnums"]})

    flag_rows = []
    todo = []
    sdf = GBTFITSLoad(path)
    # Build the work list: (source, name, scans, ifnum, plnum) for every
    # combination whose pickle is missing (or all of them on overwrite).
    # Pickle existence decides what is reduced; config drift only warns.
    srcs = _sources_scans(sdf, getattr(cfg, "source_filter", None))
    # Each science object, with its scans across all IFs.
    for src, scans in srcs.items():
        name = cfg.object_to_name(src)
        # Each configured IF; the selector may cut scans per tuning.
        for ifnum in all_ifnums:
            scans_if = select_scans(cfg, sdf, src, scans, ifnum)
            # The selector says this source has no scans in this IF's
            # tuning: skip it entirely (no pickle).
            if not scans_if:
                continue
            # Each requested pol is its own pickle.
            for plnum in plnums:
                cp = cache_path(cfg, session, name, ifnum, plnum)
                # Missing pickle (or forced re-reduction): queue it.
                if overwrite or not cp.exists():
                    todo.append((src, name, scans_if, ifnum, plnum))
    # A cache made under a different stage-1 config is reused silently
    # unless we say so (review B-R1).  The fingerprint is (re)written after
    # this run unless that would hide stale pickles left by a partial run.
    same_cfg = overwrite or _check_fingerprint(cfg, session)
    # Nothing missing: the stage-1 cache already covers this session.
    if not todo:
        # Report the skip only in verbose mode.
        if verbose:
            print(f"{session}: cache complete, skipping")
        return []

    # ---------------- staged path ----------------
    if getattr(cfg, "staged_flagging", False):
        # Group per (source, scans, IF): the staged flagger builds ONE mask
        # shared by the pols it is given.  If ANY pol of a group is missing,
        # re-reduce ALL requested pols of that group, so a partial cache (one
        # pol pickled) cannot leave the pols with different masks (review
        # B-B2); the cached pol's pickle is rewritten with the shared mask.
        groups = {}
        moment_rows_all = []
        for src, name, scans, ifnum, plnum in todo:
            groups[(src, name, tuple(scans), ifnum)] = list(plnums)
        cands = []
        # One staged reduction (one shared mask) per group.
        for (src, name, scans, ifnum), pls in groups.items():
            out, cand = _reduce_staged(
                cfg,
                sdf,
                session,
                src,
                name,
                list(scans),
                ifnum,
                tuple(sorted(pls)),
                fdnum,
                verbose,
            )
            # Keep non-empty stage-4 candidate tables for the session CSV.
            if cand is not None and len(cand):
                cands.append(cand)
            # Per pol: write the topocentric sidecar, strip the private QA
            # keys so the pickle keeps the frozen schema, pickle, and record
            # a QA row.
            for p, pay in out.items():
                cp = cache_path(cfg, session, name, ifnum, p)
                np.save(cp.with_suffix(".topo.npy"), pay.pop("_f_topo"))
                rec = pay.pop("_prefold", None)
                n_st = pay.pop("_n_sumthreshold", None)
                if rec is not None:
                    # Channels refilled at half weight (topocentric indices).
                    np.save(cp.with_suffix(".prefold.npy"), rec)
                extra = {
                    k: pay.pop(k)
                    for k in (
                        "_n_masked",
                        "_n_cells",
                        "_n_stage4",
                        "_n_scan",
                        "_n_drop",
                        "_wander",
                        "_n_stage6",
                        "_n_stage6_dump",
                        "_n_moments",
                        "_n_moment_cells",
                        "_moment_rows",
                    )
                }
                moment_rows_all.extend(extra["_moment_rows"])
                # Pickle the frozen-schema payload: this is the stage-1 cache
                # entry.
                with open(cp, "wb") as f:
                    pickle.dump(pay, f)
                flag_rows.append(
                    dict(
                        session=session,
                        source=src,
                        name=name,
                        ifnum=ifnum,
                        plnum=p,
                        n_int=pay["n_int"],
                        n_flagged=pay["n_flagged"],
                        n_cells_stage2=extra["_n_cells"],
                        n_chan_stage2b=extra["_n_scan"],
                        n_scans_dropped=extra["_n_drop"],
                        wander_ratios=";".join(
                            f"{w:.2f}" for w in extra["_wander"]
                        ),
                        n_chan_stage4=extra["_n_stage4"],
                        n_chan_stage6=extra["_n_stage6"],
                        n_cells_stage6=extra["_n_stage6_dump"],
                        n_chan_moments=extra["_n_moments"],
                        n_cells_moments=extra["_n_moment_cells"],
                        n_chan_masked=extra["_n_masked"],
                    )
                )
                if rec is not None:
                    flag_rows[-1]["n_chan_prefold"] = int(rec.sum())
                if n_st is not None:
                    flag_rows[-1]["n_cells_sumthreshold"] = int(n_st)
                # One-line per-pol summary; the moments part appears only
                # when that stage is on (n_moments = -1 when off).
                if verbose:
                    print(
                        f"  {session} {name} if{ifnum} pl{p}: stage1 "
                        f"{pay['n_flagged']}/{pay['n_int']} dumps, stage2 "
                        f"{extra['_n_cells']} cells, scan-level "
                        f"{extra['_n_scan']} chan, "
                        f"{extra['_n_drop']} scans dropped (wander), "
                        f"stage6 {extra['_n_stage6']} chan + "
                        f"{extra['_n_stage6_dump']} dump-cells, "
                        + (
                            f"moments {extra['_n_moments']} chan "
                            f"({extra['_n_moment_cells']} cells excised), "
                            if extra["_n_moments"] >= 0
                            else ""
                        )
                        + f"masked union {extra['_n_stage4']} chan, "
                        f"{extra['_n_masked']} chan masked in average"
                    )
        # Session-level CSVs.  Each is written only when this call produced
        # rows, and then holds only this call's rows: a partial re-run
        # replaces the file with a subset; an empty run leaves an old file.
        if cands:
            pd.concat(cands).to_csv(
                cfg.cache_dir / f"{session}_carrier_candidates.csv",
                index=False,
            )
        # Moment rows exist only when stage 2m is enabled.
        if moment_rows_all:
            pd.DataFrame(moment_rows_all).to_csv(
                cfg.cache_dir / f"{session}_moment_channels.csv", index=False
            )
        # Per-pol QA summary of this call's reductions.
        if flag_rows:
            pd.DataFrame(flag_rows).to_csv(
                cfg.cache_dir / f"{session}_flags.csv", index=False
            )
        if same_cfg:
            _write_fingerprint(cfg, session)
        return flag_rows

    # ---------------- rfi_clean path (ohreduce.flagging) ----------------
    # SumThreshold + running kurtosis on the raw records in memory, replaced
    # by interpolation; Tsys cut per scan; then getfs/timeaverage as below.
    if getattr(cfg, "rfi_clean", None) is not None:
        from .flagging import rfi_clean as _rfi_clean

        flag_rows = _rfi_clean.reduce_todo(
            cfg, sdf, session, todo, fdnum, verbose
        )
        if flag_rows:
            pd.DataFrame(flag_rows).to_csv(
                cfg.cache_dir / f"{session}_flags.csv", index=False
            )
        if same_cfg:
            _write_fingerprint(cfg, session)
        return flag_rows

    # ---------------- legacy path ----------------
    # Each (source, IF, pol) independently: stage-1 flags go into sdf (so
    # they persist for the second getfs below), then a fresh flagged
    # calibration is time-averaged.
    for src, name, scans, ifnum, plnum in todo:
        cp = cache_path(cfg, session, name, ifnum, plnum)
        # getfs failure (e.g. this IF/pol absent in these scans): no pickle.
        try:
            sb = sdf.getfs(
                scan=scans,
                fdnum=fdnum,
                ifnum=ifnum,
                plnum=plnum,
                fold=True,
                apply_flags=True,
            )
        except Exception as e:
            print(
                f"  ! getfs failed {session} {name} if{ifnum} pl{plnum}: {e}"
            )
            continue

        # Stage 1: per-scan waterfall -> per-dump flags
        n_int_tot, n_flag_tot = 0, 0
        # Each scan of this (source, IF, pol), flagged on its own waterfall.
        for so in sb:
            scan = int(getattr(so, "scan", -1))
            wf, ref, intnums = _scan_waterfall(so)
            # Too few readable dumps for robust statistics: leave unflagged.
            if wf is None or len(intnums) < 4:
                continue
            # Science window on the LSRK axis of the scan's first good dump,
            # for the reference line of this IF (ref_restfreq).
            ref.set_frame("lsrk")
            vel = velocity_kms(ref, cfg.ref_restfreq(ifnum))
            win_idx = window_channel_index(
                vel, cfg.protect_ranges(cfg.window_of(ifnum))
            )
            # Map waterfall rows back to integration numbers for sdf.flag.
            bad = detect_bad_dumps(wf, win_idx=win_idx)
            bad_ints = [int(intnums[i]) for i in np.where(bad)[0]]
            n_int_tot += len(intnums)
            n_flag_tot += len(bad_ints)
            # Record the flags in the GBTFITSLoad (needs a real scan number);
            # dysh then drops these dumps, with their exposure, on getfs.
            if bad_ints and scan >= 0:
                sdf.flag(
                    scan=scan,
                    ifnum=ifnum,
                    plnum=plnum,
                    fdnum=fdnum,
                    intnum=bad_ints,
                )
                flag_rows.append(
                    dict(
                        session=session,
                        source=src,
                        name=name,
                        ifnum=ifnum,
                        plnum=plnum,
                        scan=scan,
                        n_int=len(intnums),
                        n_flagged=len(bad_ints),
                        bad_ints=bad_ints,
                    )
                )

        # Session time-average with flags applied: a second getfs is needed
        # because flags set via sdf.flag only take effect on calibration.
        # Any failure skips this (source, IF, pol) without a pickle.
        try:
            sb2 = sdf.getfs(
                scan=scans,
                fdnum=fdnum,
                ifnum=ifnum,
                plnum=plnum,
                fold=True,
                apply_flags=True,
            )
            ta = sb2.timeaverage(weights="tsys")
            rfi = tuple(getattr(cfg, "rfi_topo_hz", ()) or ())
            if rfi:
                # the axis is still topocentric here -- mask before set_frame
                throw = fs_throw_hz(sdf._index, scans, ifnum, plnum)
                rmask = topocentric_rfi_mask(
                    ta.spectral_axis.to_value("Hz"),
                    rfi,
                    throw,
                    session=session,
                )
                # Blank the carrier channels in the average (NaN = masked
                # downstream).
                if rmask.any():
                    ta._data[rmask] = np.nan
                # Report how many topocentric-RFI channels were masked.
                if verbose:
                    print(
                        f"  {session} {name} if{ifnum} pl{plnum}: "
                        f"{int(rmask.sum())} topocentric-RFI channels masked"
                    )
            ta.set_frame("lsrk")
        except Exception as e:
            print(
                f"  ! timeaverage failed {session} {name} if{ifnum} "
                f"pl{plnum}: {e}"
            )
            continue

        # The frozen payload schema (see module docstring).
        payload = dict(
            spec=ta,
            session=session,
            source=src,
            name=name,
            ifnum=ifnum,
            plnum=plnum,
            exposure=float(ta.meta.get("EXPOSURE", np.nan)),
            tsys=float(ta.meta.get("TSYS", np.nan)),
            n_int=n_int_tot,
            n_flagged=n_flag_tot,
        )
        # Write the cache pickle for this (session, position, IF, pol).
        with open(cp, "wb") as f:
            pickle.dump(payload, f)
        # One summary line: flagged dumps, exposure and Tsys.
        if verbose:
            print(
                f"  {session} {name} if{ifnum} pl{plnum}: "
                f"{n_flag_tot}/{n_int_tot} dumps flagged, "
                f"exp={payload['exposure']:.0f}s, Tsys={payload['tsys']:.1f}K"
            )

    # One row per scan that had flagged dumps (this call's rows only).
    if flag_rows:
        fl = cfg.cache_dir / f"{session}_flags.csv"
        pd.DataFrame(flag_rows).to_csv(fl, index=False)
    if same_cfg:
        _write_fingerprint(cfg, session)
    return flag_rows


def apply_recurring_carriers(cfg, carriers, verbose=True):
    """Mask promoted carriers in already-cached staged spectra.

    ``carriers`` is ``((center_hz, halfwidth_hz[, sessions]), ...)`` from
    :func:`ohreduce.staged_flagging.recurring_topocentric_carriers`.  Uses each
    pickle's sidecar topocentric axis (``*.topo.npy``), so it works after the
    spectra were set to LSRK.  Returns the number of channels newly masked.

    Rewrites the pickles IN PLACE (same frozen schema); idempotent, since an
    already-NaN channel is not counted again.  Legacy pickles without a
    sidecar are skipped silently.  No fold ghosts are added here: stage 5
    already includes them in its flagged channels.  A later
    ``reduce_session(overwrite=True)`` discards these masks.
    """
    total = 0
    # Every cached (session, position, IF, pol) pickle with a sidecar.
    for cp in sorted(cfg.cache_dir.glob("s*_if*_pl*.pkl")):
        topo = cp.with_suffix(".topo.npy")
        # Legacy pickle without a topocentric sidecar: cannot place carriers.
        if not topo.exists():
            continue
        # Load the cached session average to mask it in place.
        with open(cp, "rb") as f:
            pay = pickle.load(f)
        # Mask on the topocentric sidecar axis: it is channel-aligned with
        # the (now LSRK) spectrum, so the mask indexes it directly.
        m = topocentric_rfi_mask(
            np.load(topo), carriers, session=pay["session"]
        )
        # No carrier falls in this spectrum's band or session: leave it as is.
        if not m.any():
            continue
        # Count NaN before/after so only newly masked channels are reported.
        before = int(np.isnan(np.ma.getdata(pay["spec"]._data)).sum())
        _nan_fill_masked(pay["spec"], m)
        total += int(np.isnan(np.ma.getdata(pay["spec"]._data)).sum()) - before
        # Rewrite the pickle in place with the extra NaN channels.
        with open(cp, "wb") as f:
            pickle.dump(pay, f)
    # Total over all pickles, for the run log.
    if verbose:
        print(f"recurring carriers: {total} channels newly masked")
    return total


def stack_catalogue_carriers(cfg, catalogue=None, verbose=True, **test):
    """Stage 6b: the catalogue entries present when every cached session is
    stacked.

    Reads every cached session average (``s*_if*_pl*.pkl`` with its
    ``*.topo.npy`` sidecar) and runs
    :func:`ohreduce.staged_flagging.catalogue_stack_test` on ``catalogue``
    (default ``cfg.global_carriers_hz``), after the second pass so the
    channels stage 6 already masked do not vote.  ``**test`` goes to that
    function (nsigma, clip, hp_size, edge_frac).

    Only READS the cache.  To mask the flagged entries in every session,
    pass them to :func:`apply_recurring_carriers` (in place, on the cache) or
    add them to ``rfi_topo_hz`` for a re-reduction.  Returns the test table.
    """
    from .staged_flagging import catalogue_stack_test

    cat = tuple(
        catalogue
        if catalogue is not None
        else (getattr(cfg, "global_carriers_hz", ()) or ())
    )
    records = []
    # Every cached session average that has a topocentric sidecar.
    for cp in sorted(cfg.cache_dir.glob("s*_if*_pl*.pkl")):
        topo = cp.with_suffix(".topo.npy")
        if not topo.exists():
            continue
        with open(cp, "rb") as f:
            pay = pickle.load(f)
        y = np.ma.filled(np.ma.asarray(pay["spec"]._data, float), np.nan)
        records.append((np.load(topo), y))
    table = catalogue_stack_test(cat, records, **test)
    if verbose:
        print(
            f"stage 6b: {int(table.flagged.sum())} of {len(table)} catalogue "
            f"entries present in the stack of {len(records)} session averages"
        )
    return table


def build_global_catalogue(cfg, stage5_table=None, verbose=True, **catalogue):
    """Stage 6, part 1: the catalogue of carrier frequencies to re-test
    everywhere.

    Clusters the flagged rows of every cached
    ``{session}_carrier_candidates.csv`` (stage 4) and of the stage-5 table
    with :func:`staged_flagging.global_carrier_catalogue`: a frequency
    qualifies when it was flagged in at least two sessions, or in an epoch
    stack.

    This only READS the cache.  The catalogue is applied in a second reduction
    pass, inside :func:`_reduce_staged`, where each session re-tests each
    frequency on its own waterfall
    (:func:`staged_flagging.carrier_waterfall_flags`) and pays for it only if
    the carrier is really there.  Masking the catalogue straight into the
    cached session averages -- what this function used to do -- threw away
    7-17% of the channels inside the integration window, most of them at
    frequencies where that session showed nothing (median 0.77 sigma).

    Returns ``(catalogue_entries, cluster_table)``: entries are
    ``((center_hz, halfwidth_hz), ...)`` topocentric [Hz], ready for
    ``cfg.global_carriers_hz``; ``((), empty DataFrame)`` when no candidate
    rows exist.  ``**catalogue`` is passed to
    ``staged_flagging.global_carrier_catalogue`` (tol_hz, min_sessions,
    halfwidth_chan).

    Gotchas: the channel width is taken from the FIRST cached pickle's
    ``.topo.npy`` sidecar, so this raises IndexError when the cache holds
    candidate CSVs but no pickles, FileNotFoundError when that first pickle
    is a legacy one without a sidecar, and uses one width for all IFs.
    """
    from .staged_flagging import global_carrier_catalogue

    parts = []
    # Stage-4 rows: one row per candidate, attributed to its own session.
    for csv in sorted(cfg.cache_dir.glob("s*_carrier_candidates.csv")):
        t = pd.read_csv(csv)
        # Skip empty candidate CSVs (sessions with no stage-4 candidates).
        if len(t):
            parts.append(
                pd.DataFrame(
                    dict(
                        freq_hz=t.freq_hz,
                        flagged=t.flagged.astype(bool),
                        sessions=[frozenset([x]) for x in t.session],
                        stage5=False,
                    )
                )
            )
    # Stage-5 rows: attributed to every session of their epoch group, and
    # marked stage5=True (a stack is already a recurrence test).
    if stage5_table is not None and len(stage5_table):
        t = stage5_table
        parts.append(
            pd.DataFrame(
                dict(
                    freq_hz=t.freq_hz,
                    flagged=t.flagged.astype(bool),
                    sessions=[frozenset(g.split(",")) for g in t.group],
                    stage5=True,
                )
            )
        )
    # No candidate rows anywhere: return an empty catalogue.
    if not parts:
        return (), pd.DataFrame()
    # Channel width [Hz] from the first pickle's topocentric sidecar; sets
    # the catalogue half-widths (halfwidth_chan channels).
    first = sorted(cfg.cache_dir.glob("s*_if*_pl*.pkl"))[0]
    df_hz = float(
        np.median(np.abs(np.diff(np.load(first.with_suffix(".topo.npy")))))
    )
    cat, table = global_carrier_catalogue(
        pd.concat(parts, ignore_index=True), df_hz, **catalogue
    )
    # Summarize the catalogue size and the clusters behind it.
    if verbose:
        print(
            f"stage 6 catalogue: {len(cat)} entries from "
            f"{int(table.carrier.sum()) if len(table) else 0} clusters "
            f"(re-tested per session on the waterfall)"
        )
    return cat, table


def stage5_epoch_carriers(cfg, tol_kms=1.0, verbose=True, **stage4):
    """Stage 5: carriers found in topocentric stacks of sessions, per epoch
    group.

    Reads the staged cache (pickles + ``*.topo.npy`` sidecars), groups sessions
    by their topocentric-to-LSR shift (:func:`staged_flagging.epoch_groups`),
    stacks every session/source spectrum of a group per IF and pol on one
    topocentric axis, and runs the stage-4 rules on the stack -- outliers
    outside the science windows, partner-line veto inside them (pol-asymmetry
    in a single-line IF), fold ghosts, one mask for both pols.  A carrier too
    weak for any one session reaches ~sqrt(N) higher significance here.

    Returns ``(carriers, table)``: carriers in the ``rfi_topo_hz`` format with
    each entry restricted to its group's sessions, ready for
    :func:`apply_recurring_carriers`, and the candidate table.

    ``tol_kms`` [km/s] is the epoch-grouping tolerance on the topocentric-
    to-LSR velocity shift; ``**stage4`` overrides
    ``staged_flagging.session_carrier_mask`` kwargs.  Each carrier entry is
    ``(center_hz, 0.6 * channel_width_hz, frozenset(group sessions))``.
    The fsw throw (for fold ghosts) is read from the raw index of the
    group's first session; if that fails the ghosts are silently skipped.
    """
    from .staged_flagging import (
        C_KMS,
        epoch_groups,
        partner_line_index,
        session_carrier_mask,
        topocentric_stack,
    )

    # Load every staged pickle (with sidecar): topocentric and LSRK axes
    # [Hz], the masked data, and the session's frame shift [km/s].
    recs = []
    # Every cached (session, position, IF, pol) pickle.
    for cp in sorted(cfg.cache_dir.glob("s*_if*_pl*.pkl")):
        topo = cp.with_suffix(".topo.npy")
        # Legacy pickle without a sidecar: no topocentric axis to stack on.
        if not topo.exists():
            continue
        # Load the cached (LSRK) session average.
        with open(cp, "rb") as f:
            pay = pickle.load(f)
        ft = np.load(topo)
        fl = pay["spec"].spectral_axis.to_value("Hz")
        y = np.array(np.ma.getdata(pay["spec"]._data), float)
        recs.append(
            dict(
                session=pay["session"],
                ifnum=pay["ifnum"],
                plnum=pay["plnum"],
                f_topo=ft,
                f_lsr=fl,
                y=y,
                vshift=float((np.nanmedian(fl / ft) - 1) * C_KMS),
            )
        )
    # No staged pickles in the cache: nothing to stack.
    if not recs:
        return (), pd.DataFrame()
    # One frame shift per session (the first record's; the shift barely
    # changes over a session), then group sessions of similar shift.
    vs = {}
    # Keep the first shift seen for each session.
    for r in recs:
        vs.setdefault(r["session"], r["vshift"])
    groups = epoch_groups(vs, tol_kms=tol_kms)
    carriers, rows = [], []
    # Each epoch group x IF is one stack.  NOTE len(sel) counts records
    # (sources x pols), not sessions.
    for g in groups:
        gset = frozenset(g)
        # Each IF present in the cache, within this epoch group.
        for ifnum in sorted({r["ifnum"] for r in recs}):
            sel = [
                r for r in recs if r["session"] in gset and r["ifnum"] == ifnum
            ]
            # A single spectrum is no stack: nothing gained over stage 4.
            if len(sel) < 2:
                continue
            # Stack each pol on the first record's topocentric axis.
            ref = sel[0]
            stacks = {}
            # A separate stack per pol; stage-4 rules then join them in one
            # mask.
            for p in sorted({r["plnum"] for r in sel}):
                rp = [r for r in sel if r["plnum"] == p]
                stacks[p] = topocentric_stack(
                    ref["f_topo"],
                    [r["f_topo"] for r in rp],
                    [r["y"] for r in rp],
                )
            # Approximate LSRK axis of the stack (median frame ratio of the
            # group) -> protected windows and partner-line map, as in stage 4.
            ratio = float(
                np.nanmedian(
                    [np.nanmedian(r["f_lsr"] / r["f_topo"]) for r in sel]
                )
            )
            f_lsr = ref["f_topo"] * ratio
            lines = [
                ln
                for w in cfg.windows.values()
                if ifnum in w["ifnums"]
                for ln in w["lines"]
            ]
            rests = [cfg.restfreqs[ln] for ln in lines]
            # Protect every line of this IF in its own LSRK frame and range.
            protect = _line_protect_mask(cfg, f_lsr, ifnum)
            ranges = [
                cfg.line_protect_kms(wn, ln)
                for wn, w in cfg.windows.items()
                if ifnum in w["ifnums"]
                for ln in w["lines"]
            ]
            partner = partner_line_index(f_lsr, rests, ranges)
            # fsw throw from the raw index of the group's first session
            # ("s05" -> "{project}_05.raw.vegas"), all scans of this IF.
            # Any failure (missing raw data, odd index) silently means "no
            # fold ghosts" for this stack.
            throw = None
            # Raw data are optional here; a failure only loses the fold ghosts.
            try:
                sdf_path = sorted(
                    cfg.sdfits_dir.glob(
                        f"{cfg.project}_{sorted(g)[0][1:]}.raw.vegas"
                    )
                )
                # Raw session found: read its index for the SIG/REF CRVAL1
                # values.
                if sdf_path:
                    index = GBTFITSLoad(sdf_path[0])._index
                    scans = sorted(
                        index[index["IFNUM"] == ifnum]["SCAN"]
                        .unique()
                        .tolist()
                    )
                    throw = fs_throw_hz(index, scans, ifnum, sorted(stacks)[0])
            except Exception:
                throw = None
            masks, cand = session_carrier_mask(
                ref["f_topo"],
                stacks,
                protect,
                throw_hz=throw,
                partner_idx=partner,
                **stage4,
            )
            # One mask for both pols; each flagged channel becomes a carrier
            # restricted to this group's sessions, of half-width 0.6 channel:
            # its own channel on the reference grid, and the one or two
            # nearest channels on another session's slightly shifted grid.
            union = np.zeros(ref["f_topo"].size, bool)
            # OR the per-pol masks into the one shared mask.
            for m in masks.values():
                union |= m
            df = float(np.median(np.abs(np.diff(ref["f_topo"]))))
            # Each flagged stack channel becomes one session-restricted
            # carrier.
            for fc in ref["f_topo"][union]:
                carriers.append((float(fc), 0.6 * df, gset))
            # Keep non-empty candidate tables, tagged with the group and IF.
            if cand is not None and len(cand):
                rows.append(
                    cand.assign(
                        group=",".join(sorted(g)),
                        ifnum=ifnum,
                        n_spectra=len(sel),
                        vshift_mean=float(np.mean([r["vshift"] for r in sel])),
                    )
                )
            # One line per stack: group span, spectra stacked, channels
            # flagged.
            if verbose:
                print(
                    f"stage5 group {sorted(g)[0]}..{sorted(g)[-1]} ({len(g)} "
                    f"sess) if{ifnum}: "
                    f"{len(sel)} spectra, {int(union.sum())} channels flagged"
                )
    table = pd.concat(rows) if rows else pd.DataFrame()
    return tuple(carriers), table


# ---------------------------------------------------------------------------
# Several sessions in parallel
# ---------------------------------------------------------------------------
_PARALLEL_CFG = None


def _reduce_one(args):
    """Worker: reduce one session with the inherited ``_PARALLEL_CFG``."""
    path, overwrite, verbose = args
    try:
        reduce_session(
            _PARALLEL_CFG, path, overwrite=overwrite, verbose=verbose
        )
        return str(path), None
    except Exception as e:  # report, don't kill the pool
        return str(path), f"{type(e).__name__}: {e}"


def reduce_sessions(
    cfg, raw_dirs=None, workers=1, overwrite=False, verbose=True
):
    """``reduce_session`` for many sessions, ``workers`` at a time.

    ``raw_dirs`` defaults to ``cfg.raw_dirs``.  Sessions are independent, so
    each runs in its own process (``fork``: the config, including callables
    such as ``object_to_name``, is inherited, not pickled).  Memory, not
    cores, sets the useful ``workers``: about 1-1.5 GB each for a ~1 GB raw
    session (rfi_clean's cleaned pages are private copies).  Returns
    ``{session path: None or error message}``; a failed session does not
    stop the others.
    """
    import multiprocessing as mp

    global _PARALLEL_CFG
    dirs = list(raw_dirs if raw_dirs is not None else cfg.raw_dirs)
    jobs = [(d, overwrite, verbose) for d in dirs]
    if workers <= 1:
        _PARALLEL_CFG = cfg
        return dict(_reduce_one(j) for j in jobs)
    _PARALLEL_CFG = cfg
    try:
        with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
            out = dict(pool.imap_unordered(_reduce_one, jobs))
    finally:
        _PARALLEL_CFG = None
    for path, err in out.items():
        if err:
            print(f"  ! {Path(path).name}: {err}")
    return out
