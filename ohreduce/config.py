"""Per-project configuration for ohreduce.

One frozen ``ProjectConfig`` instance describes a GBT OH project; every
public ohreduce function takes it as the first argument.  There is no
module-level state, so several projects can be used in one session.

Usage::

    from pathlib import Path
    from ohreduce import ProjectConfig

    cfg = ProjectConfig(
        project="AGBT19A_484",              # raw dirs: {project}_NN.raw.vegas
        sdfits_dir=Path("~/AGBT19A_484_outergalaxy/sdfits").expanduser(),
        reduced_dir=Path("~/AGBT19A_484_outergalaxy/Reduced").expanduser(),
        windows={"IF12_OH": {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]},
                 "IF3_1720": {"ifnums": [3], "lines": ["OH1720"]}},
        restfreqs={"OH1665": 1.66540184e9, "OH1667": 1.66735903e9,
                   "OH1720": 1.72052990e9},
        protect_kms=(-130.0, 25.0),         # science window: never fitted
        analysis_kms=(-260.0, 160.0),       # span of the products
        pol_name={0: "YY", 1: "XX"},
        object_to_name=lambda obj: str(obj).strip(),
        positions=["108+1", "108+2"],
    )
    cfg.cache_dir, cfg.pre_dir, cfg.post_dir      # derived output folders
    cfg.raw_dirs                                   # sorted session directories

    # Variants without touching the original (the instance is frozen):
    import dataclasses
    cfg_staged = dataclasses.replace(
        cfg, staged_flagging=True,
        reduced_dir=cfg.reduced_dir.with_name("Reduced_staged"))

The class docstring lists every field, required and optional.
"""

import warnings
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# Speed of light [km/s] (same value as staged_flagging.C_KMS).
C_KMS = 299792.458


class _NotGiven:
    """Default of a deprecated field: tells "not passed" from None."""

    def __repr__(self):
        return "<not given>"


_NOT_GIVEN = _NotGiven()


@dataclass(frozen=True)
class ProjectConfig:
    """Everything project-specific that the reduction and analysis need.

    Construct one per project (in the project's own ``reduction/`` code) and
    pass it as the first argument to every ohreduce function.  The instance
    is frozen, but only shallowly: dict/list fields can still be mutated in
    place, which bypasses the validation in ``__post_init__``, so treat them
    as read-only.  Because of those dict fields, ``hash(cfg)`` raises
    TypeError (no lru_cache keyed on a config).

    Required fields
    ---------------
    project : str
        GBT project code, e.g. "AGBT19A_484".  Raw session directories are
        ``{sdfits_dir}/{project}_NN.raw.vegas``; session NN is named "sNN".
    sdfits_dir : Path or str
        Directory holding the ``*.raw.vegas`` session directories.  Must
        exist at construction time (ValueError otherwise).  Coerced to Path.
    reduced_dir : Path or str
        Root for all products; need not exist yet.  Coerced to Path.  The
        derived ``cache_dir``, ``pre_dir`` and ``post_dir`` live under it.
    windows : dict
        ``{window_name: {"ifnums": [int, ...], "lines": [line_key, ...]}}``.
        One entry per spectral window; an IF may carry several lines (e.g.
        OH 1665 and 1667 share one IF), and several IFs may duplicate a
        window.  The LAST line of a window is its velocity reference (see
        ``ref_restfreq``).  Each ifnum should appear in one window only.
        Optional per-window key ``"protect_kms": {line: (vlo, vhi)}`` gives
        a line its own protected range [km/s, in THAT line's velocity
        frame]; lines it does not name use ``protect_kms``.  Meant for
        windows holding several lines far apart in velocity, e.g. an RRL IF
        with H, He and C(n)alpha (see ``ohreduce.rrl``): every line is then
        protected on every line's axis (``protect_ranges``).  Without the
        key a window behaves exactly as before (one range, the reference
        line's ``protect_kms``).
        Optional keys for whole-band baselines of frequency-switched data
        (all off by default; products are then unchanged):
        ``"fsw_throw_hz"`` the switching throw [Hz];
        ``"protect_ghosts": True`` also protects every line's range at
        +-throw (the negative fold images; needs ``fsw_throw_hz``);
        ``"fit_band": True`` fits the baseline over the whole band minus
        its edges instead of over ``analysis_kms`` (products are still
        cropped to ``analysis_kms``); ``"edge_trim_hz"`` the edge width
        dropped, one value or (low-frequency edge, high-frequency edge)
        [Hz], default ``fsw_throw_hz``; ``"baseline_order"`` this window's
        polynomial order (default ``baseline_order``).  See
        ``protect_ranges``, ``line_protect_list`` and ``fit_band_kms``.
    restfreqs : dict
        ``{line_key: rest frequency in Hz}``; every line named in
        ``windows`` must have an entry (ValueError otherwise).  These, not
        the SDFITS RESTFREQ, set every velocity axis: the header holds the
        frequency the IF was TUNED to, which need not be a line (e.g. 1617.4
        MHz to keep GLONASS out of the 1612 band, 1666.4 MHz to fit 1665 and
        1667 in one IF).  The combined spectra are re-labelled with them
        before baselining (``products.save_prebaseline``).
    protect_kms : tuple
        ``(vlo, vhi)`` LSRK radio velocity range [km/s] that may hold real
        emission/absorption.  RFI flagging is gated inside it and baselines
        are fitted outside it.  Must lie inside ``analysis_kms``.
    analysis_kms : tuple
        ``(vlo, vhi)`` LSRK velocity range [km/s] of the products, i.e. the
        span over which baselines are fitted and spectra are written.
    pol_name : dict
        ``{plnum: label}``, e.g. ``{0: "YY", 1: "XX"}``; used to name the
        per-pol products and QA rows.
    object_to_name : Callable
        ``f(OBJECT) -> position name`` (e.g. "OH_108000p1000" -> "108+1").
        The name keys the cache pickles, so it must be one-to-one over the
        project's science OBJECTs or pickles overwrite each other.
    positions : list
        Position names (outputs of ``object_to_name``) that the combine and
        analysis loops iterate over by default.

    Optional fields (defaults reproduce the historical AGBT19A_484 runs)
    --------------------------------------------------------------------
    See the comment above each field below.
    """

    # -- required: project identity and paths (see class docstring) -------
    project: str
    sdfits_dir: Path
    reduced_dir: Path
    # -- required: spectral setup -----------------------------------------
    windows: dict
    restfreqs: dict
    # -- required: velocity ranges [km/s, LSRK, radio convention] ---------
    protect_kms: tuple
    analysis_kms: tuple
    # -- required: naming --------------------------------------------------
    pol_name: dict
    object_to_name: Callable
    positions: list
    # Default polynomial order of the post-combine baseline fit
    # (baseline.py); callers may override it per call.
    baseline_order: int = 3
    # Galactocentric radius of the Sun [kpc] for the flat rotation curve
    # used by the kinematic distance / R_gal code in ohreduce.analysis.
    r0_kpc: float = 8.178
    # Circular speed [km/s] of that flat rotation curve (ohreduce.analysis).
    v0_kms: float = 220.0
    # Flag deep narrow NEGATIVE spikes (fsw RFI fold ghosts) even inside
    # protect_kms.  Enable only when real negative signal (absorption) can
    # be excluded; see baseline.flag_rfi_velocity.
    flag_neg_in_protect: bool = False
    # Predicate selecting science OBJECT strings in a session.  None keeps
    # the historical behavior (OBJECT starts with "OH_", the AGBT19A_484
    # naming convention); other projects pass their own.
    source_filter: Callable = None
    # Optional per-(source, ifnum) scan filter, ``(sdf, src, scans, ifnum)
    # -> list[int]``.  Needed when one IFNUM carries more than one tuning
    # within a session (e.g. AGBT25A_129, where IF0 holds both the 1612
    # window at RESTFREQ 1617.4 MHz and retuned 1420.405 MHz HI check
    # scans): getfs must never mix scans of different tunings.  Returning
    # an empty list skips that (source, ifnum) entirely.  None = keep all
    # scans (historical behavior).  The selector must not edit ``scans`` in
    # place: the same list is passed again for the next ifnum.
    scan_selector: Callable = None
    # Session spectra to leave out of every combine, as ``(("s25", "M31-3"),
    # ...)``: (session label, position name) pairs that combine.load_cache
    # skips (all IFs and pols), e.g. a session whose RFI cannot be cleaned
    # for that position.  Stage 1 still reduces and caches them.  Default ():
    # nothing excluded.
    exclude_sessions: tuple = ()
    # Narrowband RFI carriers at FIXED topocentric frequency, as
    # ``((center_hz, halfwidth_hz), ...)``.  reduce_session NaN-masks those
    # channels -- and their frequency-switch fold ghosts at +-throw -- in
    # each session's time-averaged spectrum while its axis is still
    # topocentric, BEFORE any frame conversion (a topocentric carrier lands
    # at a different LSR velocity every session, so it cannot be masked
    # after combining).  An entry may carry a third element, a collection of
    # session names (e.g. ``("s06", "s07")`` or ``{"s06"}`` -- not a bare
    # string, which would be substring-matched), restricting it to those
    # sessions.  Empty = historical behavior.
    rfi_topo_hz: tuple = ()
    # Staged RFI flagging (ohreduce.staged_flagging), all on the topocentric
    # axis before any frame conversion: 1 bad dumps, 2 per-channel on each
    # scan's folded waterfall, 3 dysh timeaverage honouring those masks, 4
    # per-channel carrier flag on the session average of both pols (pol-gated
    # inside the protected windows).  False = historical behavior.
    # When True the run also does 2b (per-channel on each scan average),
    # the opt-in 2m/2c stages and stage 6 (see staged_params and
    # global_carriers_hz), and writes a ``*.topo.npy`` sidecar next to each
    # pickle for the later passes (stage 5, apply_recurring_carriers).
    staged_flagging: bool = False
    # Stage-1 RFI cleaning (ohreduce.flagging.rfi_clean; port of the GBTIDL
    # reduceM33.pro):
    # None = off (default).  A dict switches it on, e.g. {} for the defaults
    # {"sumthreshold": {...}, "kurtosis": {...}, "tsys_max": 30.0}; a cleaner
    # set to None is skipped.  Bad channels are interpolated, not masked.
    # Takes precedence over staged_flagging; cannot be combined with it.
    rfi_clean: dict = None
    # Optional keyword overrides: {"stage2": {...}, "stage4": {...}}.
    # "moments": {...} turns on the higher-moment diagnostic
    # (staged_flagging.waterfall_moment_flags): channels are reported in
    # {session}_moment_channels.csv, and their burst dumps excised only with
    # {"moments": {"excise": True}}.  Off by default.
    # All keys read by calibrate._reduce_staged (each value is a kwargs dict
    # for the named function; a missing key means that function's defaults):
    #   "stage2"       -> staged_flagging.waterfall_channel_mask
    #   "stage2b"      -> staged_flagging.scan_channel_flags
    #   "moments"      -> staged_flagging.waterfall_moment_flags (opt-in;
    #                     plus "excise": bool, consumed by calibrate)
    #   "scan_quality" -> staged_flagging.bad_scans_by_delay (opt-in; e.g.
    #                     {"max_ratio": 3.0}; absent = no scan is dropped)
    #   "stage4"       -> staged_flagging.session_carrier_mask
    #   "stage6"       -> staged_flagging.carrier_waterfall_flags
    #   "stage6_guard" -> calibrate._line_guard
    #   "sumthreshold" -> staged_flagging.sumthreshold_mask (opt-in stage 2s;
    #                     e.g. {}): SumThreshold cells after stage 2
    #   "prefold"      -> prefold.recover_ghost_channels (opt-in; e.g. {}):
    #                     refill union channels that are pure fold ghosts
    #                     with the clean half-spectrum (half weight)
    # None = all defaults, no opt-in stages.
    staged_params: dict = None
    # Stage 6, SECOND reduction pass: the global carrier catalogue, as
    # ``((center_hz, halfwidth_hz), ...)`` from
    # ``calibrate.build_global_catalogue`` run over a first pass.  Each session
    # re-tests these known frequencies on its own waterfall -- excising the
    # dumps that carry a burst, masking the channel only where the carrier is
    # steady -- so a carrier found elsewhere costs nothing in a session that
    # does not have it.  Empty = single-pass behavior.
    # NOTE the cache is not keyed on this field: the second pass must be run
    # with reduce_session(..., overwrite=True) or every session is skipped
    # (reduce_session warns when the recorded stage-1 config differs).
    global_carriers_hz: tuple = ()
    # How baseline.stage2_channel_mask (the post-combine channel mask that
    # makes Ta_K_rfi_masked / Ta_K_clean) fills NaN channels before its
    # running median: "median" (historical; the global median drags the
    # baseline beside every masked run and over-masks its line-free
    # neighbours, ~3x on AGBT25A_129 / AGBT24B_320, review B-5) or "interp"
    # (linear across each run, as staged_flagging._highpass does).
    combined_mask_fill: str = "median"
    # File format of the stage-3 (postbaseline) products, written by
    # products.postbaseline_all and read by products.read_post:
    #   "pickle" (default): one {name}.pkl per position, a dict of plain
    #            numpy arrays with every line, pol and both resolutions,
    #            plus metadata (products.load_position);
    #   "fits":  one {name}.fits per position, one BINTABLE per line, pol
    #            and resolution, metadata in the headers;
    #   "csv":   {name}_{line}_{pol}.csv and _1kms.csv (the format of
    #            every product written before 2026-12-17).
    # postbaseline_qa.csv is written in every format.  Readers try this
    # format first, then the others, so older CSV products stay readable.
    product_format: str = "pickle"
    # Deprecated name of rfi_clean (up to 1.1.0): still accepted, with a
    # warning, and stored as rfi_clean.  Read cfg.rfi_clean, not this.
    simple_flagging: InitVar[object] = _NOT_GIVEN

    def __post_init__(self, simple_flagging):
        """Coerce the path fields to Path and validate the configuration.

        Raises ValueError when ``sdfits_dir`` does not exist, when a window
        names a line with no ``restfreqs`` entry, or when ``protect_kms`` is
        not strictly inside ``analysis_kms`` (vlo < vhi is also required).
        """
        if simple_flagging is not _NOT_GIVEN:
            warnings.warn(
                "simple_flagging was renamed rfi_clean; the old name will be "
                "removed in 2.0",
                FutureWarning,
                stacklevel=3,
            )
            object.__setattr__(self, "rfi_clean", simple_flagging)
        # The dataclass is frozen, so the Path coercion has to go through
        # object.__setattr__; it lets callers pass plain strings.
        object.__setattr__(self, "sdfits_dir", Path(self.sdfits_dir))
        object.__setattr__(self, "reduced_dir", Path(self.reduced_dir))
        # Only the two fills stage2_channel_mask knows.
        if self.combined_mask_fill not in ("median", "interp"):
            raise ValueError(
                "combined_mask_fill must be 'median' or 'interp', "
                f"got {self.combined_mask_fill!r}"
            )
        from .products import PRODUCT_FORMATS

        if self.product_format not in PRODUCT_FORMATS:
            raise ValueError(
                f"product_format must be one of {PRODUCT_FORMATS}, "
                f"got {self.product_format!r}"
            )
        # The rfi_clean and staged stage-1 paths are alternatives.
        if self.rfi_clean is not None and self.staged_flagging:
            raise ValueError("rfi_clean and staged_flagging cannot both be on")
        # Unknown rfi_clean keys fail here, not mid-reduction.
        if self.rfi_clean is not None:
            from .flagging.rfi_clean import merged_params

            merged_params(self.rfi_clean)
        # Fail early on a wrong data path rather than deep inside a reduction.
        if not self.sdfits_dir.is_dir():
            raise ValueError(f"sdfits_dir does not exist: {self.sdfits_dir}")
        # Every line a window names must have a rest frequency, or velocity
        # axes (and the partner-line test) cannot be built for that IF.
        for wname, w in self.windows.items():
            # Check each line this window names.
            for line in w["lines"]:
                # Missing rest frequency: fail at construction, naming window
                # and line.
                if line not in self.restfreqs:
                    raise ValueError(
                        f"window {wname}: line {line} has no entry in "
                        "restfreqs"
                    )
        # The protected (signal) window must sit inside the analysis span,
        # otherwise the baseline fit would have no line-free channels on one
        # side of the signal.
        plo, phi = self.protect_kms
        alo, ahi = self.analysis_kms
        # Ordered lo < hi too, so an inverted window is rejected here as well.
        if not (alo <= plo < phi <= ahi):
            raise ValueError("protect_kms must lie inside analysis_kms")
        # Optional per-line ranges: each must name a line of its window and
        # obey the same rule in that line's own frame.
        for wname, w in self.windows.items():
            for line, rng in w.get("protect_kms", {}).items():
                # A range for a line the window does not hold is a typo.
                if line not in w["lines"]:
                    raise ValueError(
                        f"window {wname}: protect_kms names {line}, "
                        f"which is not one of its lines {w['lines']}"
                    )
                lo, hi = rng
                # Same containment rule as the global protect_kms.
                if not (alo <= lo < hi <= ahi):
                    raise ValueError(
                        f"window {wname}: protect_kms of {line} "
                        f"{tuple(rng)} must lie inside analysis_kms"
                    )
            self._check_band_keys(wname, w)

    @staticmethod
    def _check_band_keys(wname, w):
        """Validate a window's optional whole-band keys (see ``windows``)."""
        throw = w.get("fsw_throw_hz")
        # The throw, when given, is a positive frequency.
        if throw is not None and not (np.isscalar(throw) and float(throw) > 0):
            raise ValueError(
                f"window {wname}: fsw_throw_hz must be > 0 Hz, got {throw!r}"
            )
        # Ghosts sit one throw from each line: the throw must be known.
        if w.get("protect_ghosts") and throw is None:
            raise ValueError(
                f"window {wname}: protect_ghosts needs fsw_throw_hz"
            )
        trim = w.get("edge_trim_hz")
        # A whole-band fit needs the edge width (defaults to the throw).
        if w.get("fit_band") and trim is None and throw is None:
            raise ValueError(
                f"window {wname}: fit_band needs edge_trim_hz "
                "(or fsw_throw_hz, its default)"
            )
        # One width or a (low, high) pair, all >= 0.
        if trim is not None:
            t = np.atleast_1d(np.asarray(trim, float))
            if t.size not in (1, 2) or not np.all(t >= 0):
                raise ValueError(
                    f"window {wname}: edge_trim_hz must be one value "
                    f"or a (low, high) pair, all >= 0 Hz; got {trim!r}"
                )
        order = w.get("baseline_order")
        # A polynomial order is a non-negative integer.
        if order is not None and (
            isinstance(order, bool)
            or not isinstance(order, (int, np.integer))
            or order < 0
        ):
            raise ValueError(
                f"window {wname}: baseline_order must be an "
                f"integer >= 0, got {order!r}"
            )

    @property
    def cache_dir(self) -> Path:
        """Per-session cache: ``{reduced_dir}/cache``.

        Holds the per-(session, position, IF, pol) pickles written by
        calibrate.reduce_session, their ``*.topo.npy`` sidecars, and the
        per-session QA CSVs (flags, carrier candidates, moment channels).
        """
        return self.reduced_dir / "cache"

    @property
    def pre_dir(self) -> Path:
        """Combined spectra before baseline subtraction:
        ``{reduced_dir}/prebaseline``."""
        return self.reduced_dir / "prebaseline"

    @property
    def post_dir(self) -> Path:
        """Baseline-subtracted products: ``{reduced_dir}/postbaseline``."""
        return self.reduced_dir / "postbaseline"

    @property
    def raw_dirs(self) -> list:
        """All ``{project}_*.raw.vegas`` session directories, sorted by name.

        The sort is lexicographic, which is chronological as long as the
        session numbers are zero-padded to the same width (GBT's "_01").
        """
        return sorted(self.sdfits_dir.glob(f"{self.project}_*.raw.vegas"))

    def ref_restfreq(self, ifnum: int) -> float:
        """Velocity-reference rest frequency [Hz] for an IF.

        Returns the rest frequency of the LAST line of the first window whose
        ``ifnums`` contain ``ifnum`` (for the shared OH 1665/1667 IF listed as
        ["OH1665", "OH1667"] that is OH 1667).  Stage-1 flagging uses it to
        place the protected velocity window.  Raises KeyError when the IF is
        not in any window.
        """
        return self.restfreqs[self.windows[self.window_of(ifnum)]["lines"][-1]]

    def window_of(self, ifnum: int) -> str:
        """Name of the first window whose ``ifnums`` contain ``ifnum``.

        Raises KeyError when the IF is not in any window.
        """
        # First matching window wins; windows are expected not to share IFs.
        for wname, w in self.windows.items():
            # This window contains the IF.
            if ifnum in w["ifnums"]:
                return wname
        raise KeyError(f"ifnum {ifnum} not in any window")

    def line_window(self, line: str) -> str:
        """Name of the first window whose ``lines`` contain ``line``.

        Raises KeyError when no window lists the line.
        """
        # First matching window wins, as in window_of.
        for wname, w in self.windows.items():
            # This window records the line.
            if line in w["lines"]:
                return wname
        raise KeyError(f"line {line} not in any window")

    def line_protect_kms(self, window: str, line: str) -> tuple:
        """Protected range (vlo, vhi) [km/s] of ``line`` in its own velocity
        frame.

        The window's ``"protect_kms"`` entry for that line, else the global
        ``protect_kms``.
        """
        return tuple(
            self.windows[window]
            .get("protect_kms", {})
            .get(line, self.protect_kms)
        )

    def protect_ranges(self, window: str, line: str = None):
        """Protected velocity range(s) on ``line``'s LSRK radio-velocity axis.

        ``line`` defaults to the window's reference (last) line.  A window
        without a ``"protect_kms"`` key returns the global ``protect_kms``
        tuple itself (historical behaviour, identical products).  Otherwise
        returns a list with one (vlo, vhi) per line of the window, in
        window order: each line's own range mapped onto ``line``'s axis.
        For gas at radio velocity v the line X sits at
        ``v_axis = c (1 - f_X (1 - v/c) / f_axis)`` (exact, linear in v).
        """
        w = self.windows[window]
        # No per-line ranges and no ghosts: the single global window,
        # unchanged.
        if "protect_kms" not in w and not w.get("protect_ghosts"):
            return self.protect_kms
        axis = line if line is not None else w["lines"][-1]
        f_axis = self.restfreqs[axis]
        c = 299792.458
        out = []
        # Map each line's own-frame range onto the axis line's frame.
        for ln in w["lines"]:
            r = self.restfreqs[ln] / f_axis
            lo, hi = self.line_protect_kms(window, ln)
            # The map is increasing in v (r > 0), so the order is kept; the
            # axis line itself (r == 1) maps onto its range exactly.
            out.append(
                (lo, hi)
                if ln == axis
                else (c * (1 - r * (1 - lo / c)), c * (1 - r * (1 - hi / c)))
            )
        # Fold ghosts: every range again at -throw and at +throw.  A sky
        # offset df is a velocity offset c df / f_axis on this axis (radio
        # convention, exact; the LSRK/topocentric difference of the throw,
        # ~1e-4 of it, is ignored).
        if w.get("protect_ghosts"):
            dv = c * float(w["fsw_throw_hz"]) / f_axis
            out = (
                out
                + [(lo - dv, hi - dv) for lo, hi in out]
                + [(lo + dv, hi + dv) for lo, hi in out]
            )
        return out

    def line_protect_list(self, window: str):
        """Every protected range of a window, each in its own line's frame.

        Returns ``(rests, ranges)``: parallel lists of rest frequencies [Hz]
        and (vlo, vhi) [km/s] on that rest frequency's radio-velocity axis.
        One entry per line (``line_protect_kms``), in window order; with
        ``"protect_ghosts"`` the list is repeated at -throw and at +throw
        (offset ``c * throw / rest``).  This is the form
        ``baseline.stage2_channel_mask(line_protect=...)`` and the staged
        flagging protect mask take.
        """
        w = self.windows[window]
        rests = [self.restfreqs[ln] for ln in w["lines"]]
        ranges = [self.line_protect_kms(window, ln) for ln in w["lines"]]
        # Ghost copies of every line's range, one throw below and above.
        if w.get("protect_ghosts"):
            throw = float(w["fsw_throw_hz"])
            ghost = [
                [
                    (lo + s * C_KMS * throw / rf, hi + s * C_KMS * throw / rf)
                    for rf, (lo, hi) in zip(rests, ranges)
                ]
                for s in (-1, 1)
            ]
            rests = rests * 3
            ranges = ranges + ghost[0] + ghost[1]
        return rests, ranges

    def fit_band_kms(self, window: str, line: str, freq_hz):
        """Baseline fit span (vlo, vhi) [km/s] of a whole-band window, or None.

        None unless the window sets ``"fit_band"``.  Otherwise the band of
        ``freq_hz`` (the product's LSRK channel frequencies [Hz], any order)
        minus ``edge_trim_hz`` (default ``fsw_throw_hz``) at each edge --
        one width, or (low-frequency edge, high-frequency edge) -- as radio
        velocity on ``line``'s axis, ascending.  The trimmed edges are not
        fitted at all: after the fold they hold only one switching phase.
        """
        w = self.windows[window]
        if not w.get("fit_band"):
            return None
        trim = w.get("edge_trim_hz", w.get("fsw_throw_hz"))
        t = np.atleast_1d(np.asarray(trim, float))
        t_lo, t_hi = (t[0], t[0]) if t.size == 1 else (t[0], t[1])
        f = np.asarray(freq_hz, float)
        f_lo, f_hi = np.nanmin(f) + t_lo, np.nanmax(f) - t_hi
        if not f_lo < f_hi:
            raise ValueError(
                f"window {window}: edge_trim_hz {trim!r} leaves no band"
            )
        rf = self.restfreqs[line]
        # Higher frequency = lower radio velocity.
        return (C_KMS * (1 - f_hi / rf), C_KMS * (1 - f_lo / rf))
