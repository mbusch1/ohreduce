"""Product writers (stage 2 and 3 outputs) and the reader for analysis.

Usage::

    from ohreduce import combine, products

    res = combine.combine_position(cfg, "108+1", "IF12_OH")
    products.save_prebaseline(cfg, res)        # prebaseline/*.fits, *.csv
    products.postbaseline_all(cfg)             # stage 3: one file per position

    v, t = products.read_post(cfg, "108+1", "OH1667")          # II, 1 km/s, K
    v, t = products.read_post(cfg, "108+1", "OH1667", pol="XX", kms1=False)
    pos = products.load_position(cfg, "108+1")        # every line and pol

    import pandas as pd
    qa = pd.read_csv(cfg.post_dir / "postbaseline_qa.csv")    # rms per product

Products (all under ``cfg.reduced_dir``):

  prebaseline/{name}_{line}_{pol}.fits   dysh Spectrum (tabular FITS)
  prebaseline/{name}_{line}_{pol}.csv    columns:
      velocity_kms     LSRK radio velocity for ``line`` (km/s), channel
                       order (usually descending)
      Ta_K             combined antenna temperature (K), unbaselined
      freq_Hz          LSRK sky frequency (Hz)
      Ta_K_rfi_masked  Ta_K with stage-2 flagged channels NaN
      rfi_mask         stage-2 flag (0/1), informative only
      protected        1 inside cfg.protect_kms of ANY line of the window

  postbaseline/ in the format ``cfg.product_format`` names:
    "pickle" (default)  {name}.pkl, one per position (load_position)
    "fits"              {name}.fits, one per position, one BINTABLE per
                        line, pol and resolution (EXTNAME LINE_POL and
                        LINE_POL_1KMS)
    "csv"               {name}_{line}_{pol}.csv and ..._1kms.csv
  each holding, per line and pol:
    native resolution, ascending velocity, cropped to analysis_kms:
      velocity_kms, Ta_K_basesub (K), Ta_K_clean (K, flagged = NaN),
      baseline_K (K), rfi_mask (0/1)
    smoothed/decimated to 1 km/s:
      velocity_kms, Ta_K_clean
  postbaseline/postbaseline_qa.csv       every format; one row per product:
      name, line, pol, rms_native_mK, rms_1kms_mK, n_rfi_chan

read_post, post_table and load_position read any of the three formats
(cfg.product_format first).  Load only pickles you wrote yourself:
opening a pickle can run code.

pol is the cfg.pol_name value (e.g. XX, YY) or II for the pol average.

History: extracted from the AGBT19A_484 project's ``reduction/pipeline.py``
(``save_prebaseline``), ``reduction/postprocess.py`` (``postbaseline_all``)
and ``reduction/surfdens.py`` (``_read_post``); arithmetic unchanged.
"""

from __future__ import annotations

import ast
import dataclasses

import numpy as np
import pandas as pd
import astropy.units as u

from . import baseline
from .dysh_compat import with_restfreq

#: Stage-3 product formats (``cfg.product_format``).
PRODUCT_FORMATS = ("pickle", "fits", "csv")
#: File suffix of the one-file-per-position formats.
POST_SUFFIX = {"pickle": ".pkl", "fits": ".fits"}
#: Version of the pickle / FITS layout written by postbaseline_all.
FORMAT_VERSION = 1
#: Units of the stage-3 columns.
UNITS = {
    "velocity_kms": "km/s",
    "Ta_K_basesub": "K",
    "Ta_K_clean": "K",
    "baseline_K": "K",
    "rfi_mask": "",
}


def save_prebaseline(cfg, result, protect_kms=None):
    """
    Write pre-baseline FITS + CSV for XX, YY and II of every line in the
    result's window.

    For a window recording the same line twice (e.g. the 1666 IF1+IF2
    duplicate) the same averaged spectrum is written once per line (1665,
    1667) with that line's velocity axis.  CSV columns include the stage-2
    RFI mask (informative only -- the data column is untouched).

    ``result`` is the dict from :func:`ohreduce.combine.combine_position`.
    ``protect_kms`` (km/s) overrides ``cfg.protect_kms`` for the stage-2
    protection only (one range for every line).  Without it, a window with
    per-line ranges (``"protect_kms"`` key, see ProjectConfig) protects each
    line with its own range.  Every product is the same averaged frequency-axis
    spectrum, re-labelled with its line's rest frequency
    (``dysh_compat.with_restfreq``) after averaging and before any
    baseline: the FITS RESTFREQ is the line's (not the IF tuning value in
    the SDFITS, e.g. 1617.4 MHz), and so is the CSV velocity column.
    A FITS write failure is printed and otherwise ignored.  Returns the
    list of product base names written (without extension).
    """
    outdir = cfg.pre_dir
    outdir.mkdir(parents=True, exist_ok=True)
    win_cfg = cfg.windows[result["window"]]
    line_restfreqs = [cfg.restfreqs[ln] for ln in win_cfg["lines"]]
    name = result["name"]

    # stage2_channel_mask reads protect_kms off cfg; when the caller wants a
    # different window than cfg's default, thread it through a copy of cfg
    # rather than duplicating the mask arithmetic here.
    mask_cfg = (
        cfg
        if protect_kms is None
        else dataclasses.replace(cfg, protect_kms=protect_kms)
    )
    # Per-line ranges only when the window declares them and no override
    # is given; None keeps the historical cfg.protect_kms for every line.
    line_protect = None
    if protect_kms is None and "protect_kms" in win_cfg:
        line_protect = [
            cfg.line_protect_kms(result["window"], ln)
            for ln in win_cfg["lines"]
        ]
    # Fold ghosts protected too (window "protect_ghosts"): every line's
    # range at -+throw, each on its own line's axis.
    if protect_kms is None and win_cfg.get("protect_ghosts"):
        line_restfreqs, line_protect = cfg.line_protect_list(result["window"])

    # Products to write, keyed by pol label: each pol, plus Stokes I.
    named = {cfg.pol_name[p]: s for p, s in result["per_pol"].items()}
    named["II"] = result["stokes_i"]

    written = []
    # One product per (line, pol); for a two-line window the same spectrum
    # is written twice, once per rest frequency.
    for line in win_cfg["lines"]:
        rf = cfg.restfreqs[line]
        # Each pol (and Stokes I, "II") gets its own CSV/FITS pair.
        for pol, spec in named.items():
            base = outdir / f"{name}_{line}_{pol}"
            # Re-label with this line's rest frequency (the SDFITS RESTFREQ
            # is the IF tuning, e.g. 1617.4 MHz): the FITS product and any
            # dysh velocity axis then belong to the line.  Velocities equal
            # velocity_kms(spec, rf) exactly; flux and frequencies unchanged.
            spec = with_restfreq(spec, rf)
            # FITS is best-effort: a failure is reported but does not stop
            # the CSV (the CSV is what every downstream step reads).
            try:
                spec.write(f"{base}.fits", overwrite=True)
            except Exception as e:
                print(f"  ! FITS write failed {base.name}: {e}")
            # CSV: this line's velocity axis, the raw combined Ta, and the
            # stage-2 RFI mask computed on the combined spectrum.
            vel = baseline.velocity_kms(spec, rf)
            y = np.asarray(spec.flux.value, float)
            y_m, mask, prot = baseline.stage2_channel_mask(
                mask_cfg,
                spec,
                line_restfreqs,
                line_protect=line_protect,
                nan_fill=getattr(cfg, "combined_mask_fill", "median"),
            )
            pd.DataFrame(
                {
                    "velocity_kms": vel,
                    "Ta_K": y,
                    "freq_Hz": spec.spectral_axis.to(u.Hz).value,
                    "Ta_K_rfi_masked": y_m,
                    "rfi_mask": mask.astype(int),
                    "protected": prot.astype(int),
                }
            ).to_csv(f"{base}.csv", index=False)
            written.append(base.name)
    return written


def postbaseline_all(cfg, l2_lambda=0.0, verbose=True, use_csv_mask=False):
    """Baseline every pre-baseline CSV -> postbaseline products + QA table.

    The set of files processed is derived from the lines declared in
    ``cfg.windows`` (historically the glob was ``*_OH*_*.csv``, which is
    identical for all-OH projects but silently skipped e.g. HI windows).

    ``use_csv_mask=True`` additionally feeds the prebaseline CSV's
    ``rfi_mask`` column into the baseline fit and clean-spectrum mask
    (needed when an upstream flagger -- e.g. the Minter-style 1612
    derivative pass -- has augmented that column).  Default False keeps
    the historical recompute-from-scratch behavior.

    The protected range(s) of each product come from
    ``cfg.protect_ranges(window, line)`` of the first window listing its
    line: ``cfg.protect_kms`` for a window without per-line ranges, else one
    range per line of the window, all on this line's velocity axis.

    ``l2_lambda`` is passed to the ridge baseline (0 = OLS).  Writes the
    files listed in the module docstring and returns None.
    """
    pre_dir = cfg.pre_dir
    post_dir = cfg.post_dir
    post_dir.mkdir(parents=True, exist_ok=True)
    # Every line of every window, then every prebaseline CSV for it.
    lines = sorted({ln for w in cfg.windows.values() for ln in w["lines"]})
    # Protected range(s) and window per line, from the first window that
    # lists it.
    protect_of, window_of = {}, {}
    for wname, w in cfg.windows.items():
        for ln in w["lines"]:
            protect_of.setdefault(ln, cfg.protect_ranges(wname, ln))
            window_of.setdefault(ln, wname)
    csvs = sorted(c for line in lines for c in pre_dir.glob(f"*_{line}_*.csv"))
    fmt = cfg.product_format
    spectra = {}  # pickle / fits: {name: {line: {pol: record}}}
    qa = []
    # Baseline each prebaseline CSV independently.
    for csv in csvs:
        df = pd.read_csv(csv)
        # Optional upstream mask, aligned to the CSV rows (finalize
        # re-sorts it together with the velocity axis).
        extra = (
            df["rfi_mask"].to_numpy().astype(bool)
            if use_csv_mask and "rfi_mask" in df
            else None
        )
        # Line key from the file name (line and pol carry no underscores).
        csv_line = csv.stem.rsplit("_", 2)[1]
        # Window options: a whole-band fit span (from the CSV's frequency
        # axis, edges trimmed) and the window's polynomial order.
        win = cfg.windows[window_of[csv_line]]
        fit_kms = None
        if win.get("fit_band"):
            if "freq_Hz" not in df:
                raise ValueError(
                    f"{csv.name}: fit_band needs the freq_Hz column "
                    "(re-run save_prebaseline)"
                )
            fit_kms = cfg.fit_band_kms(
                window_of[csv_line], csv_line, df["freq_Hz"].values
            )
        res = baseline.finalize(
            cfg,
            df["velocity_kms"].values,
            df["Ta_K"].values,
            l2_lambda=l2_lambda,
            extra_exclude=extra,
            protect_kms=protect_of.get(csv_line, cfg.protect_kms),
            order=win.get("baseline_order"),
            fit_kms=fit_kms,
        )
        # The name/line/pol split relies on line and pol carrying no
        # underscores (the position name may).
        stem = csv.stem  # e.g. 108+1_OH1667_II
        name, line, pol = stem.rsplit("_", 2)
        qa_row = dict(
            name=name,
            line=line,
            pol=pol,
            rms_native_mK=1e3 * res["rms_native"],
            rms_1kms_mK=1e3 * res["rms1"],
            n_rfi_chan=res["n_flagged"],
        )
        if fmt == "csv":
            # Native-resolution product (same file name, post_dir).
            out = pd.DataFrame(
                {
                    "velocity_kms": res["v"],
                    "Ta_K_basesub": res["ysub"],
                    "Ta_K_clean": res["yclean"],
                    "baseline_K": res["baseline"],
                    "rfi_mask": res["mask"].astype(int),
                }
            )
            out.to_csv(post_dir / csv.name, index=False)
            # Smoothed/decimated product (target_kms grid, 1 km/s default).
            pd.DataFrame(
                {"velocity_kms": res["v1"], "Ta_K_clean": res["y1"]}
            ).to_csv(
                post_dir / csv.name.replace(".csv", "_1kms.csv"), index=False
            )
        else:
            # One file per position: collect, write after the loop.
            spectra.setdefault(name, {}).setdefault(line, {})[pol] = dict(
                native={
                    "velocity_kms": np.asarray(res["v"], float),
                    "Ta_K_basesub": np.asarray(res["ysub"], float),
                    "Ta_K_clean": np.asarray(res["yclean"], float),
                    "baseline_K": np.asarray(res["baseline"], float),
                    "rfi_mask": np.asarray(res["mask"]).astype(np.int8),
                },
                kms1={
                    "velocity_kms": np.asarray(res["v1"], float),
                    "Ta_K_clean": np.asarray(res["y1"], float),
                },
                rms_native_mK=float(qa_row["rms_native_mK"]),
                rms_1kms_mK=float(qa_row["rms_1kms_mK"]),
                n_rfi_chan=int(qa_row["n_rfi_chan"]),
            )
        qa.append(qa_row)
        # Note: the "~1.1 km/s" label is historical; the grid is target_kms.
        if verbose:
            print(
                f"  {stem}: rms {1e3*res['rms_native']:.1f} mK native, "
                f"{1e3*res['rms1']:.2f} mK at ~1.1 km/s, "
                f"{res['n_flagged']} RFI chans"
            )
    for name, by_line in spectra.items():
        _write_position(cfg, name, by_line, protect_of, fmt)
    qadf = pd.DataFrame(qa)
    qadf.to_csv(post_dir / "postbaseline_qa.csv", index=False)


def post_path(cfg, name, fmt=None):
    """Path of a position's stage-3 file for ``fmt`` ("pickle" or "fits";
    default ``cfg.product_format``).  CSV products are one file per line
    and pol, see the module docstring."""
    fmt = cfg.product_format if fmt is None else fmt
    if fmt not in POST_SUFFIX:
        raise ValueError(f"{fmt!r} has no per-position file")
    return cfg.post_dir / f"{name}{POST_SUFFIX[fmt]}"


def _position_meta(cfg, name, by_line, protect_of):
    """Metadata stored with a position's pickle / FITS file."""
    from . import __version__

    lines = sorted(by_line)
    return {
        "name": name,
        "project": cfg.project,
        "ohreduce_version": __version__,
        "format_version": FORMAT_VERSION,
        "restfreq_hz": {ln: float(cfg.restfreqs[ln]) for ln in lines},
        "protect_kms": {
            ln: [tuple(map(float, r)) for r in _as_list(protect_of.get(ln))]
            for ln in lines
        },
        "units": dict(UNITS),
    }


def _as_list(protect):
    """One (lo, hi) range or a list of them -> list of ranges."""
    if protect is None:
        return []
    if np.ndim(protect) == 1:
        return [tuple(protect)]
    return [tuple(r) for r in protect]


def _write_position(cfg, name, by_line, protect_of, fmt):
    """Write one position's products as a pickle or a FITS file."""
    meta = _position_meta(cfg, name, by_line, protect_of)
    path = post_path(cfg, name, fmt)
    if fmt == "pickle":
        import pickle

        with open(path, "wb") as fh:
            pickle.dump({"meta": meta, "spectra": by_line}, fh, protocol=4)
        return path
    from astropy.io import fits

    prim = fits.PrimaryHDU()
    h = prim.header
    h["OBJECT"] = (name, "position name")
    h["PROJECT"] = (cfg.project, "GBT project")
    h["ORIGIN"] = "ohreduce"
    h["OHREDVER"] = (meta["ohreduce_version"], "ohreduce version")
    h["PRODVER"] = (FORMAT_VERSION, "ohreduce product format version")
    h["COMMENT"] = (
        "One BINTABLE per line and pol: EXTNAME LINE_POL (native) and "
        "LINE_POL_1KMS (1 km/s grid).  Temperatures are antenna "
        "temperature Ta [K]; velocities LSRK radio [km/s]."
    )
    hdus = [prim]
    for line in sorted(by_line):
        for pol in sorted(by_line[line]):
            rec = by_line[line][pol]
            for key, suffix in (("native", ""), ("kms1", "_1KMS")):
                cols = [
                    fits.Column(
                        name=col,
                        format="B" if col == "rfi_mask" else "D",
                        unit=UNITS.get(col, ""),
                        array=arr,
                    )
                    for col, arr in rec[key].items()
                ]
                hdu = fits.BinTableHDU.from_columns(
                    cols, name=f"{line}_{pol}{suffix}".upper()
                )
                hh = hdu.header
                hh["LINE"] = (line, "line key")
                hh["POL"] = (pol, "polarization (II = pol average)")
                hh["RESOLUT"] = (
                    "native" if key == "native" else "1kms",
                    "native channels or 1 km/s grid",
                )
                hh["RESTFREQ"] = (meta["restfreq_hz"][line], "[Hz]")
                hh["PROTECT"] = (
                    str(meta["protect_kms"][line]),
                    "protected range(s) [km/s]",
                )
                hh["RMSMK"] = (
                    rec[f"rms_{'native' if key == 'native' else '1kms'}_mK"],
                    "off-line rms [mK]",
                )
                hh["NRFICHAN"] = (rec["n_rfi_chan"], "RFI-flagged channels")
                hdus.append(hdu)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def _load_pickle(path):
    import pickle

    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_fits(path):
    """A position's FITS file as the same dict a pickle holds."""
    from astropy.io import fits

    out = {"meta": {}, "spectra": {}}
    with fits.open(path) as hl:
        h0 = hl[0].header
        meta = {
            "name": h0.get("OBJECT"),
            "project": h0.get("PROJECT"),
            "ohreduce_version": h0.get("OHREDVER"),
            "format_version": h0.get("PRODVER"),
            "restfreq_hz": {},
            "protect_kms": {},
            "units": dict(UNITS),
        }
        for hdu in hl[1:]:
            hh = hdu.header
            line, pol = hh["LINE"], hh["POL"]
            key = "native" if hh["RESOLUT"] == "native" else "kms1"
            rec = out["spectra"].setdefault(line, {}).setdefault(pol, {})
            rec[key] = {
                col: np.array(hdu.data[col]).astype(
                    np.int8 if col == "rfi_mask" else float
                )
                for col in hdu.columns.names
            }
            rec[f"rms_{'native' if key == 'native' else '1kms'}_mK"] = float(
                hh["RMSMK"]
            )
            rec["n_rfi_chan"] = int(hh["NRFICHAN"])
            meta["restfreq_hz"][line] = float(hh["RESTFREQ"])
            meta["protect_kms"][line] = [
                tuple(r) for r in ast.literal_eval(hh["PROTECT"])
            ]
        out["meta"] = meta
    return out


def load_position(cfg, name, fmt=None):
    """Every stage-3 product of one position, as a dict::

        {"meta": {name, project, ohreduce_version, format_version,
                  restfreq_hz: {line: Hz}, protect_kms: {line: [(lo, hi)]},
                  units: {column: unit}},
         "spectra": {line: {pol: {
             "native": {velocity_kms, Ta_K_basesub, Ta_K_clean,
                        baseline_K, rfi_mask},
             "kms1":   {velocity_kms, Ta_K_clean},
             "rms_native_mK", "rms_1kms_mK", "n_rfi_chan"}}}}

    Arrays are plain numpy.  ``fmt`` (default ``cfg.product_format``) picks
    the file: ``{name}.pkl``, ``{name}.fits``, or the per-line CSVs plus
    ``postbaseline_qa.csv``.  Load only pickles you wrote yourself: opening
    a pickle can run code.
    """
    fmt = cfg.product_format if fmt is None else fmt
    if fmt == "pickle":
        return _load_pickle(post_path(cfg, name, "pickle"))
    if fmt == "fits":
        return _load_fits(post_path(cfg, name, "fits"))
    if fmt != "csv":
        raise ValueError(f"product format must be one of {PRODUCT_FORMATS}")
    qa_file = cfg.post_dir / "postbaseline_qa.csv"
    qa = pd.read_csv(qa_file) if qa_file.exists() else pd.DataFrame()
    spectra = {}
    for f in sorted(cfg.post_dir.glob(f"{name}_*_*.csv")):
        if f.stem.endswith("_1kms"):
            continue
        n, line, pol = f.stem.rsplit("_", 2)
        if n != name:
            continue
        nat = pd.read_csv(f)
        k1 = pd.read_csv(f.with_name(f"{f.stem}_1kms.csv"))
        rec = {
            "native": {c: nat[c].to_numpy() for c in nat.columns},
            "kms1": {c: k1[c].to_numpy() for c in k1.columns},
        }
        row = (
            qa[
                (qa.get("name") == name)
                & (qa.get("line") == line)
                & (qa.get("pol") == pol)
            ]
            if len(qa)
            else qa
        )
        if len(row):
            rec["rms_native_mK"] = float(row.rms_native_mK.iloc[0])
            rec["rms_1kms_mK"] = float(row.rms_1kms_mK.iloc[0])
            rec["n_rfi_chan"] = int(row.n_rfi_chan.iloc[0])
        spectra.setdefault(line, {})[pol] = rec
    lines = sorted(spectra)
    meta = {
        "name": name,
        "project": cfg.project,
        "restfreq_hz": {
            ln: float(cfg.restfreqs[ln]) for ln in lines if ln in cfg.restfreqs
        },
        "units": dict(UNITS),
    }
    return {"meta": meta, "spectra": spectra}


def post_table(cfg, name, line, pol="II", kms1=True):
    """One stage-3 product as a DataFrame, whatever format holds it.

    ``kms1=True``: the 1 km/s product (velocity_kms, Ta_K_clean); False:
    native resolution (velocity_kms, Ta_K_basesub, Ta_K_clean, baseline_K,
    rfi_mask).  ``cfg.product_format`` is tried first, then the other
    formats, so products written before a format change stay readable.
    Raises FileNotFoundError when no format holds the product.
    """
    key = "kms1" if kms1 else "native"
    tried = []
    for fmt in _read_order(cfg):
        if fmt == "csv":
            suff = "_1kms" if kms1 else ""
            f = cfg.post_dir / f"{name}_{line}_{pol}{suff}.csv"
            tried.append(f.name)
            if f.exists():
                return pd.read_csv(f)
            continue
        f = post_path(cfg, name, fmt)
        tried.append(f.name)
        if not f.exists():
            continue
        pos = _load_pickle(f) if fmt == "pickle" else _load_fits(f)
        rec = pos["spectra"].get(line, {}).get(pol)
        if rec is not None and key in rec:
            return pd.DataFrame(rec[key])
    raise FileNotFoundError(
        f"no stage-3 product for {name} {line} {pol} in {cfg.post_dir} "
        f"(tried {', '.join(tried)})"
    )


def _read_order(cfg):
    """cfg.product_format first, then the other formats."""
    return [cfg.product_format] + [
        f for f in PRODUCT_FORMATS if f != cfg.product_format
    ]


def read_post(cfg, name, line, pol="II", kms1=True):
    """(velocity_kms, Ta_K) arrays for one postbaseline product (any
    format, see :func:`post_table`).

    ``kms1=True`` reads the smoothed ``_1kms`` product, False the native
    one.  Returns the ``Ta_K_clean`` column (flagged channels NaN), or
    ``Ta_K_basesub`` for an old product without it.  Velocities are km/s
    (ascending), Ta in K.  Used by every ohreduce.analysis module.
    """
    df = post_table(cfg, name, line, pol, kms1)
    ycol = "Ta_K_clean" if "Ta_K_clean" in df else "Ta_K_basesub"
    return df["velocity_kms"].values, df[ycol].values
