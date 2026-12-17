"""Product writers (stage 2 and 3 outputs) and the reader for analysis.

Usage::

    from ohreduce import combine, products

    res = combine.combine_position(cfg, "108+1", "IF12_OH")
    products.save_prebaseline(cfg, res)        # prebaseline/*.fits, *.csv
    products.postbaseline_all(cfg)             # stage 3: every prebaseline CSV

    v, t = products.read_post(cfg, "108+1", "OH1667")          # II, 1 km/s, K
    v, t = products.read_post(cfg, "108+1", "OH1667", pol="XX", kms1=False)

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

  postbaseline/{name}_{line}_{pol}.csv   native resolution, ascending
                                         velocity, cropped to analysis_kms:
      velocity_kms, Ta_K_basesub (K), Ta_K_clean (K, flagged = NaN),
      baseline_K (K), rfi_mask (0/1)
  postbaseline/{name}_{line}_{pol}_1kms.csv   smoothed/decimated:
      velocity_kms, Ta_K_clean
  postbaseline/postbaseline_qa.csv       one row per product:
      name, line, pol, rms_native_mK, rms_1kms_mK, n_rfi_chan

pol is the cfg.pol_name value (e.g. XX, YY) or II for the pol average.

History: extracted from the AGBT19A_484 project's ``reduction/pipeline.py``
(``save_prebaseline``), ``reduction/postprocess.py`` (``postbaseline_all``)
and ``reduction/surfdens.py`` (``_read_post``); arithmetic unchanged.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import astropy.units as u

from . import baseline
from .dysh_compat import with_restfreq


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
    qa = []
    # Baseline each prebaseline CSV independently into one post CSV.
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
        ).to_csv(post_dir / csv.name.replace(".csv", "_1kms.csv"), index=False)
        # QA row; the name/line/pol split relies on line and pol carrying
        # no underscores (the position name may).
        stem = csv.stem  # e.g. 108+1_OH1667_II
        name, line, pol = stem.rsplit("_", 2)
        qa.append(
            dict(
                name=name,
                line=line,
                pol=pol,
                rms_native_mK=1e3 * res["rms_native"],
                rms_1kms_mK=1e3 * res["rms1"],
                n_rfi_chan=res["n_flagged"],
            )
        )
        # Note: the "~1.1 km/s" label is historical; the grid is target_kms.
        if verbose:
            print(
                f"  {stem}: rms {1e3*res['rms_native']:.1f} mK native, "
                f"{1e3*res['rms1']:.2f} mK at ~1.1 km/s, "
                f"{res['n_flagged']} RFI chans"
            )
    qadf = pd.DataFrame(qa)
    qadf.to_csv(post_dir / "postbaseline_qa.csv", index=False)


def read_post(cfg, name, line, pol="II", kms1=True):
    """(velocity_kms, Ta_K) arrays for one postbaseline product CSV.

    ``kms1=True`` reads the smoothed ``_1kms`` product, False the native
    one.  Returns the ``Ta_K_clean`` column (flagged channels NaN), or
    ``Ta_K_basesub`` for an old product without it.  Velocities are km/s
    (ascending), Ta in K.  Used by every ohreduce.analysis module.
    """
    suff = "_1kms" if kms1 else ""
    f = cfg.post_dir / f"{name}_{line}_{pol}{suff}.csv"
    df = pd.read_csv(f)
    ycol = "Ta_K_clean" if "Ta_K_clean" in df else "Ta_K_basesub"
    return df["velocity_kms"].values, df[ycol].values
