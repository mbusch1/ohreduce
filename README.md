# ohreduce

**GBT frequency-switched OH reduction and analysis (dysh-based). Version 1.0.0 (stable).**

Written by M. P. Busch with the help of Claude Code. MIT License (see `LICENSE`).

`ohreduce` turns raw GBT SDFITS frequency-switched observations of the four
18-cm OH lines (1612, 1665, 1667, 1720 MHz) into calibrated, RFI-flagged,
baseline-subtracted spectra, and then into science quantities: kinematic
distances, OH column and surface densities, line ratios, terminal velocities,
scale heights and Bayesian Gaussian decompositions.

All project-specific choices live in one `ProjectConfig` object, so the same
code serves every project. Every public function takes that config as its
first argument.

Contents:

1. [Install](#install)
2. [How it works in one minute](#how-it-works-in-one-minute)
3. [Reduce a project: the full recipe](#reduce-a-project-the-full-recipe)
4. [Simple flagging (GBTIDL-style): the standard](#simple-flagging-gbtidl-style-the-standard)
5. [Staged flagging (two-pass)](#staged-flagging-two-pass)
6. [Look at the results](#look-at-the-results)
7. [Science analysis](#science-analysis)
8. [Diagnostics and QA](#diagnostics-and-qa)
9. [Running long reductions in parallel](#running-long-reductions-in-parallel)
10. [Tests and real-data validation](#tests-and-real-data-validation)
11. [Common pitfalls](#common-pitfalls)
12. [Temperature scale (Ta, not Tb)](#temperature-scale-ta-not-tb)
13. [Noise estimates and off-line regions](#noise-estimates-and-off-line-regions)
14. [Dysh compatibility](#dysh-compatibility)
15. [Module reference](#module-reference)
16. [Test catalogue](#test-catalogue)
17. [Changelog](#changelog)

Projects that use it:

    ~/AGBT19A_484_outergalaxy     outer-Galaxy OH survey (the reference project)
    ~/AGBT20B_044_ohRRLs          OSD extension: OH + carbon RRLs (RRL windows, ohreduce.stack)
    ~/AGBT21A_088_absorption      OH absorption
    ~/AGBT25A_129_m31northern     M31 northern molecular ring
    ~/EosMolecularCloud           Eos cloud
    ~/Nuclear Wind                (one script)

Other documents:

    docs/QUICKSTART.md                           flowchart of intended usage + example commands
    docs/dysh_average_frame_bug.pdf              the dysh 1.0.1 average() frame bug
    notebooks/README.md                          tutorial notebooks 01-09
    validation/agbt25a129/README.md              real-data check against GBTIDL

Every module docstring starts with a **Usage** block; in Python,
`help(ohreduce.calibrate)` prints it. Units throughout: K (antenna
temperature Ta), Hz, km/s (LSRK, radio convention), kpc, deg.


## Install

```bash
cd ~/ohreduce
pip install -e ".[test,bayes]"        # editable install + tests + bayes_spec
pip install -e ".[analysis,plot]"     # optional: astropy-healpix, matplotlib
python -c "import ohreduce; print(ohreduce.__version__)"
```

- `analysis` (`astropy-healpix`) is needed for surface densities and `tc_1666`.
- `plot` (`matplotlib`) is needed for `diagnostics.plot_baseline_study`.
- dysh is pinned to `>=1.0.1,<1.1` because of the workaround in `dysh_compat.py`.


## How it works in one minute

    raw SDFITS sessions ({sdfits_dir}/{project}_NN.raw.vegas)
      |  STAGE 1  calibrate.reduce_session(cfg, raw_dir)      one call per session
      |    fold -> flag bad dumps / channels -> Tsys-weighted time average
      v
    {reduced_dir}/cache/       one pickle per (session, position, IF, pol)
      |  STAGE 2  combine.combine_position(cfg, name, window)  one call per position
      |    drop mispointed sessions -> frame-aware average -> Stokes I
      |  products.save_prebaseline(cfg, result)
      v
    {reduced_dir}/prebaseline/  {name}_{line}_{pol}.fits / .csv   (no baseline yet)
      |  STAGE 3  products.postbaseline_all(cfg)
      |    robust low-order polynomial fitted OUTSIDE cfg.protect_kms, RFI flags,
      |    1 km/s smoothing
      v
    {reduced_dir}/postbaseline/ {name}_{line}_{pol}.csv, ..._1kms.csv, postbaseline_qa.csv
      |  ANALYSIS  ohreduce.analysis.*  (reads via products.read_post)
      v
    distances, columns, ratios, terminal velocities, scale heights, Gaussian fits

Two rules hold everywhere:

- **The science window is protected.** `cfg.protect_kms` is never used in a
  baseline fit and never positively clipped, so a broad, weak OH line cannot
  be fitted away. Keep the baseline order low (default 3).
- **Everything is antenna temperature Ta in K.** No beam-efficiency
  correction is applied except inside `analysis.columns.channel_table` (see
  [Temperature scale](#temperature-scale-ta-not-tb)).

Three flagging paths exist for stage 1:

- **Simple (the standard for new projects)**, `cfg.simple_flagging={}`: the
  GBTIDL reference reduction ported to dysh. SumThreshold and running
  kurtosis clean the raw records in memory and bad channels are
  interpolated, not masked; see
  [Simple flagging](#simple-flagging-gbtidl-style-the-standard).
- **Staged**, `cfg.staged_flagging=True`: several stages on the topocentric
  axis, used by EosMolecularCloud and AGBT24B_320; see
  [Staged flagging](#staged-flagging-two-pass).
- **Legacy**, neither set (the code default, kept so existing projects
  reproduce their products): flags whole dumps.


## Reduce a project: the full recipe

Save as e.g. `reduction/run.py` in your project and run
`python -m reduction.run` from the project directory. This is the
AGBT19A_484 configuration with the standard (simple) flagging added;
AGBT19A_484 itself runs the legacy path, so leave out `simple_flagging` to
reproduce its products.

```python
from pathlib import Path
from ohreduce import ProjectConfig, calibrate, combine, products

BASE = Path("~/AGBT19A_484_outergalaxy").expanduser()

def object_to_name(obj):
    """SDFITS OBJECT 'OH_108000p1000' -> position name '108+1'."""
    body = str(obj).strip()[3:]
    sign = "+" if "p" in body else "-"
    l, b = (float(x) / 1000 for x in body.replace("n", "p").split("p"))
    return f"{l:g}{sign}{abs(b):g}"

cfg = ProjectConfig(
    project="AGBT19A_484",                   # raw dirs are AGBT19A_484_NN.raw.vegas
    sdfits_dir=BASE / "sdfits",
    reduced_dir=BASE / "Reduced_new",        # everything is written under here
    windows={                                # spectral window -> IFs and lines
        "IF0_1612": {"ifnums": [0], "lines": ["OH1612"]},
        "IF12_OH": {"ifnums": [1, 2], "lines": ["OH1665", "OH1667"]},
        "IF3_1720": {"ifnums": [3], "lines": ["OH1720"]},
    },
    restfreqs={"OH1612": 1.61223101e9, "OH1665": 1.66540184e9,
               "OH1667": 1.66735903e9, "OH1720": 1.72052990e9},
    protect_kms=(-130.0, 25.0),              # science window (LSRK km/s)
    analysis_kms=(-260.0, 160.0),            # span of the products
    pol_name={0: "YY", 1: "XX"},
    object_to_name=object_to_name,
    positions=["108+1", "108+2", "108+4", "108+5",
               "118+3", "128+3", "138+3", "148+3", "158+3"],
    simple_flagging={},                      # standard flagging, all defaults
)

# Stage 1: every session, 8 at a time; already-cached sessions are skipped.
calibrate.reduce_sessions(cfg, workers=8)

# Stage 2: combine sessions per position and window, write pre-baseline products.
for window in cfg.windows:
    for name in cfg.positions:
        try:
            result = combine.combine_position(cfg, name, window)
        except RuntimeError as err:           # nothing cached for this position
            print("skip:", err)
            continue
        products.save_prebaseline(cfg, result)

# Stage 3: baseline every pre-baseline spectrum, write post-baseline products.
products.postbaseline_all(cfg)
```

Useful variations:

```python
import dataclasses

# Re-run stage 1 for one session after changing a flagging setting:
calibrate.reduce_session(cfg, cfg.raw_dirs[4], overwrite=True)

# A variant of the config (the instance is frozen, so copy it):
cfg_order4 = dataclasses.replace(cfg, baseline_order=4,
                                 reduced_dir=BASE / "Reduced_order4")

# Pick scans per source/IF (e.g. one IF carries two tunings):
def keep_1612_tuning(sdf, src, scans, ifnum):
    return scans                              # return the subset to keep
cfg = dataclasses.replace(cfg, scan_selector=keep_1612_tuning)
```

`ProjectConfig` lists every field with its meaning:
`python -c "import ohreduce; help(ohreduce.ProjectConfig)"`.

### RRL windows: per-line protect ranges

An IF can hold lines that lie far apart on one velocity axis: a radio
recombination line (RRL) IF tuned to C(n)alpha also holds He(n)alpha
(+27.4 km/s on the C axis) and H(n)alpha (+149.5 km/s, broad, from HII
regions). Give such a window a `"protect_kms"` entry, one range per line in
THAT line's own frame. Every stage then protects every line: stage-1
flagging, the stage-2 mask, the baseline fit, the RFI flagger and the
off-line rms (`cfg.protect_ranges`). Take rest frequencies from
`ohreduce.rrl`, not the SDFITS header (rounded to 1 kHz, about 0.2 km/s).

```python
from ohreduce import rrl
RRL_N = {1: 161, 2: 164, 3: 158, 5: 157, 6: 156}          # ifnum -> n
CFG_RRL = ProjectConfig(
    ...,                                                   # own reduced_dir
    windows={f"IF{i}_C{n}": {
        "ifnums": [i], "lines": [f"H{n}a", f"He{n}a", f"C{n}a"],   # C = reference
        "protect_kms": {f"H{n}a": (-150.0, 40.0)}}                 # H lines are broad
        for i, n in RRL_N.items()},
    restfreqs=rrl.rrl_restfreqs(RRL_N.values()),
    protect_kms=(-130.0, 25.0),        # C and He, each in its own frame
    analysis_kms=(-400.0, 400.0),      # must reach H at +175 on the C axis;
)                                      # FSW fold images sit at about -700 km/s
```

Windows without the key behave exactly as before (one range, on the
reference line's axis). Note that He and C overlap: He of gas at v lands
at v + 27.4 km/s on the C axis.

After stages 1-3, stack over n and check the stack (`ohreduce.stack`):

```python
from ohreduce import stack, fourier, diagnostics
res = stack.stack_rrl(CFG_RRL, "104000+2500", element="C", dv_kms=1.0)
res["rms"], res["rms_expected"], res["n_eff"], res["table"]   # per-n rms and weights
# -> Reduced_RRL/rrl_stack/104000+2500_CRRL_stack_II.csv (+ _summary.csv)
tab = stack.jackknife_n(CFG_RRL, "104000+2500", w_kms=(-8, 4))  # one IF vs the rest
jk = stack.jackknife_halves(CFG_A, CFG_B, "104000+2500", w_kms=(-8, 4))  # two reductions
fourier.survey(CFG_RRL, line="C156a")                  # QA tools take a line
diagnostics.baseline_study(CFG_RRL, line="C156a", inj_fwhm=5, inj_v0=-50, w_win=(-60, -40))
```

Weights are 1/rms^2 per line, with no rescaling for the n-dependent line
strength (stacking over n as in Emig et al. 2019, A&A 622, A7, and Emig et
al. 2020, A&A 634, A138); `n_eff` is the weight-averaged n. Line strengths
are NOT equal across n (LTE ~n^3, 16% over C156-C164a; more for cold
non-LTE gas), so model the stack by stacking model lines with the same
weights (`res["table"]["weight"]`). `jackknife_n` compares each line with
the stack of the others and removes the worst outlier (|z| > 3.5) before
re-testing, since one RFI-hit IF would otherwise pull every "rest" stack.


## Simple flagging (GBTIDL-style): the standard

**Use this for new projects** (decided 2026-12-12 after the AGBT25A_129
validation below). It is not the code default: a config without
`simple_flagging` or `staged_flagging` still runs the legacy path, so existing
projects reproduce their products. Set `simple_flagging={}` in the config.

`cfg.simple_flagging` (`ohreduce/simple.py`) is the dysh port of the GBTIDL
reference reduction in `gbtidl/` (`reduceM33.pro`, `sumthreshold.pro`,
`kurtclean.pro`). Per session, before calibration, the raw records are
cleaned in memory (the SDFITS on disk is never changed) and bad channels are
**interpolated**, not masked:

1. SumThreshold (Offringa+2010) per (sig, cal) state, after removing bandpass,
   gain and a smooth background (`bgwidth=128`): time-variable RFI.
2. Running excess kurtosis along frequency per dump (Minter 2025, GBT Memo 318):
   strong narrowband RFI. Catches dips as well as peaks.
3. The same kurtosis test on the high-passed session average (per switching
   state, Doppler-aligned): steady carriers too weak to see in one dump. Inside
   the protected line ranges only runs of <= 5 channels are replaced. A wider
   carrier comb there is replaced in that session's calibrated average by a
   straight line between its neighbours (`comb_fill="interp"`; "nan" masks
   instead, which blanks the channel in every combine). Its spans are shared by
   the two pols and joined across gaps of <= 50 channels (`join`), because the
   comb between two detected clusters can be too evenly filled to trigger the
   test.

Then scans with mean Tsys above 30 K are dropped and the session is
time-averaged as usual, so stages 2 and 3 are unchanged. A `*.interp.npy`
sidecar holds the fraction of records interpolated per channel (interpolated
channels carry no noise).

```python
cfg = dataclasses.replace(cfg, simple_flagging={})          # all defaults
# e.g. {"kurtosis": None} switches a cleaner off; {"tsys_max": 40.0}
calibrate.reduce_sessions(cfg, workers=8)                   # stage 1, in parallel
from ohreduce import simple
simple.write_source_pickle(cfg, "M31-5", "IF1_OH")
# -> {reduced_dir}/simple/M31-5_IF1_OH.pkl: {"meta", "sessions": {"s01": {"YY",
#    "XX", "II"}, ...}, "total": {"YY", "XX", "II"}}, plain numpy (no dysh objects)
```

Optional second pass (cross-session carrier catalogue). Pass 1 writes every
session's unprotected session-kurtosis hits to `{session}_carrier_hits.csv`.
`simple.build_carrier_catalogue` keeps the topocentric CHANNELS hit in >= 2
sessions whose VFRAME differs by >= 1 km/s (a line fixed in the source frame
moves 5.6 kHz per km/s at 1667 MHz, a carrier does not). Pass 2 interpolates
those channels in every session and masks a catalogue comb inside a line
window wherever that session shows any of it:

```python
calibrate.reduce_sessions(cfg, workers=8)                          # pass 1
cat = simple.build_carrier_catalogue(cfg)                          # -> simple_carrier_catalogue.csv
cfg2 = dataclasses.replace(cfg, simple_flagging={"session_kurtosis": {
    "catalogue": tuple(zip(cat.center_hz, cat.halfwidth_hz))}})
calibrate.reduce_sessions(cfg2, workers=8, overwrite=True)        # pass 2
```

Cannot be combined with `staged_flagging`. On AGBT25A_129 IF1 (26 sessions,
6.6 min per pass with 8 workers; `validation/agbt25a129/compare_simple.py`),
W against the GBTIDL reduction, two passes, session s25 left out of M31-3
(`exclude_sessions=(("s25", "M31-3"),)`: its dense carrier comb inside the line
window is seen in no other session, so neither pass can remove it):

| | simple | staged |
|---|---|---|
| OH1667 W correlation / summed ratio | 0.893 / 1.029 | 0.919 / 1.014 |
| OH1665 W correlation / summed ratio | 0.451 / 0.995 | 0.418 / 0.941 |

Simple minus staged is a median 0.7 sigma (OH1667) and 1.2 sigma (OH1665) of
the classical W error; M31-6, M31-10 and M31-14 differ by 3-4 sigma through
the baseline fit, not the flagging. No pointing has a blank channel in its
integration window. Spectra and residuals:
`validation/agbt25a129/plot_mosaic.py` -> `figures/mosaic_{line}.png`.

Note: `kurtclean.pro`'s running kurtosis (sums of z**k) cancels
catastrophically on raw counts and gives false hits, worst at band edges; the
port computes each window's moments directly.


## Staged flagging (two-pass)

The staged flagger works on the topocentric axis, where fixed RFI carriers
stay in one channel. Pass 1 builds a catalogue of carriers seen anywhere in
the survey; pass 2 re-tests each catalogued frequency in every session and
masks it only where that session really has it.

```python
import dataclasses
import pandas as pd
from ohreduce import calibrate

cfg = dataclasses.replace(cfg, staged_flagging=True, staged_params={},
                          reduced_dir=BASE / "Reduced_staged")

# Pass 1: reduce every session.
for raw_dir in cfg.raw_dirs:
    calibrate.reduce_session(cfg, raw_dir)

# Build the carrier catalogue from the pass-1 cache (reads only) and save it.
carriers, stage5_table = calibrate.stage5_epoch_carriers(cfg)
catalogue, clusters = calibrate.build_global_catalogue(cfg, stage5_table=stage5_table)
pd.DataFrame(list(catalogue), columns=["center_hz", "halfwidth_hz"]).to_csv(
    cfg.reduced_dir / "stage6_catalogue.csv", index=False)

# Pass 2: reduce again with the catalogue (overwrite=True is required).
cfg2 = dataclasses.replace(cfg, global_carriers_hz=tuple(catalogue))
for raw_dir in cfg2.raw_dirs:
    calibrate.reduce_session(cfg2, raw_dir, overwrite=True)

# Then stages 2 and 3 exactly as in the full recipe, with cfg2.
```

To reuse a saved catalogue later:

```python
t = pd.read_csv(cfg.reduced_dir / "stage6_catalogue.csv")
cfg2 = dataclasses.replace(cfg, global_carriers_hz=tuple(zip(t.center_hz, t.halfwidth_hz)))
```

Per-stage settings go in `staged_params`, one kwargs dict per stage, e.g.
`{"stage2": {"nsigma_cell": 7.0}, "stage6": {"max_burst_frac": 0.5}}`. The
keys are listed in the `ProjectConfig` source next to `staged_params`.
Each session also writes QA tables next to the cache:
`{session}_flags.csv` and `{session}_carrier_candidates.csv`.

Opt-in pre-fold ghost recovery, `staged_params={"prefold": {}}`
(`ohreduce/prefold.py`). A fold ghost comes from only one of the two
frequency-switching halves, so the other half is clean there. With this option, masked channels that are
pure ghosts of a positive carrier one throw away are refilled from the clean half
(dysh `getfs(fold=False)`, with the folded dumps' masks carried over), offset to
the production fold by the local median difference. Every other channel is
unchanged. Refilled channels have half the integration and are listed in a
`*.prefold.npy` sidecar and the `n_chan_prefold` column of `{session}_flags.csv`.
Stage 1 takes about twice as long. On AGBT25A_129 IF1 it refilled 16% of the masked channels and halved the NaN
1 km/s channels in the OH integration windows; W moved by a median 0.04 (1667) and 0.11 (1665)
sigma, max 1.1 sigma (`validation/agbt25a129/compare_prefold.py`). Off by default.


## Look at the results

```python
import pandas as pd
import matplotlib.pyplot as plt
from ohreduce import products

v, t = products.read_post(cfg, "108+1", "OH1667")            # Stokes I, 1 km/s, K
v_xx, t_xx = products.read_post(cfg, "108+1", "OH1667", pol="XX", kms1=False)

plt.plot(v, 1e3 * t)
plt.axvspan(*cfg.protect_kms, color="0.9")
plt.xlabel("v_LSR (km/s)"); plt.ylabel("Ta (mK)"); plt.show()

qa = pd.read_csv(cfg.post_dir / "postbaseline_qa.csv")      # rms per product
print(qa[qa.pol == "II"][["name", "line", "rms_1kms_mK", "n_rfi_chan"]])
```

Product files (all under `cfg.reduced_dir`):

| File | Columns |
|---|---|
| `prebaseline/{name}_{line}_{pol}.csv` | `velocity_kms`, `Ta_K` (unbaselined), `freq_Hz`, `Ta_K_rfi_masked`, `rfi_mask`, `protected` |
| `prebaseline/{name}_{line}_{pol}.fits` | the same spectrum as a dysh tabular FITS |
| `postbaseline/{name}_{line}_{pol}.csv` | `velocity_kms` (ascending), `Ta_K_basesub`, `Ta_K_clean` (flagged = NaN), `baseline_K`, `rfi_mask` |
| `postbaseline/{name}_{line}_{pol}_1kms.csv` | `velocity_kms`, `Ta_K_clean` (Gaussian-smoothed to 1 km/s) |
| `postbaseline/postbaseline_qa.csv` | `name`, `line`, `pol`, `rms_native_mK`, `rms_1kms_mK`, `n_rfi_chan` |

`pol` is `XX`, `YY` (from `cfg.pol_name`) or `II` (Stokes I).


## Science analysis

The analysis modules read the post-baseline products. Functions that need
sky positions take a `name_to_galactic(name) -> (l_deg, b_deg)` callable;
functions that compare with HI take `hi_loader(name)` returning a DataFrame
with columns `v_lsr_kms` and `Tb_K`.

```python
import numpy as np
from ohreduce.analysis import kinematics, columns, ratios, terminal, scaleheight

def name_to_galactic(name):                  # '108+1' -> (108.0, 1.0)
    l, b = name.replace("-", "+-").split("+", 1)
    return float(l), float(b)

# Kinematic radius and distance (flat rotation curve; NaN where unreachable)
R = kinematics.rgal_of_v(np.array([-80.0, -40.0]), 108.0, 1.0)    # kpc
d = kinematics.dist_of_rgal(R, 108.0, 1.0)                         # kpc

# Line ratios (both write a CSV into cfg.reduced_dir)
peaks = ratios.peak_ratios(cfg)                       # line_ratios.csv
radial = ratios.ratio_vs_rgal(cfg, name_to_galactic)  # ratio_vs_Rgal.csv

# OH column and surface density (needs the Haslam 408 MHz map)
haslam = "~/haslam408_dsds_Remazeilles2014_ns2048.fits"
table = columns.channel_table(cfg, "108+1", name_to_galactic, haslam_path=haslam)
sigma = columns.surface_density_summary(cfg, name_to_galactic, haslam_path=haslam,
                                        hi_loader=load_hi)   # optional HI/CO

# Terminal velocities and scale heights (need an HI loader)
v_oh, v_hi = terminal.terminal_velocities(cfg, "108+1", load_hi)
res = scaleheight.run(cfg, load_hi, name_to_galactic,
                      positions=["108+1", "108+2", "108+4", "108+5"])
```

Gaussian decomposition (needs the `bayes` extra):

```python
from ohreduce.analysis import decompose

v, t, noise = decompose.load_oh(cfg, "108+1")
rows = decompose.decompose_spectrum(v, t, noise, prior_line_area=0.05,
                                    prior_fwhm=10.0, prior_velocity=[-60.0, 30.0],
                                    max_n_clouds=4)
```

Read the caution on terminal velocities in `help(ohreduce.analysis.terminal)`
before quoting one: a single marginal excursion can set the OH value.


## Diagnostics and QA

```python
from pathlib import Path
from ohreduce import diagnostics, fourier, artifacts

# Which baseline order? Injection-recovery of a broad line vs order and ridge.
df = diagnostics.baseline_study(cfg, positions=["108+1", "148+3"])
Path("figures").mkdir(exist_ok=True)
diagnostics.plot_baseline_study(df, save_prefix="figures")   # figures/baseline_order_study.png

# Did a bandpass ripple survive? (writes fourier_ripple_survey.csv)
table = fourier.survey(cfg)
print(fourier.injection_test(cfg, name="148+3"))             # ~1.0 = filter is safe

# Known instrumental artifacts inside the science window
cat = artifacts.load_known_artifacts("known_artifacts.csv")
```

### Session jackknife: STANDARD PROCEDURE before quoting any W

Run a per-session jackknife on every science window before a line (or a
limit) is reported.  For each session s, average only that session's items,
average all OTHER sessions' items, and compare the integrated intensities:

    z_s = (W_s - W_rest) / sqrt(sig_s^2 + sig_rest^2)

with each sigma measured empirically, as the robust scatter of W over
same-width windows on the line-free channels of that average.  That way it
includes baseline ripple, not only radiometer noise.  A real sky line is
common to all sessions and cancels in the difference.  Flag |z| > 3.5
(about 100 tests per survey) and mask or drop the offending session for
that line.  A clean spectrum from fewer sessions is better than a biased
one from all of them.

Why the item-level flaggers are not enough: they compare items within a
session (signal vs reference phase, XX vs YY) or each item with the
all-item template.  An artifact that is identical in all four items of one
session (both phases, both pols) passes every one of those tests.

Found in AGBT24B_320 (2026-11-27): in MW-C10 session 16, the flagged
1664.4-1664.8 MHz (topocentric) broad RFI left an unflagged -10 to -15 mK
skirt.  That skirt produced a 5-10 sigma "negative 1665 line" in MW-C10_2
that no item-level test caught; the session jackknife gives z = -4.4.

Reference implementation:
`~/AGBT24B_320_nuclearwindsurvey/reduction/session_jackknife.py`
(whole-session drops per product via `linefree.SESSION_DROP`; no channel masks).  It is not yet
upstreamed: move it into `ohreduce.diagnostics` when a second project
needs it.


## Running long reductions in parallel

Sessions are independent, so stage 1 can be split across processes. Each
AGBT25A_129 session takes about a minute and 1.6 GB of RAM. A driver that
takes session numbers (like `validation/agbt25a129/run_stage1.py`):

```bash
for w in 0 1 2 3; do
  python validation/agbt25a129/run_stage1.py \
      --sessions $(python -c "print(*[i for i in range(1, 27) if i % 4 == $w])") \
      > logs/stage1_w$w.log 2>&1 &
done
wait
```

Run stages 2 and 3 once all sessions are cached.

Or, in Python, `calibrate.reduce_sessions(cfg, workers=N)` (one process per
session, `fork`; a failed session is reported and the others continue).
Memory sets `N`: about 1-2 GB per worker.


## Tests and real-data validation

```bash
cd ~/ohreduce
pytest -q                          # whole suite, ~1 min
pytest -q -m "not localdata"       # skip tests that need the AGBT19A_484 data tree
pytest -q tests/test_regression_agbt19a484.py   # exact reproduction of 19A_484 products
pytest -q --runxfail tests/test_review_*.py     # show the documented open issues failing
```

- Status at 1.0.0: 251 passed, 12 xfailed. The 12 strict xfails document
  11 review risks/nits and the open terminal-velocity edge question. A
  strict xfail that starts passing fails the suite, as a reminder to remove
  its marker.
- `localdata` tests read `~/AGBT19A_484_outergalaxy`. The regression test
  rebuilds every 19A_484 pre/post-baseline product from the frozen session
  cache and requires them to match the reference products exactly.
- `validation/agbt25a129/` re-reduces AGBT25A_129 from raw SDFITS and
  compares it with an independent GBTIDL reduction; its README has the
  commands and the 2026-11-24 result (OH1667 W correlation 0.92 with GBTIDL).

A catalogue of every test file is at the end of this README.


## Common pitfalls

- **Changed a flagging setting and nothing changed?** The stage-1 cache is
  keyed only on (session, position, IF, pol). Re-run `reduce_session` with
  `overwrite=True` (or delete `cfg.cache_dir`). `reduce_session` warns,
  naming the changed fields, when the cache was made with a different
  stage-1 config; callables such as `scan_selector` are not tracked.
- **Line looks eaten by the baseline?** Check that `cfg.protect_kms` covers
  all the emission and keep `baseline_order` low; use
  `diagnostics.baseline_study` to choose it.
- **Quoting temperatures?** Products are Ta. Divide by eta_mb (~0.95 at 18 cm)
  for the main-beam scale.
- **Several projects in one session?** Fine: there is no module-level state;
  give each its own `ProjectConfig` and `reduced_dir`.
- **`ProjectConfig` raises ValueError?** `sdfits_dir` must exist, every line
  in `windows` needs a `restfreqs` entry, and `protect_kms` must lie inside
  `analysis_kms`.

## Temperature scale (Ta, not Tb)

Every spectrum the pipeline writes is ANTENNA temperature, Ta, in K.
There is no Ta -> Tb (or Ta -> Tmb) conversion in the reduction.

- Stage 1 calibrates with dysh `getfs` at its default `units="ta"`: Ta,
  not Ta* (no atmospheric-opacity or rear-spillover correction; ~1% at
  18 cm).
- The cache, `prebaseline/` and `postbaseline/` products are all Ta.
  Their column names say so: `Ta_K`, `Ta_K_rfi_masked`, `Ta_K_basesub`,
  `Ta_K_clean`.
- The ONLY beam-efficiency correction in the package is inside
  `analysis.columns.channel_table`. It computes `Tmb = Ta * eta_mb` with
  `eta_mb=1.05` before the N(OH) formula, so the column densities (and
  the surface densities built from them) are on the main-beam scale.
  - That argument is 1/efficiency, not the efficiency: 1.05 ~ 1/0.95,
    and GBT eta_mb ~ 1.32 eta_A ~ 0.95 at 18 cm. Passing 0.95 would make
    the columns ~10% too low (review finding D-R2).
  - The value is a per-call default, not a `ProjectConfig` field, so
    every project inherits it silently.
- Everything else stays in Ta:
  - `ratios`: the factor cancels in a line ratio.
  - `terminal`: thresholds are in units of the rms, so the factor
    cancels.
  - `scaleheight`: W(OH) is in Ta, but h depends only on the shape of
    W(z).
  - `decompose`: the Gaussian amplitudes and line areas are in Ta.
    Anything that turns those areas into a column outside
    `channel_table` must apply eta_mb itself (AGBT19A_484
    `decompose_fmol.py` does).
- The OH-vs-HI comparisons (`terminal`, `scaleheight`) put OH in Ta next
  to HI4PI in Tb. That is fine for thresholds and profile shapes, not for
  absolute brightness comparisons.

When quoting a temperature or an integrated intensity from the products,
divide by eta_mb (~0.95) yourself if you want the main-beam scale.
Strictly, Ta/eta_mb is the main-beam temperature, and equals Tb only for
emission that fills the main beam without extending far beyond it. The
GBT's unblocked aperture keeps the difference small even for very
extended emission, but it is worth one line in a methods section.


## Noise estimates and off-line regions

Every noise sigma in the package is `baseline.mad_sigma` (1.4826 x the
median absolute deviation about the median): equal to the standard
deviation for Gaussian noise, but not inflated by RFI, line residuals or
NaN channels. `tests/test_noise_estimator.py` enforces this.

The analysis modules estimate their noise rms from an off-line
(emission-free) velocity region derived from the project config:
`ohreduce.analysis.default_off_kms(cfg)` = `cfg.protect_kms` padded outward
by `OFF_PAD_KMS` = (30, 25) km/s, overridable per call via `off_kms=`
(`terminal`, `scaleheight`) or `window=` (`decompose.load_oh`, which crops
and estimates noise relative to `cfg.protect_kms`). For AGBT19A_484 this
reproduces the historical hardcoded (-160, 50) km/s region exactly
(pinned by `tests/test_analysis_smoke.py`); other projects get regions that
follow their own protect window.


## Dysh compatibility

dysh 1.0.1's `Spectrum.average(align=True)` rebuilds every input's spectral
axis from the topocentric SDFITS meta before aligning, so sessions are
aligned topocentrically and narrow features land displaced by the sessions'
VFRAME spread (1-4 km/s; a mispointed AGBT21A_088 scan produced a fake maser
23 km/s away). See `docs/dysh_average_frame_bug.pdf`.

`ohreduce.dysh_compat` provides two workarounds:

- `frame_aware_average` (used by `combine.combine_position` since commit
  d599c1f): interpolates every input from its own stored, frame-converted
  axis onto the first input's axis and averages with EXPOSURE/TSYS^2
  weights. `nan_policy="any"` (used with staged flagging) blanks a channel
  masked in any input.
- `checked_average` (the older approach, still exported): calls dysh's
  average and restores the reference axis only if dysh's result disagrees,
  so a future fixed dysh is not double-corrected.

The average's mask and per-channel weights are recomputed in the true
frame too (before 2026-11-24 dysh's topocentric mask could NaN good
channels; review C-B1).


## Module reference

### ohreduce/__init__.py

Package entry point.  Sets `__version__` (kept equal to the version in
pyproject.toml by tests/test_version.py) and re-exports the two
names most project scripts import directly: `ProjectConfig` (from
config.py) and `checked_average` (from dysh_compat.py).  It has no logic;
importing `ohreduce` also imports dysh (via dysh_compat).

### ohreduce/config.py

Defines `ProjectConfig`, the single frozen object that carries everything
project-specific (paths, spectral windows, rest frequencies, velocity
ranges, naming, RFI options).  Every public ohreduce function takes it as
its first argument; there is no module-level state anywhere in the
package.  It sits at the very start of the pipeline: each project builds
one in its own `reduction/` code and passes it to calibrate -> combine ->
baseline -> products -> analysis.

#### ProjectConfig(project, sdfits_dir, reduced_dir, windows, restfreqs, protect_kms, analysis_kms, pol_name, object_to_name, positions, ...)
Frozen dataclass holding one project's configuration.  Validated at
construction (`__post_init__`).  Used by every module.  Gotchas: frozen is
shallow (the dict/list fields can still be mutated in place, bypassing
validation), and `hash(cfg)` raises TypeError because of the dict fields,
so it cannot key an lru_cache.

| field | type | default | meaning |
|---|---|---|---|
| project | str | required | GBT project code, e.g. "AGBT19A_484". Raw dirs are `{project}_NN.raw.vegas`; session NN is labelled "sNN". |
| sdfits_dir | Path (str ok) | required | Directory holding the `*.raw.vegas` session dirs. Must exist (ValueError). |
| reduced_dir | Path (str ok) | required | Root of all products; cache/, prebaseline/, postbaseline/ live under it. |
| windows | dict | required | `{name: {"ifnums": [...], "lines": [...]}}`. LAST line of a window is its velocity reference. Each ifnum should be in one window only (not checked). Optional `"protect_kms": {line: (vlo, vhi)}` per window gives lines their own protected range in their own frame (see "RRL windows: per-line protect ranges"). Optional whole-band keys (all off by default): `"fsw_throw_hz"` (switching throw, Hz); `"protect_ghosts": True` (also protect every line's range at ±throw, the negative fold images; needs the throw); `"fit_band": True` (postbaseline fits the whole band minus its edges instead of analysis_kms; products are still cropped to analysis_kms); `"edge_trim_hz"` (edge dropped, one value or (low-frequency edge, high-frequency edge), default the throw; after dysh's fold only the LOW-frequency edge, one throw wide, is single-phase in AGBT19A_484, so `(4e6, 0.5e6)` fits it); `"baseline_order"` (this window's order). |
| restfreqs | dict | required | `{line: rest frequency [Hz]}`; must cover every line in `windows`. These, not the SDFITS RESTFREQ, set every velocity axis: the header holds the frequency each IF was TUNED to, which need not be a line (AGBT19A_484: IF0 at 1617.4 MHz to keep GLONASS out of the 1612 band, IF1/2 at 1666.4 MHz to fit 1665 and 1667 in one IF). |
| protect_kms | tuple | required | `(vlo, vhi)` LSRK radio velocity [km/s] that may hold real signal: RFI flagging is gated inside it, baselines fitted outside it. Must satisfy vlo < vhi and lie inside analysis_kms. |
| analysis_kms | tuple | required | `(vlo, vhi)` LSRK velocity span [km/s] of the baseline fit and the products. |
| pol_name | dict | required | `{plnum: label}`, e.g. `{0: "YY", 1: "XX"}`; names per-pol products. |
| object_to_name | Callable | required | `OBJECT -> position name`; keys the cache pickles, so must be one-to-one. |
| positions | list | required | Position names iterated by combine/analysis loops by default. |
| baseline_order | int | 3 | Default polynomial order of the baseline fit (baseline.py). |
| r0_kpc | float | 8.178 | Sun's galactocentric radius [kpc] for kinematic distances (analysis). |
| v0_kms | float | 220.0 | Flat rotation-curve speed [km/s] (analysis). |
| flag_neg_in_protect | bool | False | Also flag deep narrow NEGATIVE spikes (fsw fold ghosts) inside protect_kms; only when no real absorption is expected (baseline.flag_rfi_velocity). |
| source_filter | Callable or None | None | Predicate on the stripped OBJECT string; None = OBJECT starts with "OH_". |
| scan_selector | Callable or None | None | `(sdf, src, scans, ifnum) -> list[int]`, for IFs that carry several tunings in a session; [] skips that (source, IF). Must not edit `scans` in place. |
| exclude_sessions | tuple | () | `(("s25", "M31-3"), ...)`: (session, position) pairs that `combine.load_cache` skips (all IFs and pols), so they are left out of every combine. Stage 1 still caches them. |
| rfi_topo_hz | tuple | () | `((center_hz, halfwidth_hz[, sessions]), ...)` fixed topocentric carriers, NaN-masked (with +-throw fold ghosts) in each session average before the frame change. `sessions` must be a collection, not a bare string. |
| staged_flagging | bool | False | Use the staged flagger (calibrate._reduce_staged) instead of the legacy stage-1 path; also writes `*.topo.npy` sidecars. |
| simple_flagging | dict or None | None | The standard flagging for new projects: `{}` = all defaults, or overrides per stage (`sumthreshold`, `kurtosis`, `session_kurtosis`, `tsys_max`; see `simple.SIMPLE_DEFAULTS`). Not with `staged_flagging`. None = legacy path. |
| staged_params | dict or None | None | Per-stage kwargs: "stage2", "stage2b", "moments" (opt-in, + "excise"), "scan_quality" (opt-in), "stage4", "stage6", "stage6_guard", "prefold" (opt-in). |
| global_carriers_hz | tuple | () | Stage-6 catalogue `((center_hz, halfwidth_hz), ...)` from build_global_catalogue, re-tested per session in a second pass (needs overwrite=True). |

#### ProjectConfig.__post_init__(self)
Coerces `sdfits_dir`/`reduced_dir` to Path (via `object.__setattr__`,
since the class is frozen) and validates: sdfits_dir exists, every window
line has a rest frequency, `analysis_lo <= protect_lo < protect_hi <=
analysis_hi`, and the same for every per-line range of a window's
`"protect_kms"`, whose keys must be lines of that window.  Raises ValueError.  Does not check that IFs are unique
across windows or that window dicts have the right keys.

#### ProjectConfig.cache_dir (property)
`reduced_dir / "cache"`: per-session pickles, `.topo.npy` sidecars, QA
CSVs.  Used by calibrate and combine.

#### ProjectConfig.pre_dir (property)
`reduced_dir / "prebaseline"`: combined spectra before baselining
(products.py, diagnostics, analysis).

#### ProjectConfig.post_dir (property)
`reduced_dir / "postbaseline"`: baseline-subtracted products.

#### ProjectConfig.raw_dirs (property)
Sorted list of `{sdfits_dir}/{project}_*.raw.vegas`.  Used by project
run scripts (not by the package itself).  Lexicographic sort: correct
while session numbers are zero-padded to equal width.

#### ProjectConfig.ref_restfreq(self, ifnum) -> float
Rest frequency [Hz] of the LAST line of the first window containing
`ifnum` (OH 1667 for the shared 1665/1667 IF).  Used by calibrate's
stage 1 to place the protected velocity window.  KeyError if the IF is in
no window.

#### ProjectConfig.window_of(self, ifnum) -> str
Name of the first window containing `ifnum`; KeyError if none.

#### ProjectConfig.line_protect_kms(self, window, line) -> tuple
`(vlo, vhi)` of `line` in its own frame: the window's `"protect_kms"`
entry, else `cfg.protect_kms`.

#### ProjectConfig.protect_ranges(self, window, line=None)
Protected range(s) on `line`'s velocity axis (default: the reference
line).  A window without `"protect_kms"` returns `cfg.protect_kms`
itself; otherwise a list with every line's own range mapped exactly onto
this axis.  Every protect-aware function in baseline.py (`protect_mask`,
`window_channel_index`, `robust_baseline`, `flag_rfi_velocity`,
`offline_rms`, `finalize(..., protect_kms=)`) takes either form.

### ohreduce/calibrate.py

Per-session calibration, RFI flagging and caching: the first data-touching
step of the pipeline.  `reduce_session` loads one raw GBT session with
dysh, calibrates and folds each (source, IF, pol) frequency-switched
scan, flags RFI, time-averages with Tsys weighting, masks fixed
topocentric carriers while the axis is still topocentric, converts to
LSRK and pickles the session average to `cfg.cache_dir`, where
combine.py picks it up.  With `cfg.staged_flagging` the staged flagger of
staged_flagging.py runs instead, and the module also provides the
cache-wide passes (stage 5 epoch stacks, recurring carriers, stage-6
catalogue).  The pickle schema `dict(spec, session, source, name, ifnum,
plnum, exposure, tsys, n_int, n_flagged)` is frozen.

#### _is_outlier_high(x, nsigma)
One-sided robust outlier test: `x > median + nsigma * MAD-sigma`, NaN
ignored and never flagged; returns all-False when the MAD sigma is 0 or
non-finite.  Input: 1-D per-dump statistics.  Called by
`detect_bad_dumps`.

#### detect_bad_dumps(waterfall, win_idx=None, edge_frac=0.06, sigma_rms=5.0, sigma_peak=8.0, sigma_win=6.0, sigma_broad=5.0, broad_width=96)
Stage 1: flags whole dumps of one scan's waterfall (ndump, nchan) [K].
Each dump's residual against the per-channel median over time is tested
for high rms, a high single-channel peak, a broad bump (after a
`broad_width`-channel boxcar), and a peak inside the science window
`win_idx` (full-axis channel indices).  Returns bool (ndump,).  Called by
both reduce paths.  Gotchas: band edges (`edge_frac` each side) are
excluded from the rms/peak/broad tests but not from the window test;
needs several dumps (callers skip scans with < 4).

#### _scan_waterfall(so, max_int=128)
Legacy-path helper: reads a dysh FSScan integration by integration
(`so.getspec(i)`), skipping unreadable or all-NaN dumps.  Returns
`(waterfall (n, nchan) [K], first Spectrum, intnums)`, or
`(None, None, [])`.  Called by `reduce_session` (legacy).  Gotcha: only
the first `max_int` = 128 integrations are read, so later dumps are never
stage-1 flagged.

#### topocentric_rfi_mask(freq_hz, rfi_topo_hz, throw_hz=None, session=None)
Bool channel mask (nchan,) for carriers at fixed topocentric frequency:
`|f - c| <= halfwidth` for each entry `(c, halfwidth[, sessions])` [Hz],
plus the fsw fold images at `c +- throw_hz` when a throw is given.
Session-restricted entries apply only when `session` is in the list.
Called by both reduce paths (cfg.rfi_topo_hz, stage 6 catalogue) and
`apply_recurring_carriers`.  Gotcha: `sessions` must be a collection; a
bare string is substring-matched.

#### fs_throw_hz(index, scans, ifnum, plnum)
Frequency-switch throw [Hz] = |median CRVAL1(SIG=T) - median
CRVAL1(SIG=F)| over the given scans/IF/pol of a GBTFITSLoad index
(`sdf._index`).  None when either phase is missing.  Called by both reduce
paths and by `stage5_epoch_carriers`.

#### cache_path(cfg, session, name, ifnum, plnum)
`{cache_dir}/{session}_{name}_if{ifnum}_pl{plnum}.pkl`.  The whole cache
key: config changes are not part of it (use overwrite=True).  The staged
sidecar is the same path with `.topo.npy`.

#### _sources_scans(sdf, source_filter=None)
`{OBJECT: sorted unique scan numbers}` for the science objects of a
loaded session (OBJECT stripped; default predicate "starts with OH_").
Scan lists span all IFs.  Called by `reduce_session`.

#### select_scans(cfg, sdf, src, scans, ifnum)
Applies `cfg.scan_selector` to one (source, IF) scan list and casts to
int; returns the list unchanged without a selector.  [] means skip.
Called by `reduce_session`.  Gotcha: the same `scans` list is passed for
every IF, so a selector must not mutate it.

#### _line_guard(spec_by_pol, partner_idx, f_lsr, rests, cols, guard_kms=2.0, veto_nsigma=3.0, hp_size=41)
Stage-6 safety net: returns True for candidate channels (`cols`) where
BOTH OH main lines show same-sign signal of >= `veto_nsigma` (robust
sigma of the high-passed spectrum) within +-`guard_kms` [km/s] at the same
LSR velocity, in the same pol, i.e. a real line that a catalogued carrier
frequency happens to sit on.  All-False in a single-line IF.  Called by
`_reduce_staged`.

#### _nan_fill_masked(spec, extra_mask=None)
Writes NaN into every masked channel of a dysh Spectrum (own mask OR
`extra_mask`) and updates both `_data`'s mask and `spec.mask`, in place;
needed because `flux.value` ignores the mask.  Returns the total masked
count (not just new ones).  Called by `_reduce_staged` and
`apply_recurring_carriers`.

#### _protect_mask_topo(cfg, spec, ifnum)
Bool channel mask of the protected velocity window of EVERY line in the
IF, computed on the LSRK version of a topocentric Spectrum (not modified).
Called by `_reduce_staged`.

#### _reduce_staged(cfg, sdf, session, src, name, scans, ifnum, plnums, fdnum, verbose=True)
Staged flagging and averaging for one (session, source, IF), all pols in
`plnums` together.  Per scan: stage 1 bad dumps, stage 2 waterfall cells,
stage 2b scan-average channels (session-wide union); opt-in 2m moments and
2c wander-scan drop; opt-in stage 6 catalogue re-test; stage 3 dysh
`timeaverage(weights="tsys")` on the topocentric axis; stage 4 session
carrier mask; then ONE union mask applied to all pols, NaN-filled, and
the spectrum set to LSRK.  Returns `({plnum: payload + private _* QA
keys}, candidate DataFrame or None)`.  Called by `reduce_session`.
A source with no scan of >= 4 dumps is skipped with a note (returns
`({}, None)`).  Gotcha: the "one mask" only covers the pols passed in
(`reduce_session` always passes every requested pol of a group).

#### reduce_session(cfg, path, plnums=(0, 1), fdnum=0, overwrite=False, verbose=True)
Reduces one raw session directory: every science OBJECT x every IF in
`cfg.windows` x `plnums` whose pickle is missing.  Legacy path: stage-1
flags via `sdf.flag`, Tsys-weighted time average, `rfi_topo_hz` masking,
LSRK, pickle.  Staged path: `_reduce_staged` per (source, IF), pickles +
`.topo.npy` sidecars + `{session}_flags.csv`,
`_carrier_candidates.csv`, `_moment_channels.csv`.  Returns the list of
flag rows ([] when the cache is complete).  Called by project run
scripts.  Cache validity is "pickle exists"; a `{session}.stage1.json`
sidecar records the stage-1 config and a cache hit under a different
config warns, naming the changed fields.  In staged mode, if any pol of a
(source, IF) is missing, all its pols are re-reduced together.  Gotcha:
per-session CSVs hold only this call's rows.

#### apply_recurring_carriers(cfg, carriers, verbose=True)
Masks carriers `((center_hz, halfwidth_hz[, sessions]), ...)` (typically
from `stage5_epoch_carriers`) into the already-cached staged pickles,
using each pickle's `.topo.npy` axis; rewrites pickles in place.  Returns
the number of newly masked channels; idempotent.  Legacy pickles (no
sidecar) are skipped.  A later `reduce_session(overwrite=True)` undoes it.

#### build_global_catalogue(cfg, stage5_table=None, verbose=True, **catalogue)
Stage 6 part 1: clusters the flagged rows of every
`s*_carrier_candidates.csv` (and of a stage-5 table) with
`staged_flagging.global_carrier_catalogue` into
`((center_hz, halfwidth_hz), ...)` for `cfg.global_carriers_hz`; returns
`(entries, cluster_table)`.  Read-only on the cache.  Gotchas: the
channel width comes from the first pickle's sidecar (IndexError with no
pickles, FileNotFoundError if that pickle is legacy, one width for all
IFs); a partially re-run session's CSV may be missing sources.

#### stage5_epoch_carriers(cfg, tol_kms=1.0, verbose=True, **stage4)
Stage 5: groups sessions by their topocentric-to-LSR shift (within
`tol_kms` [km/s]), stacks all cached spectra of a group per IF and pol on
one topocentric axis (`staged_flagging.topocentric_stack`), and runs the
stage-4 rules on the stack, so a carrier too weak for one session reaches
~sqrt(N) higher significance.  Returns `(carriers, table)`, carriers as
`(center_hz, 0.6 * channel_width, frozenset(group sessions))` for
`apply_recurring_carriers`.  Gotchas: the fsw throw is read from the
group's first raw session and any failure silently drops the fold-ghost
masking; `len(sel) >= 2` counts pol records, not sessions.

### ohreduce/staged_flagging.py

Pure-numpy/pandas RFI detectors for the opt-in "staged flagging" path
(`ProjectConfig.staged_flagging = True`).  Everything here works on the
TOPOCENTRIC frequency axis, before any LSR conversion, because a terrestrial
carrier is only sharp and fixed there.  The module holds no dysh code: the
orchestration (reading scans, applying masks, time-averaging with dysh,
caching) is in `calibrate._reduce_staged`, `calibrate.stage5_epoch_carriers`
and `calibrate.build_global_catalogue`, which call these functions.  Order
in the pipeline: stage 1 (calibrate.detect_bad_dumps) -> 2 -> 2b -> 2c ->
2m (opt-in) -> 6 (catalogue re-test, second pass) -> 3 (dysh time average)
-> 4 per session -> 5 across sessions -> global catalogue -> second pass.

Conventions: waterfalls are [ndump, nchan] arrays in K with NaN for flagged
cells; spectra are [nchan]; frequencies in Hz; velocities are radio
convention in km/s; `edge_frac` (default 0.06) of the band at each end is
excluded from noise estimates and detection; "sigma" is always a MAD sigma
(`baseline.mad_sigma`, NaN-aware).

`C_KMS` -- speed of light, 299792.458 km/s.

#### _stage2_residual(wf, run_size=31, edge_frac=0.06)
Removes each channel's time median, then each dump's median across
(non-edge) channels, and divides by the running median (over `run_size`
channels) of the channels' temporal MAD sigma.  Returns `(z [ndump, nchan],
sigma_chan [nchan] K, sigma_ref [nchan] K)`.  Called by
`waterfall_channel_mask` and `waterfall_moment_flags` so both share the
same normalisation.  Gotcha: the divisor is the NEIGHBOURS' sigma, not the
channel's own.

#### waterfall_channel_mask(wf, nsigma_cell=7.0, nsigma_chan=6.0, run_size=31, edge_frac=0.06)
Stage 2.  Bool [ndump, nchan] mask of single cells beyond `nsigma_cell`
(either sign) and of whole channels whose temporal sigma exceeds the
neighbour reference by `nsigma_chan` spreads (flickering channels).  Steady
carriers and steady lines are removed with the time median and are never
touched.  Called per scan and pol by `calibrate._reduce_staged`, after
stage 1 has set bad dumps to NaN.  Gotchas: fewer than 4 dumps -> nothing
flagged; band edges never flagged; params via `staged_params["stage2"]`.

#### _dagostino_skew_z(g1, n)
D'Agostino (1970) Gaussianising transform of the biased sample skewness
`g1` from `n` samples (same as `scipy.stats.skewtest`).  Broadcasts over
[nchan]; NaN for tiny n.  Used by `waterfall_moment_flags`.

#### _anscombe_kurt_z(b2, n)
Anscombe & Glynn (1983) transform of the PEARSON kurtosis `b2` (Gaussian ~3,
not excess) from `n` samples (same as `scipy.stats.kurtosistest`).  Used by
`waterfall_moment_flags`, which passes `excess + 3`.

#### waterfall_moment_flags(waterfalls, nsigma=5.0, excise_nsigma=3.5, run_size=31, edge_frac=0.06, min_dumps=20)
Stage 2m, an opt-in diagnostic (`staged_params["moments"]`, with
`"excise": True` to actually remove cells).  Pools the stage-2-normalised
cells of all waterfalls per channel, computes skew and kurtosis over time,
Gaussianises them and scores each channel against the empirical
median/MAD across channels.  Catches channels with a few moderate bursts
that stage 2's robust statistics cannot see.  Returns a dict with
`channels` (bool [nchan]), `z_skew`, `z_kurt`, `n` (cells per channel) and
`cell_masks` (one [ndump_i, nchan] bool per input: the burst cells of
flagged channels beyond `excise_nsigma`).  Gotchas: `waterfalls` must be
non-empty with a common nchan; waterfalls with < 4 dumps contribute
nothing; skew is two-sided, kurtosis one-sided; needs >= 10 scoreable
channels.

Nested helper `_robust(x)`: scores a per-channel statistic against its
median/MAD over the usable (`ok`) channels -- an empirical null, since real
data are ~1.3x wider than Gaussian. Returns all-NaN with < 10 usable channels.

#### _dump_column_z(wf, cols, hp_size=41, edge_frac=0.06)
Per-dump significance at channel indices `cols`: each dump minus its own
running median ACROSS CHANNELS (a spectral high pass, so a steady carrier
survives), divided by that dump's MAD sigma.  Returns [ndump, len(cols)];
NaN for dumps with < half their channels finite.  Used by
`carrier_waterfall_flags`.

#### carrier_waterfall_flags(waterfalls, cols, nsigma_dump=3.0, nsigma_steady=3.0, hp_size=41, edge_frac=0.06, max_burst_frac=0.5)
Stage 6: re-tests catalogued carrier channels (`cols`, from
`global_carriers_hz` via `calibrate.topocentric_rfi_mask`) on every
waterfall of one session/source/IF.  Dumps beyond `nsigma_dump` are
"bursts" to excise; the remaining dumps are pooled Stouffer-style
(sum/sqrt(n)) and a column beyond `nsigma_steady` is "steady" and masked for
the whole session.  Returns `(dump_masks list of [ndump_i, ncols] bool,
steady [ncols] bool, z_steady [ncols])`.  Called by `_reduce_staged`
(params `staged_params["stage6"]`); steady columns then go through
`calibrate._line_guard`.  A column with more than `max_burst_frac` of its
finite dumps flagged is also steady (so the verdict cannot weaken as a
carrier gets stronger), and steady columns are never excised dump by dump,
so the line guard decides them.

#### masked_weighted_average(waterfalls, masks, weights)
Cell-by-cell weighted average of [ndump_i, nchan] waterfalls with per-dump
weights (EXPOSURE/TSYS**2), skipping masked and NaN cells.  Returns
`(avg [nchan], summed weight [nchan])`, NaN where no cell survives.
Gotchas: no caller in the package (the pipeline uses dysh
`ScanBlock.timeaverage`); a NaN weight blanks every channel; an empty list
raises TypeError.

#### partner_line_index(f_lsr_hz, restfreqs_hz, protect_kms)
For a two-line IF (OH 1665 + 1667), maps every channel inside one line's
`protect_kms` window to the channel where the OTHER line sits at the same
LSR radio velocity; all other channels (and single-line IFs) get -1.
Input axis in LSRK Hz, any order.  Called by `_reduce_staged`,
`stage5_epoch_carriers`; consumed by `scan_channel_flags`,
`session_carrier_mask` and `calibrate._line_guard`.  Gotcha (review A-R1): a
partner that falls off the band maps to the band-edge channel, not -1.

#### _partner_confirms(z, c, partner_idx, veto_nsigma, reach=1)
True when the partner of channel `c` shows same-sign significance >=
`veto_nsigma` within +-`reach` channels.  False with no partner.  Used by
`scan_channel_flags`.

#### scan_channel_flags(spec, protect, partner_idx=None, nsigma=7.0, veto_nsigma=2.0, hp_size=41, edge_frac=0.06)
Stage 2b.  On one SCAN's time average (topocentric, K), flags in-window
channels beyond `nsigma` (either sign) unless the partner line confirms
them -- diffuse OH is far below detection in one ~10 min scan, so an
in-window spike there is RFI.  Returns bool [nchan]; `_reduce_staged` ORs
it into a session-wide mask applied to every scan and pol.  Params via
`staged_params["stage2b"]`.

#### scan_delay_ratio(f_lsr_hz, spec, restfreqs_hz, halfwin_kms=40.0, core_kms=10.0, order=4, band_us=(5.0, 35.0), floor_min_us=100.0)
Stage 2c metric.  Per line, fits an order-4 polynomial to the two wings
(10 <= |v| <= 40 km/s), Blackman-Harris-FFTs each wing's residual, and
divides the mean power at delays 5-35 us (integration-window-scale wander)
by the mean power above 100 us (white floor).  Returns the worst ratio over
lines (~1 for noise), or NaN without usable wings.  The line core never
enters, so a bright narrow line does not raise it.  Called per scan by
`_reduce_staged`.

#### bad_scans_by_delay(ratios, max_ratio=3.0)
Bool per scan: ratio > `max_ratio` (absolute threshold); NaN never flags.
Used by `_reduce_staged` when `staged_params["scan_quality"]` is set.

#### _highpass(y, size)
`y` minus its running median (`size` channels); NaN runs are linearly
interpolated for the filter only and stay NaN in the output (a global-median
fill created fake 8-12 sigma plateaus beside masks).  All-NaN in -> all-NaN
out.  Used throughout this module and by `calibrate._line_guard`.

#### _cluster_fill(mask_idx, nchan, max_gap=12, min_count=4, grow=1)
Turns a dense comb of individually flagged channels into one masked span:
runs of >= `min_count` flagged indices with consecutive gaps <= `max_gap`
are filled from first to last, grown by `grow`.  Returns bool [nchan].
Used by `session_carrier_mask` (disable with `cluster_min=0`).

#### _is_fold_image(f, z, f0, k, throw_hz, df, reach, ratio, neg_nsigma, masked=None, z_wide=None)
Decides whether a positive flagged feature at `f0` is just a positive
high-pass wiggle of a NEGATIVE fold ghost (which must not get fold images
of its own).  True only if (a) a channel within `reach` (+k/2) channels is
<= -`neg_nsigma` in `z_wide` (wide-baseline significance) AND (b) one throw
away there is a parent `ratio` times stronger or already masked (NaN in
the input).  Used by `session_carrier_mask` before propagating fold images.
Gotcha: ANY NaN near f0 +- throw counts as a masked parent.

#### session_carrier_mask(freq_hz, spec_by_pol, protect, nsigma=6.0, nsigma_protect=4.0, asym_nsigma=4.0, hp_size=41, grow=1, edge_frac=0.06, throw_hz=None, partner_idx=None, nsigma_partner=6.0, veto_nsigma=3.0, kernels=(1, 2), cluster_gap=12, cluster_min=4, ghost_ratio=1.0)
Stage 4 (and the detector of stage 5).  On session-average spectra per pol
(topocentric Hz axis, K), with matched filters of `kernels` channels:
outside `protect` anything beyond `nsigma` is flagged; inside, a two-line
IF uses the partner-line veto (flag beyond `nsigma_partner` unless the
partner shows >= `veto_nsigma`), a single-line IF flags only pol-asymmetric
features (asym > `asym_nsigma`).  Flags are grown by `grow`, dense combs
filled, and positive flagged features (not ghost wiggles) get their fold
images at +-`throw_hz` masked.  Returns `({plnum: bool [nchan]},
candidates DataFrame [freq_hz, plnum, nchan, z, asym, in_protect,
partner_z, flagged])`.  Called by `_reduce_staged` (params
`staged_params["stage4"]`, masks OR-ed over pols) and by
`stage5_epoch_carriers` on stacks.  Gotchas: candidates appear once per
kernel; the ghost test only runs when 1 is in `kernels` (review A-R4); one
pol only -> in-window features are never flagged in a single-line IF.

#### recurring_topocentric_carriers(candidates, tol_hz=4e3, min_sessions=3, min_vframe_span_kms=5.0, frame_ratio=0.3, halfwidth_pad_hz=2e3)
Clusters candidate rows (session, freq_hz topocentric, lsr_ratio) by
topocentric frequency and promotes a cluster to a carrier when it spans
>= `min_sessions` sessions, a frame-shift span >= `min_vframe_span_kms`,
and is tighter in topo than `frame_ratio` x its LSR spread.  Returns
`(entries (center_hz, halfwidth_hz, frozenset sessions), cluster table)` in
`rfi_topo_hz` format, suitable for `calibrate.apply_recurring_carriers`.
Gotchas: no caller in the package; a column-less empty DataFrame raises.

#### epoch_groups(vshift_by_session, tol_kms=1.0)
Greedy grouping of sessions by topocentric-to-LSR shift [km/s]: each group
spans at most 2*`tol_kms` from its lowest member.  Returns a list of lists
of session names in shift order.  Used by `stage5_epoch_carriers`.
Gotcha (review A-R2): NaN shifts are not handled and can merge epochs.

#### topocentric_stack(ref_hz, axes_hz, spectra, hp_size=41, edge_frac=0.06)
Stage-5 detector stack: each member spectrum is high-passed on its own axis,
weighted 1/sigma^2, interpolated onto `ref_hz`, and the weighted mean is
rescaled by sqrt(weight / median weight) so every channel has the same
noise (partially covered channels beside masks would otherwise look like
strong features).  Returns [nref], NaN where no member covers.  Never a
data product.  Used by `stage5_epoch_carriers`.

#### global_carrier_catalogue(candidates, df_hz, tol_hz=1.5e3, min_sessions=2, halfwidth_chan=1.0)
Builds the stage-6 catalogue from flagged stage-4 rows (one session each)
and stage-5 rows (`stage5=True`, a session group each): clusters within
`tol_hz`, keeps clusters from a stage-5 stack or from >= `min_sessions`
distinct sessions, and returns one +-`halfwidth_chan`-channel entry per
distinct member frequency (snapped to a quarter-channel grid), plus the
cluster table.  Entries carry no session restriction; each session re-tests
them with `carrier_waterfall_flags`.  Called by
`calibrate.build_global_catalogue`.  Gotcha: a column-less empty DataFrame
raises.

### ohreduce/combine.py

This module combines the stage-1 session pickles of one position into
one spectrum per polarization, and the per-pol spectra into Stokes I,
for one IF window. It sits between calibrate (which writes the cache)
and products.save_prebaseline. Averaging goes through
dysh_compat.frame_aware_average, so each session is aligned on its own
LSRK axis.

#### POINTING_TOL_ARCMIN = 3.0
The maximum offset (arcmin) between a payload's pointing (CRVAL2/CRVAL3)
and the position's consensus pointing. Payloads beyond it are dropped.

#### load_cache(cfg, name, ifnums, plnum)
Loads `cfg.cache_dir/s*_{name}_if{N}_pl{plnum}.pkl` for N in `ifnums`,
sorted by file name. If more than 2 payloads load, it drops (and prints)
any more than POINTING_TOL_ARCMIN from the reference pointing: the payload
pointing with the most payloads within tolerance (RA wrapped at 0/360
deg; a tie keeps the earliest session's group and prints the conflict).
It returns a list of payload dicts (spec, session, source, name, ifnum,
plnum, exposure [s], tsys [K], n_int, n_flagged). Called by
combine_position. Gotchas:
- The check is skipped for 1-2 payloads.
- The glob is not anchored, so names containing "_" or glob characters
  can collide.

#### combine_position(cfg, name, window, plnums=(0, 1), verbose=True)
For each pol, averages all payloads of the window's IFs, with weights
EXPOSURE/TSYS^2. Exposure is the sum over sessions of each session's mean
payload exposure (the IFs of a window run simultaneously, so duplicate
1666 IFs count once, and a missing payload does not lower it). Stokes I is the same
weighted average of the per-pol spectra. nan_policy is "any" when
cfg.staged_flagging is set, else "skip". It returns
dict(per_pol={plnum: Spectrum}, stokes_i, exposure={plnum: s},
qa=[rows], window, name). This schema is frozen. QA rows contain name,
window, plnum, pol, n_session_spectra (the payload count), exposure_s,
n_int and n_flagged. It raises RuntimeError if nothing is cached. Called
by run scripts and the regression test. Gotchas:
- With one pol cached, "II" is that pol.

### ohreduce/dysh_compat.py

This module holds the workarounds for dysh 1.0.1's Spectrum.average(),
which rebuilds the output axis from topocentric meta (discarding
set_frame) and aligns inputs topocentrically. It is the only module
allowed to touch dysh private attributes. combine uses
frame_aware_average; checked_average is the older wrapper and is still
exported from ohreduce/__init__.py. See docs/dysh_average_frame_bug.pdf.

#### DYSH_TESTED, AXIS_TOL_HZ, _version_warned
DYSH_TESTED is the tuple of dysh versions checked ("1.0.1",).
AXIS_TOL_HZ (1 Hz) is checked_average's mid-channel tolerance.
_version_warned is the once-per-process warning latch.

#### _warn_untested_version()
Warns once if the installed dysh version is not in DYSH_TESTED. It is
silent when dysh is not importable, and only ImportError is caught.

#### with_restfreq(spec, restfreq_hz)
Returns a deep copy (dysh `_copy`) of spec with its rest frequency set to
restfreq_hz [Hz] via dysh's `rest_value` setter (axis doppler_rest and
meta RESTFREQ/RESTFRQ). Flux, mask and frequency axis are unchanged and
spec is not modified; its radio velocities equal
baseline.velocity_kms(spec, restfreq_hz). Used by save_prebaseline,
because the SDFITS RESTFREQ is the IF tuning frequency, not a line.

#### restore_lsrk_axis(avg, ref_spec)
Sets avg._spectral_axis and avg._observer from ref_spec, in place, and
returns avg. It is only exact when avg's flux is on ref_spec's grid.

#### frame_aware_average(specs, weights="tsys", nan_policy="skip")
Linearly interpolates each input's flux from ITS OWN stored
(frame-converted) axis onto specs[0]'s axis (NaN outside its range),
then forms a weighted mean with scalar weights EXPOSURE/TSYS^2 (or 1.0
when weights != "tsys" or TSYS/EXPOSURE are missing). NaNs carry zero
weight ("skip"), or with "any" a NaN in any input makes the output
channel NaN. dysh's average() is still called for the meta (summed
EXPOSURE, weighted TSYS and pointing, CRVAL4); its axis is then restored
and `_data` replaced. It returns a new Spectrum, or specs[0] itself for
one input. The mask (NaN of the result) and the per-channel weights (sum
of the inputs' own dysh weights, in the true frame) are recomputed too.
Gotcha: the fallback weight of 1.0 is off scale.
- Interpolation lowers and correlates the noise of the shifted inputs.

#### checked_average(specs, weights="tsys", align=True)
Calls dysh's specs[0].average(specs[1:]) and restores specs[0]'s axis
only if the mid-channel frequency differs by more than AXIS_TOL_HZ (so a
fixed dysh is left alone). The flux is still dysh's topocentrically
aligned flux. It returns specs[0] for a single input and raises
ValueError for none. It is no longer used by combine (it was replaced in
d599c1f).

### ohreduce/baseline.py

This module removes the baseline and builds the final spectrum from a
combined, pre-baseline spectrum. It fits a two-pass robust polynomial
(optionally ridge-regularised) outside the protected science window, flags
RFI channels, and Gaussian-smooths the result to 1 km/s channels. It also
holds the stage-2 per-channel mask that is written into the prebaseline
CSVs, plus the low-level helpers (mad_sigma, velocity_kms,
window_channel_index) that calibrate, staged_flagging and fourier import.
The design rule throughout is that the window `cfg.protect_kms` is never
fitted and never positively clipped, so a broad, weak OH line survives.

#### mad_sigma(x, axis=None)
Returns the Gaussian-equivalent sigma, 1.4826 * MAD, ignoring NaNs. With
`axis=None` it returns a scalar; otherwise it returns an array with that
axis removed. Called by nearly every flagger in the package (baseline,
calibrate, staged_flagging, fourier). Gotcha: an all-NaN input returns NaN
with a RuntimeWarning.

#### velocity_kms(spec, restfreq_hz)
Returns the radio-convention velocity (km/s) of each channel of a dysh
Spectrum for a line at `restfreq_hz` (Hz), in the frame the spectral axis
is in (LSRK after set_frame / restore_lsrk_axis). The output is in channel
order, which is usually descending velocity. Called by
stage2_channel_mask, save_prebaseline and calibrate. Gotcha: the explicit
doppler_radio equivalency wins over the axis's own doppler convention,
but a bare specutils SpectralAxis with no doppler convention raises.

#### protect_mask(vel, protect_kms)
Boolean mask of channels with lo <= vel <= hi (both edges inclusive).
`protect_kms` is one `(lo, hi)` or a list of them (their union, e.g.
`cfg.protect_ranges(window)` of an RRL window). Every protect-aware
function below goes through it.

#### window_channel_index(vel, protect_kms)
Returns the int indices of `protect_mask(vel, protect_kms)` (one range
or a list). Works with any axis order and may return an empty array.
Used for protect masks in stage2_channel_mask and calibrate.

#### ridge_polyfit(x, y, order, lam)
Fits a polynomial by least squares with an L2 penalty `lam * len(x)` on
the non-constant coefficients, and returns the coefficients in INCREASING
power order (the numpy.polynomial convention, not np.polyfit's). `x` must
already be normalised to about [-1, 1]. With lam = 0 it is ordinary least
squares. Called by robust_baseline.

#### _polyval_inc(coef, x)
Evaluates increasing-order coefficients at x. Private helper of
robust_baseline. x must be normalised exactly as it was for the fit.

#### robust_baseline(v, y, order, protect_kms, fit_range, exclude=None, l2_lambda=0.0)
Runs up to 5 iterations of 4-sigma-clipped polynomial fits over finite
channels inside `fit_range` (km/s), outside `protect_kms`, and not
`exclude`d. It returns the baseline (K) evaluated on EVERY channel of
`v`, so inside the window the baseline is an interpolation across the
gap. Called twice by finalize, and by diagnostics via finalize.
Gotchas:
- If fewer than order+5 channels are usable, it silently returns an
  all-zero baseline.
- Clipping is symmetric about the residual median.
- Keep the order low (3). A high order, especially without the ridge
  penalty, can eat or overshoot a broad line.

#### flag_rfi_velocity(v, ysub, protect_kms, rms=None, nsigma=6.0, sigma_neg=4.5, nsigma_deriv=6.0, grow=3, grow_neg=8, noise_win=15, guard_win=69, guard_nsigma=4.0, flag_neg_in_protect=False)
Flags RFI channels on a baseline-subtracted spectrum. Positive outliers
(above nsigma times the high-pass noise) and derivative jumps are flagged
only where a 69-channel running median shows no broad emission. Deep
negatives (below -sigma_neg times rms, i.e. fsw ghosts) are flagged
regardless of emission. Flags are grown by `grow`/`grow_neg` channels,
and nothing inside the protect window is flagged unless
`flag_neg_in_protect` is set, in which case negatives are flagged there.
It returns a bool mask. Called twice by finalize, which passes
`cfg.flag_neg_in_protect`.

#### smooth_decimate(v, y, target_kms=1.0)
Applies NaN-aware (normalised-convolution) Gaussian smoothing to a FWHM
of target_kms, then linearly resamples onto a uniform ascending grid
with target_kms spacing. Output channels with less than 30% kernel weight
are NaN. It returns (grid_kms, y_K). Called by finalize. Gotchas:
- The axis is assumed uniform (spacing = median diff).
- The last grid point can lie up to 0.5*target_kms past the data, where
  the value is clamped to the edge.
- An isolated NaN channel gets filled by the smoothing, while a gap wider
  than about the FWHM stays NaN.

#### local_rebaseline(v, y, center_kms, halfwin=40.0, order=4, mask_halfwidth=None, nsigma=3.0, niter=3)
Applies an optional secondary baseline. It fits an nsigma-clipped
polynomial over |v - center| <= halfwin, excluding a core of
mask_halfwidth (default clip(halfwin/4, 5, 20) km/s), and subtracts it
inside the window only. NaNs stay NaN, the input is not modified, and if
too few channels are usable the call is a no-op. Not called by the
pipeline itself; it is meant for analysis scripts. Gotcha: it does not
know about protect_kms, so a line broader than the core mask is partly
absorbed.

#### offline_rms(v, y, protect_kms)
Returns the MAD-based rms (K) of finite channels outside the protect
window. With fewer than 5 such channels it falls back to all finite
channels. Called by finalize, for the native and 1 km/s rms values in
the QA table.

#### finalize(cfg, v, y, order=None, target_kms=1.0, l2_lambda=0.0, extra_exclude=None, protect_kms=None, fit_kms=None)
Runs the full post-processing of one pre-baseline spectrum (protected
range(s): `protect_kms` if given, else `cfg.protect_kms`;
postbaseline_all passes `cfg.protect_ranges(window, line)`):
1. Sort by velocity and crop to cfg.analysis_kms.
2. Pass 1: baseline, then flag.
3. Pass 2: refit without the pass-1 flags (and without
   `extra_exclude`), then flag again.
4. NaN the flagged channels.
5. Smooth to target_kms.

It returns a dict with these keys:
- `v`, `ysub`, `yclean`, `baseline`, `mask`: native-resolution arrays,
  ascending and cropped, so NOT aligned with the input.
- `rms_native`, `rms1`: K.
- `v1`, `y1`: the smoothed product.
- `n_flagged`: number of flagged channels.

`extra_exclude` is a bool mask aligned to the INPUT arrays. Called by
products.postbaseline_all and diagnostics.

`fit_kms` (vlo, vhi), default None, is a whole-band fit span (e.g.
`cfg.fit_band_kms`): step 1 crops to it instead, the fit and both
flagging passes run on it, and everything is cropped to analysis_kms only
at the end (rms measured there). It must contain analysis_kms
(ValueError). Trial on AGBT19A_484 (2026-12-09, 36 Stokes I spectra,
ghosts protected, edges trimmed): one polynomial across the 1666/1720
bands never beat the current fit over analysis_kms (rms 2.98-3.2 mK at
orders 7-12 against 2.87-2.97 mK), and the line integrals moved by
0.05-0.25 K km/s with the order; across the 1612 band (Iridium) it fails.

#### stage2_channel_mask(cfg, spec, line_restfreqs, baseline_size=151, nsigma=6.0, nsigma_deriv=6.0, grow=2, sigma_neg=4.5, grow_neg=8, line_protect=None)
(`line_protect`: optional one `(lo, hi)` per line, each in its own frame;
None = `cfg.protect_kms` for every line.)
Masks narrow RFI on a combined pre-baseline dysh Spectrum, using
residuals from a 151-channel running median. It flags amplitude
outliers, deep negatives and derivative jumps, then grows them. Channels
inside cfg.protect_kms for ANY of `line_restfreqs` (Hz) are protected
from EVERY flag, negatives included. It ignores cfg.flag_neg_in_protect
(the old docstring wrongly said negatives are flagged everywhere). It
returns (y_masked, mask, protected) in channel order. Called by
save_prebaseline. The result is informative only, unless
postbaseline_all(use_csv_mask=True) is used.

### ohreduce/rrl.py

Radio recombination line rest frequencies (Rydberg formula, reduced mass
of the ion core = atomic mass minus one electron; matches the Lilley &
Palmer 1968 H(n)alpha tables to < 1 kHz).

- `rrl_freq(n, element="C", dn=1)`: rest frequency [Hz] of (n+dn) -> n for
  "H", "He" or "C".
- `line_key(n, element, dn)`: "C156a"-style key (a/b/g/d = dn 1..4).
- `rrl_restfreqs(ns, elements=("H", "He", "C"), dn=1)`: `{key: Hz}` for
  `ProjectConfig.restfreqs`.
- `velocity_offset_kms(element, ref="C")`: where the same gas appears on
  `ref`'s radio-velocity axis (He +27.4, H +149.5 km/s on the C axis).

### ohreduce/stack.py

RRL stacking over n (see "RRL windows").

- `rrl_lines(cfg, element="C", greek="a")`: that element's line keys in
  `cfg.windows`, sorted by n ("H" does not match "He").
- `stack_rrl(cfg, name, element="C", pol="II", dv_kms=1.0, v_range=None, lines=None, exclude=(), save=True)`:
  bins each native post-baseline product onto one grid (`v_range`, default
  `cfg.analysis_kms`; a bin needs >= 50% finite channels), weights 1/rms^2
  (off-line rms outside `cfg.protect_ranges`), renormalised per channel.
  Returns `v, y, n_lines, rms, rms_expected, n_eff, protect, lines, table`;
  writes `rrl_stack/{name}_{element}RRL_stack_{pol}.csv` and `_summary.csv`.
- `line_integral(v, y, w_kms, protect)`: W [K km/s] and its empirical error
  (MAD scatter of same-width windows off the protected ranges).
- `jackknife_n(cfg, name, w_kms, ...)`: z of each line vs the stack of the
  other active lines, iterative removal of the worst |z| > nsigma (3.5);
  writes `rrl_stack/{name}_{element}RRL_jackknife_n_{pol}.csv`.
- `jackknife_halves(cfg_a, cfg_b, name, w_kms, ...)`: z of the two stacks'
  W, the (A - B)/2 spectrum and its rms.

### ohreduce/artifacts.py

This module provides an auditable catalogue of known instrumental
artifacts that sit inside the protected window, where the reducer
deliberately never flags. Analysis code uses it to exclude those
position x line pairs, or to substitute a spectrum from an independent
reduction. It runs downstream of the products and does not touch the
reduction.

CSV schema: position, line, v_kms_peak, v_kms_lo, v_kms_hi, reason,
source_document (velocities in LSRK km/s).

#### COLUMNS
The required column list, in output order.

#### load_known_artifacts(path)
Reads the CSV and validates it: all columns must be present, and reason
and source_document must be non-blank. A row with v_kms_lo >= v_kms_hi
raises ValueError. It returns the DataFrame restricted to COLUMNS.
Gotchas:
- A NaN velocity bound is not rejected.
- Positions and lines are type-inferred by pandas, so "34.50" becomes the
  float 34.5.

#### artifact_pairs(df)
Returns the set of (str position, str line) pairs in the catalogue.

#### in_artifact_window(df, position, line, v)
Returns a bool mask over the velocities `v` (km/s) that is True inside
any catalogued [v_kms_lo, v_kms_hi] for the pair (inclusive). An
uncatalogued pair gives all False.

#### resolve_spectrum(position, line, primary, fallback, df)
Chooses which spectrum to use for a pair; `primary` and `fallback` are
(v, y) tuples or None. It returns (v, y, source), where source is:
- "fallback" for a catalogued pair with a fallback;
- "primary_no_fallback" for a catalogued pair without one;
- "primary" for a clean pair;
- "missing" when the needed spectrum is None.

An uncatalogued pair never uses the fallback.

### ohreduce/products.py

This module writes and reads the on-disk products. save_prebaseline
writes the combined spectra (FITS + CSV with the stage-2 mask).
postbaseline_all baselines every prebaseline CSV into native and
1 km/s products plus a QA table. read_post is the single reader that
every analysis module uses.

Product schema (under cfg.reduced_dir; pol = cfg.pol_name value, e.g.
XX/YY, or II):

    prebaseline/{name}_{line}_{pol}.fits    dysh Spectrum (tabular FITS)
    prebaseline/{name}_{line}_{pol}.csv
        velocity_kms     LSRK radio velocity for `line`, channel order
        Ta_K             combined Ta, not baselined [K]
        freq_Hz          LSRK frequency [Hz]
        Ta_K_rfi_masked  Ta_K with stage-2 flags set to NaN [K]
        rfi_mask         stage-2 flag, 0/1 (informative)
        protected        1 inside protect_kms of any line of the window
    postbaseline/{name}_{line}_{pol}.csv    ascending, cropped to analysis_kms
        velocity_kms, Ta_K_basesub [K], Ta_K_clean [K, flags NaN],
        baseline_K [K], rfi_mask (0/1)
    postbaseline/{name}_{line}_{pol}_1kms.csv
        velocity_kms, Ta_K_clean        (1 km/s FWHM, 1 km/s grid)
    postbaseline/postbaseline_qa.csv
        name, line, pol, rms_native_mK, rms_1kms_mK, n_rfi_chan

#### save_prebaseline(cfg, result, protect_kms=None)
Writes one FITS + CSV per (line in the window) x (each pol, plus II) of
a combine_position result. After averaging and before any baseline, each
product is re-labelled with its line's rest frequency through
dysh_compat.with_restfreq (dysh `rest_value`), so the FITS RESTFREQ and
any dysh velocity axis are the line's, not the IF tuning value in the
SDFITS. For a two-line window (1665/1667), the same spectrum is written
once per line, with that line's RESTFREQ and CSV velocity column. (Before
2026-12-09 the FITS kept the SDFITS RESTFREQ; the CSVs were already on
the line's axis and are unchanged.) `protect_kms` overrides cfg.protect_kms for the stage-2 mask
only, through a dataclasses.replace copy of cfg. It returns the base
names written. Gotcha: a FITS write failure is printed and swallowed,
and the name is still returned.

#### postbaseline_all(cfg, l2_lambda=0.0, verbose=True, use_csv_mask=False)
For every line declared in cfg.windows, globs `pre_dir/*_{line}_*.csv`,
runs baseline.finalize on (velocity_kms, Ta_K), and writes the
postbaseline products and the QA table. A window with `"fit_band"` fits
over `cfg.fit_band_kms(window, line, freq_Hz)` (the CSV must have
freq_Hz, else ValueError), and `"baseline_order"` sets that window's
order. `use_csv_mask=True` passes the
CSV rfi_mask column as finalize's extra_exclude. It returns None.
Gotchas:
- The name/line/pol split uses rsplit("_", 2), so line and pol must not
  contain "_".
- The verbose line says "~1.1 km/s", but the grid is target_kms
  (1.0 km/s).

#### read_post(cfg, name, line, pol="II", kms1=True)
Returns (velocity_kms, Ta_K) from the postbaseline CSV: the `_1kms`
product by default, or the native one with kms1=False. It reads
Ta_K_clean, falling back to Ta_K_basesub for old products. Called by
analysis.columns, decompose, ratios, scaleheight and
terminal.

### ohreduce/fourier.py

Delay-space (Fourier) diagnostic and filter for the ~1.4 MHz multipath
ripple in the GBT L-band bandpass. It runs on the PRE-baseline, full-band
1666-window spectrum (after calibration and averaging, before the
velocity-domain baseline), checks whether a periodic ripple survived the
long averages and, if so, removes only those sinusoids using line-free
channels, so the protected OH window cannot be absorbed. Delays are in us
and frequencies in Hz at the API boundary (MHz internally): delay (us) =
1 / ripple period (MHz).

#### _detrend(f, y, mask, order=5)
Robust polynomial fit to the line-free channels (`mask` True), using 4
passes of 4-sigma MAD clipping; returns the residual `y - poly` on every
channel. `f` is normalised to [-1, 1], so its unit does not matter.
Called by `delay_spectrum_arrays`, `harmonic_filter` and `delay_spectrum`.
Gotcha: NaNs inside `mask` propagate to the whole result.

#### delay_spectrum_arrays(f_hz, y, mask, max_delay_us=3.0, n_grid=1200)
Lomb-Scargle periodogram of the detrended line-free residual vs. delay.
Inputs: `f_hz` (nchan,) Hz, `y` (nchan,) K, `mask` (nchan,) bool. Returns
`tau` (n_grid,) in us (0.05..max_delay_us) and `amp` (n_grid,), the
equivalent sinusoid semi-amplitude in K, using A = sqrt(4 P_psd / N).
Masked gaps are handled natively and are not zero-filled. Gotcha: on a
narrow band the order-5 detrend absorbs a few percent of the amplitude (about
5-7% for 8 cycles over 10 MHz).

#### find_ripples(tau, amp, nsigma=5.0)
Threshold = median(amp) + nsigma * MAD-sigma(amp). Each contiguous
above-threshold run becomes one `(tau_us, amp)` tuple at the run's
maximum. Returns `[]` if no run crosses the threshold. Used by `survey`.

#### harmonic_filter(f_hz, y, mask, delays_us, poly_order=5, min_delay_us=0.4)
Removes sinusoids at the given delays. It first removes a robust
polynomial, then least-squares fits a cos/sin pair per delay to the
line-free residual, and subtracts the sinusoid model (only that model) from
`y` everywhere. Delays < `min_delay_us` (periods > 2.5 MHz) are refused
because they are degenerate with the baseline polynomial. Returns
`(y_filtered, model, used_delays)`, all in K. Gotcha: the module docstring
says the fit is "simultaneous with the polynomial", but it is sequential.

#### _load_band(cfg, name, pol="II", line="OH1667")
Reads `cfg.pre_dir/{name}_{line}_{pol}.csv` (`freq_Hz`, `Ta_K`), trims
`EDGE_FRAC` = 6% at each band edge, and builds the line-free mask by
excluding non-finite channels, `cfg.protect_kms` around BOTH 1665 and
1667 (radio-convention velocity), and every line of `line`'s window with
its own range (`cfg.line_protect_kms`; H, He and C of an RRL window).
Returns `(f_hz, y, mask)` on the trimmed axis.

#### delay_spectrum(cfg, name, pol="II", max_delay_us=3.0, n_grid=1200, line="OH1667")
Project wrapper that combines `_load_band` and `delay_spectrum_arrays`.
Returns `(tau_us, amp, resid, mask, f_hz)`. Note that it detrends twice,
with identical results.

#### survey(cfg, positions=None, pol="II", nsigma=5.0, verbose=True, line="OH1667")
Runs the ripple diagnostic for every position and returns one row per
position (line-free rms, amplitude at 0.714 us, floor, and peak list, in
mK). It also writes `reduced_dir/fourier_ripple_survey.csv`
(`fourier_ripple_survey_{line}.csv` for a line other than OH1667).

#### injection_test(cfg, name="148+3", delays_us=(0.714,), amp_k=0.005, fwhm_kms=60.0, v0_kms=-70.0, pol="II", line="OH1667")
Adds a Gaussian (K, km/s relative to `line`) to a real band and filters with
and without it. Returns the recovered fraction of the injected area,
integrated over v0 +/- 2 FWHM (1.0 means the filter ate nothing).

### ohreduce/diagnostics.py

Baseline-order and ridge (L2) regularisation study. It belongs to the
baseline stage: it re-runs `baseline.finalize` on real pre-baseline
spectra with and without an injected broad Gaussian, measures how much of
the line each (order, lambda) preserves, and records how flat the
off-window baseline is.

#### _pre(cfg, name, line="OH1667", pol="II")
Reads a pre-baseline CSV and returns `(velocity_kms, Ta_K)` at native
resolution.

#### _w(v, y, win=W_WIN)
Computes the integrated intensity sum(y) * median(dv) in K km/s inside
`win`, skipping non-finite channels. Returns NaN if the window holds no
data. Gotcha: `v` must be ascending, or the sign flips.

#### baseline_study(cfg, positions=None, orders=ORDERS, lambdas=(0, 1e-3, 1e-2, 1e-1), verbose=True, inj_amp_k=0.005, inj_fwhm=60.0, inj_v0=-70.0, w_win=(-130, -10), line="OH1667", pol="II")
Loops over the grid of positions x orders x lambdas, on the pre-baseline
product of `line`/`pol`, with `cfg.protect_ranges` of that line's window
(another line writes `baseline_order_study_{line}.csv`).
recovery = [W(inj) - W(no inj)] / W_true, where W_true = A sigma sqrt(2 pi)
and sigma = FWHM / 2.3548. `rms_off_mK` comes from the un-injected run.
Writes `reduced_dir/baseline_order_study.csv`. Gotchas: the default W_WIN
holds only 98.1% of the default line, so perfect recovery reads 0.981.
Narrow-line projects must pass all of `inj_*` AND `w_win`. `ORDERS`
(1..8) is public; project drivers import it.

#### plot_baseline_study(df, save_prefix=None)
Two-panel matplotlib figure: recovery (%) and off-window rms (mK) against
order, one curve per lambda. Gotchas: it calls `matplotlib.use("Agg")`
globally, raises KeyError for any lambda outside the four defaults, and
the panel title is hardcoded to the default injection.

### ohreduce/analysis/__init__.py

Package marker for the science-analysis layer, which runs on the
postbaseline products, plus one shared helper.

#### default_off_kms(cfg, pad=(30.0, 25.0))
Returns the emission-free velocity range (km/s) as
`(protect_lo - pad[0], protect_hi + pad[1])`. Callers treat channels
OUTSIDE this range as noise. Used by `terminal` and `scaleheight`. For
AGBT19A_484 the result is (-160, 50).

### ohreduce/analysis/kinematics.py

Flat-rotation-curve kinematics: v_LSR <-> R_gal <-> heliocentric distance,
plus Omega, kappa and Oort A. Defaults are R0 = 8.178 kpc and V0 = 220
km/s (cfg.r0_kpc / cfg.v0_kms override them). Every other analysis module
uses it, and so do several AGBT19A_484 scripts.

#### rgal_of_v(v_kms, l_deg, b_deg, r0=8.178, v0=220.0)
R = R0 V0 s / (V0 s + v), with s = sin l cos b. Returns kpc, or NaN where
no positive R solves it. Valid in all four quadrants.

#### dist_of_rgal(R, l_deg, b_deg, r0=8.178)
d = [R0 cos l + sqrt(R^2 - R0^2 sin^2 l)] / cos b in kpc, using the outer
(far) root. NaN where the sightline cannot reach R (e.g. R < R0 at
90 < l < 270: positive velocities toward the 2nd quadrant); R = R0 gives
d = 0. Gotchas: the exact tangent point returns NaN, and inner-Galaxy
users always get the far distance.

#### v_of_rgal(R_kpc, l_deg, b_deg, r0=8.178, v0=220.0)
Inverse mapping v = V0 sin l cos b (R0/R - 1) in km/s. Valid for every l.

#### omega_of_r(R_kpc, v0=220.0)
Omega = V0 / R in km/s/kpc.

#### kappa_of_r(R_kpc, v0=220.0, dvdr=0.0)
Epicyclic frequency kappa = Omega sqrt(2 + 2 (R/V) dV/dR) in km/s/kpc;
sqrt(2) Omega for the flat default, 2 Omega for solid-body rotation.

#### oort_a(R_kpc, v0=220.0, dvdr=0.0)
A = 0.5 (V/R - dV/dR) in km/s/kpc.

### ohreduce/analysis/columns.py

OH -> H2 column and mass surface density as a function of galactocentric
radius, with optional HI (HI4PI) and CO (FCRAO) comparisons. It works per
channel: each 1 km/s channel is mapped to R_gal (flat curve), its column
is computed, and the columns are summed in R bins. Project-specific I/O
(name -> (l, b), HI/CO loaders, Haslam map path) is injected by the
caller.

#### tc_1666(l, b, haslam_path, beta=-2.7, nu_mhz=1666.0)
Continuum Tc (K) from the nearest pixel of the Haslam 408 MHz HEALPix map:
Tc = (T408 - 2.725)(nu/408)^beta + 2.725. Needs astropy_healpix.

#### channel_table(cfg, name, name_to_galactic, line="OH1667", pol="II", vrange=None, tex=5.0, eta_mb=1.05, haslam_path=None)
Per-channel table within `vrange` (default protect_kms). It computes
dN(OH) = C_line Tex/(Tex - Tc) (eta_mb Ta) dv in cm^-2, with
C_1667 = 2.24e14 (Liszt & Lucas 1996) and C_1665 = 4.032e14 (x 9/5) cm^-2 (K km/s)^-1 (integrated-intensity form;
corrected 2026-11-27 from 2.39e14 / 4.30e14, the tau_0 * FWHM form), then
dN(H2) = dN(OH) / 1e-7, R (kpc) and d (kpc). Gotchas: `eta_mb` is a
MULTIPLIER (1.05 is about 1/0.95). Tc >= Tex makes the correction blow up
or change sign. Second-quadrant channels at v > 0 get R < R0 and d < 0.
This is the ONLY place the package converts Ta to Tmb; the `Ta_K` column
it returns is still Ta (see "Temperature scale" near the top).

#### channel_table_external(cfg, name, loader, name_to_galactic, tracer="HI", vrange=None)
The same table for HI (N = 1.82e18 Tb dv) or CO (N(H2) = 2e20 Tmb dv).
The loader returns `v_lsr_kms` together with `Tb_K` (HI) or `Tmb_K` (CO).
The output is sorted by velocity and has no distance column.

#### binned_profile(tables, ncol, rbins)
Sums `ncol` into R bins (edges in kpc) for each position, and returns one
row per non-empty bin (name, b, R_mid, N_cm2). Channels with NaN or
out-of-range R are dropped.

#### surface_density_summary(cfg, name_to_galactic, rbins=None, line="OH1667", pol="II", hi_loader=None, co_loader=None, haslam_path=None)
Builds the OH-H2 table (always) plus HI and CO tables (when their loaders
are given) and converts them with Sigma_los = N * {1.601e-20 for H2,
0.8005e-20 for HI} Msun/pc^2 (no He) and Sigma_faceon = Sigma_los |sin b|.
Writes `surface_density_vs_Rgal.csv`.

### ohreduce/analysis/ratios.py

OH line ratios as an excitation and optical-depth check. In thin LTE the
1612:1665:1667:1720 intensities are 1:5:9:1, so W67/W65 = 1.8. The module
produces per-position peak ratios and the integrated W67/W65 binned in
R_gal.

#### _smooth(y, w)
Normalised boxcar of width `w` channels. Gotcha: NaNs are zero-filled
first, which biases values near flagged channels toward 0 (D-R7).

#### _off_rms(v, y, win)
1.4826 MAD rms outside (win[0] - 20, win[1] + 25) km/s. Note that this pad
differs from `default_off_kms`.

#### peak_ratios(cfg)
Finds the 1667 peak velocity (5 km/s boxcar, inside protect_kms), then
computes T65/T67 and T20/T67 at that velocity with quadrature errors
(floored at e_line/|T67|). Writes `line_ratios.csv`. Velocity axes must be
ascending for `np.interp`.

#### _binned_w(cfg, line, name_to_galactic)
Computes W = sum T dv per R_gal bin (RBIN_EDGES 8.5..19 kpc, 1.5 kpc
wide), summed over positions, with error sqrt(sum n (rms dv)^2). Returns
(W, eW) in K km/s.

#### ratio_vs_rgal(cfg, name_to_galactic)
Keeps bins where W67 > 3 sigma. If 1665 > 2 sigma it reports the ratio
W67/W65 and its error; otherwise it reports the lower limit W67/(2 e65).
Writes `ratio_vs_Rgal.csv`.

### ohreduce/analysis/terminal.py

The "terminal" (most negative) velocity of OH and HI emission per
sightline, which traces the outer edge of the gas disk in the second
quadrant.

#### boxsmooth(y, width)
NaN-aware boxcar (mean over the finite channels in each window). A width
<= 1 returns the input unchanged. An even width shifts the result by half a
channel.

#### terminal_velocities(cfg, name, hi_loader, oh_line="OH1667", oh_smooth=54, hi_thresh=1.0, oh_nsigma=3.0, vsearch=(-160, -5), off_kms=None)
HI: the minimum v in `vsearch` with Tb > hi_thresh. OH: the minimum v where
the boxcar-smoothed native spectrum exceeds oh_nsigma times the off-window
MAD rms. Returns (v_oh, v_hi) in km/s, or NaN where there is none.
Gotchas: one isolated spike is enough to set the value, and `vsearch` must
change for l > 180.

### ohreduce/analysis/scaleheight.py

OH (and HI) exponential scale height from a latitude slice along one
longitude. Each velocity window maps to one kinematic distance d, and each
position's latitude gives z = d sin b (pc). The module fits
W(z) = W0 exp(-z/h).

#### window_distance(cfg, vlo, vhi, l=108.0, b=3.0)
Returns (d_kpc, R_kpc) at the window's mid-velocity.

#### integrals(cfg, hi_loader, name_to_galactic, vlo, vhi, positions, off_kms=None)
For each position, computes W(1667) (K km/s, native resolution), its error
rms dv sqrt(n), and W(HI). The rms is `mad_sigma` (about the median) over
the off window. Returns a list of dicts.

#### fit_h(z_pc, W, eW)
Weighted curve_fit of W0 exp(-z/h). Returns (h, sigma_h, W0) in pc.

#### run(cfg, hi_loader, name_to_galactic, windows=None, positions=None, l=108.0, b=3.0, off_kms=None)
For each window, returns d, R, z, W, eW, Whi and a monotonic flag. When W
strictly falls with z it adds h, eh and W0, and when the HI fit succeeds
it adds h_hi and eh_hi. Gotchas: monotonicity uses signed z; one position
crashes curve_fit; HI fit failures are silently ignored.

### ohreduce/analysis/decompose.py

Wraps bayes_spec Gaussian decomposition (an optional dependency) for OH and
other tracers. It loads a windowed spectrum and its noise, runs BIC model
selection over 1..N clouds, and returns per-cloud posterior summaries.

#### load_oh(cfg, name, window=None)
Returns (v, t, noise) from the 1 km/s 1667 II product, cropped to
`window` (default protect_kms). Noise is `mad_sigma` over v < lo+15 or
v > hi-10 (NaN channels ignored). Gotcha: that region extends inside the
window edges (D-R1).

#### decompose_spectrum(v, t, noise, prior_line_area, prior_fwhm, prior_velocity, max_n_clouds, ylabel="Ta_K", seed=42, bic_threshold=10.0, sample_kwargs=None, trace_path=None, ordered=False)
Builds `Optimize(GaussModel)` with a constant baseline, selects the number
of clouds with VI (`approx=True`), samples the best model with NUTS, and
returns rows from `component_rows` (plus n_clouds). It returns [] if no
model with clouds is preferred, including the bayes_spec 1.9 KeyError(0)
case. `ordered=True` turns on the ordered-velocity prior. The trace is
saved only if `trace_path` is given.

#### component_rows(trace, n_clouds)
Computes the per-cloud mean and sd of velocity, fwhm and line_area. It
uses the label-corrected `solution_0` group when present and falls back to
`posterior` otherwise.

Nested helper `stat(name_, fn)`: reduces posterior variable `name_` over
the (chain, draw) dims with `fn` (e.g. median or std), giving a per-cloud array.


## Test catalogue


- tests/conftest.py -- `agbt19a484_cfg` fixture: the real AGBT19A_484
  config for the regression tests; skips without the local data tree and
  writes only to `Reduced_ohreduce_check/`.
- tests/test_config.py -- ProjectConfig derived paths, last-line velocity
  reference, construction-time validation, immutability; also provides
  `make_cfg`, the minimal valid config used by other test modules.
- tests/test_flagging.py -- `detect_bad_dumps` on synthetic noise: clean
  waterfall unflagged, single-channel spike and broad transient flagged.
- tests/test_scan_selector.py -- `select_scans`: no-op default, argument
  pass-through, empty result = skip, int coercion.
- tests/test_review_calibrate_config.py (new) -- config edge cases
  (string paths, defaults, protect-window validation, raw_dirs, KeyError,
  unhashable), stage-1 statistics and `_scan_waterfall`, topocentric mask
  edges, `fs_throw_hz` parsing, cache naming, `_sources_scans`,
  `_nan_fill_masked`, `_protect_mask_topo`, `_line_guard`,
  `apply_recurring_carriers`, `build_global_catalogue`, `reduce_session`
  orchestration with fakes, and the stage-1 config fingerprint warnings;
  plus 2 strict xfails documenting review findings B-R2 and B-N1 (B-B1
  and B-B2 are fixed and now pass).


- `tests/test_staged_flagging.py` -- behaviour tests for every stage on
  synthetic data: stage 2 cells vs steady features, stage 3 weights, stage 4
  window/asymmetry/partner rules, fold images and ghost-wiggle suppression
  (plus a regression on captured s19 M31-5 data,
  `tests/data_s19_m31_5_stage4.npz`), recurrence and global catalogue,
  stage 2b/2c, stage 5 stacking, stage 6 bursty vs steady, and the moment
  diagnostic.
- `tests/test_topocentric_rfi.py` -- `calibrate.topocentric_rfi_mask`
  (carrier + fold ghosts, session-restricted entries) and
  `calibrate.fs_throw_hz` (throw from SIG=T/F CRVAL1, None without both).
- `tests/test_review_staged_flagging.py` (new, review) -- unit tests for
  the previously untested helpers (stage-2 residual, moment transforms vs
  scipy, `_dump_column_z`, `_partner_confirms`, `_is_fold_image`,
  `_highpass`/`_cluster_fill` edges, empty/single-pol/band-edge cases) and
  four `xfail(strict=True)` regressions for review findings A-R1-R4
  (A-B1 is fixed; its stage-6 tests now pass).


- tests/test_baseline.py: a broad 60 km/s signal survives the order-3
  OLS baseline; ridge(lam=0) equals OLS; at order 8 the ridge recovers
  closer to the truth than OLS.
- tests/test_local_baseline.py: local_rebaseline removes a local
  offset/slope, keeps line amplitude, leaves channels outside the window
  and NaNs untouched, is a no-op with too few points, and has a sane
  default core mask.
- tests/test_extra_exclude.py: finalize(extra_exclude) masks the
  channels and keeps them out of the fit; an all-False mask changes
  nothing; postbaseline_all handles non-OH lines and use_csv_mask.
- tests/test_flag_neg_in_protect.py: negative ghosts inside the window
  are flagged only with flag_neg_in_protect, positive emission stays
  protected, and finalize threads the cfg flag.
- tests/test_artifacts.py: catalogue schema, provenance and window
  validation, pairs, windows, and resolve_spectrum outcomes.
- tests/test_dysh_compat.py: checked_average repair / leave-alone /
  passthrough / empty; restore_lsrk_axis; frame_aware_average nan_policy
  semantics and validation (fake spectra, no dysh needed).
- tests/test_regression_agbt19a484.py (localdata): rebuilds AGBT19A_484
  pre/postbaseline products from the frozen cache and requires exact
  equality with the reference products; also a stage-1 smoke test.
  It currently FAILS on 108+1_OH1612_II Ta_K.
- tests/test_review_baseline_products.py: review tests covering
  mad_sigma, ridge_polyfit, the protect-window guarantees (baseline and
  flagger), smooth_decimate, offline_rms, finalize end to end,
  stage2_channel_mask, the save_prebaseline/QA schemas, read_post,
  load_cache filtering and pointing, combine exposure, frame_aware_average
  weights and interpolation, and the artifact catalogue edge cases. Two
  strict xfails document review findings C-R3 and C-R8 (C-B1-B4 are fixed
  and now pass).


- tests/test_fourier.py: a synthetic ripple is found at the correct delay,
  it is removed by harmonic_filter, and a protected Gaussian survives the
  filter (>= 98%).
- tests/test_diagnostics_injection.py: baseline_study exposes the
  injection parameters with their legacy defaults, and `_w` honours its
  window.
- tests/test_kinematics.py: v = 0 maps to R0, the Perseus value at l = 108
  is correct, v -> R -> v round-trips, and outer-Galaxy distances are
  positive.
- tests/test_decompose_guard.py: the bayes_spec KeyError(0) case gives []
  (needs bayes_spec).
- tests/test_decompose_solution_group.py: component_rows prefers
  solution_0 and falls back to posterior (needs xarray and arviz).
- tests/test_analysis_offwindow.py: off-window rms regions in
  default_off_kms, terminal, scaleheight and load_oh follow
  cfg.protect_kms.
- tests/test_analysis_smoke.py (localdata): characterisation against the
  real AGBT19A_484 products and reference CSVs. The terminal-velocity
  test is a strict xfail until the -130 km/s edge question is decided.
- tests/test_review_analysis.py (new): hand-computed kinematics, OH column
  density and the Sigma unit chain, the Haslam scaling, LTE ratios on
  synthetic spectra, delay-axis units, scale-height recovery, NaN-aware
  smoothing, and the W_WIN ceiling. It also holds 3 strict-xfail
  regression tests for review findings D-R4, D-R7 and D-R8 (D-B1-B4 and
  D-R1 are fixed and now pass).
- tests/test_noise_estimator.py (new): pins the policy that every noise
  sigma in the package is `baseline.mad_sigma` (a source scan rejects
  np.std / hand-written 1.4826 factors), plus robustness to spikes, NaN
  channels and a baseline offset.
- tests/test_version.py: `ohreduce.__version__` equals `[project].version`
  in pyproject.toml (skips outside a source checkout).


## Changelog

### 1.0.0 (2026-11-24), first stable release

- All 11 bugs from the 2026-10-15 code review fixed, each with a test:
  kinematics in every quadrant (no negative distances, kappa factor 2),
  stage-1 cache pols reduced together and a warning on config drift,
  frame-aware average mask and weights, robust pointing check with RA wrap,
  per-session exposure, monotonic stage-6 steady verdict, no crash on
  short-scan sources, `diagnostics.ORDERS` restored.
- AGBT19A_484 reference products regenerated with frame-aware averaging;
  the regression test passes exactly.
- Real-data validation against GBTIDL on AGBT25A_129
  (`validation/agbt25a129/`).
- Every module docstring opens with a runnable Usage block; README
  rewritten around complete recipes.

### 0.2.0

Staged flagging (stages 1-6, two-pass carrier catalogue), topocentric RFI
masks, frame-aware session averaging, known-artifact catalogue, local
secondary baseline, tutorial notebooks.


## Citation

This work used ohreduce (Busch 2026), https://github.com/mpbusch/ohreduce (placeholder URL).
