ohreduce
========

**Reduction and analysis of GBT frequency-switched OH spectra, built on dysh**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=flat)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat)](pyproject.toml)

`ohreduce` turns raw Green Bank Telescope SDFITS observations of the 18-cm OH
lines (1612, 1665, 1667 and 1720 MHz) into calibrated, RFI-cleaned,
baseline-subtracted spectra, and then into science quantities: kinematic
distances, OH and H2 column densities, line ratios and Gaussian
decompositions. It also handles radio recombination lines observed in the
same way. Every project-specific choice lives in one `ProjectConfig`, so the
same three calls reduce any project.

Installation
------------

```bash
git clone https://github.com/mbusch1/ohreduce.git
cd ohreduce
pip install -e .                  # required packages; optional extras below
```

Requires Python 3.11 or later. `pip` installs the required packages:

| Package | Version | Used for |
|---|---|---|
| [dysh](https://github.com/GreenBankObservatory/dysh) | >=1.0.1, <1.1 | reading and calibrating GBT SDFITS |
| numpy | >=1.24 | arrays |
| scipy | >=1.10 | fitting and interpolation |
| astropy | >=5.3 | units, coordinates, FITS |
| pandas | >=2.0 | tables and CSV products |

Optional extras (`pip install -e ".[bayes,analysis,plot,fast,test]"`):

| Extra | Package | Used for |
|---|---|---|
| `bayes` | bayes_spec >=1.9 | Gaussian decomposition |
| `analysis` | astropy-healpix | continuum temperature from the Haslam map (column densities) |
| `plot` | matplotlib | diagnostic plots |
| `fast` | numba, bottleneck | faster simple RFI cleaning |
| `test` | pytest >=7 | running the tests |

The simple RFI cleaning uses `numba` and `bottleneck` when they are
installed and runs much faster (same flags).

Quick start
-----------

```python
from ohreduce import ProjectConfig, calibrate, combine, products

cfg = ProjectConfig(
    project="AGBTxxA_yyy",                     # raw dirs are AGBTxxA_yyy_NN.raw.vegas
    sdfits_dir="data/sdfits",
    reduced_dir="data/Reduced",                # all products are written here
    windows={"IF0_OH": {"ifnums": [0], "lines": ["OH1665", "OH1667"]}},
    restfreqs={"OH1665": 1.66540184e9, "OH1667": 1.66735903e9},
    protect_kms=(-130.0, 25.0),                # where the lines are (LSRK km/s)
    analysis_kms=(-260.0, 160.0),              # velocity span of the products
    pol_name={0: "YY", 1: "XX"},
    object_to_name=lambda obj: obj.strip(),    # SDFITS OBJECT -> position name
    positions=["SRC1", "SRC2"],
    simple_flagging={},                        # recommended RFI cleaning
)

calibrate.reduce_sessions(cfg, workers=8)      # 1. calibrate and clean every session (8 in parallel)
for window in cfg.windows:                     # 2. average the sessions per position
    for name in cfg.positions:
        products.save_prebaseline(cfg, combine.combine_position(cfg, name, window))
products.postbaseline_all(cfg)                 # 3. fit baselines, write final spectra
```

**Parallel processing:** `workers=8` reduces 8 sessions at once, one
process per session. Each worker needs about 1-2 GB of RAM, so set
`workers` from your memory and CPU count (`workers=1` runs serially; workers
use `fork`, so on Windows use `workers=1`).
Sessions already reduced are skipped, so an interrupted run can simply be
restarted.

The final spectra are in `data/Reduced/postbaseline/`: one file per
position holding every line and polarization, in antenna temperature (K)
against LSRK velocity (km/s), plus `postbaseline_qa.csv` with the rms of each
spectrum. Read them with

```python
v, t = products.read_post(cfg, "SRC1", "OH1667")   # Stokes I, 1 km/s grid
pos = products.load_position(cfg, "SRC1")          # everything for SRC1
```

`ProjectConfig(product_format=...)` picks the file format:

| `product_format` | Files in `postbaseline/` | Use it for |
|---|---|---|
| `"pickle"` (default) | `{name}.pkl` | Python work; fastest. Open only pickles you made yourself: loading one can run code. |
| `"fits"` | `{name}.fits` | Sharing: any astronomy tool reads it; metadata in the headers |
| `"csv"` | `{name}_{line}_{pol}.csv` and `..._1kms.csv` | Spreadsheets and text tools; many small files |

Documentation
-------------

- [docs/QUICKSTART.md](docs/QUICKSTART.md): a flowchart of the stages and
  the commands for each.
- [docs/GUIDE.md](docs/GUIDE.md): the full user guide, covering RFI
  flagging options, radio recombination lines, analysis, diagnostics and a
  reference for every module.
- `help(ohreduce.<module>)` prints a usage example for each module.

Attribution
-----------

If you use `ohreduce` in published work, please cite it as
Busch, M. P. 2026, ohreduce, https://github.com/mbusch1/ohreduce, and cite
the packages it builds on:
[dysh](https://github.com/GreenBankObservatory/dysh) and, for Gaussian
decompositions, bayes_spec
([Wenger 2024, JOSS, 9, 7201](https://doi.org/10.21105/joss.07201)).
[CITATION.cff](CITATION.cff) holds the same citation in machine-readable form.

The running-kurtosis RFI cleaner in `ohreduce/simple.py` is adapted from
Toney Minter's GBTIDL routine `FSKURTOSISFLAG`
([GBT Memo 318](https://library.nrao.edu/public/memos/gbt/GBT_318.pdf));
please cite the memo if you use it.

License
-------

Copyright 2026 Michael Busch. Written with the help of Claude Code.

`ohreduce` is free software made available under the MIT License. For
details see the [LICENSE](LICENSE) file. It depends on
[dysh](https://github.com/GreenBankObservatory/dysh), which is installed
separately and is licensed under the GNU GPL version 3; if you distribute
the two together, the terms of the GPL apply to the combination.
