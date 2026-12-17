# ohreduce quick start

How a project is meant to use ohreduce, as one picture plus the commands. The full reference is the
[README](../README.md); every module also prints its own usage with `help(ohreduce.<module>)`.

## Flowchart

```mermaid
flowchart TD
    raw[("Raw GBT SDFITS sessions<br/>{project}_NN.raw.vegas")]
    cfg["<b>ProjectConfig</b><br/>one per project (or per position window)<br/>in your repo: reduction/config.py"]

    raw --> s1
    cfg -.-> s1 & s2 & s3

    subgraph S1["Stage 1: calibrate (one call per session, parallel-safe)"]
        s1["calibrate.reduce_sessions(cfg, workers=8)<br/>fold, flag, Tsys-weighted time average"]
        mode{"flagging mode"}
        s1 --> mode
        mode -- "cfg.simple_flagging={}<br/>(standard for new projects)" --> sp["SumThreshold + kurtosis on the raw records,<br/>interpolated in memory;<br/>session kurtosis, comb spans filled"]
        sp --> cache
        sp -. "optional pass 2" .-> scat["simple.build_carrier_catalogue<br/>→ simple_carrier_catalogue.csv<br/>rerun with session_kurtosis catalogue="]
        scat -.-> cache
        mode -- "neither (legacy; existing projects)" --> cache
        mode -- "cfg.staged_flagging=True" --> p1["Pass 1: reduce every session"]
        p1 --> cat["calibrate.stage5_epoch_carriers<br/>calibrate.build_global_catalogue<br/>→ stage6_catalogue.csv"]
        cat --> p2["Pass 2: reduce_session(..., overwrite=True)<br/>with cfg.global_carriers_hz"]
        p2 --> cache
    end

    cache[("cache/<br/>one payload per<br/>(session, position, IF, pol)")]

    subgraph S2["Stage 2: combine (one call per position and window)"]
        s2["combine.combine_position(cfg, name, window)<br/>pointing check → frame-aware average → Stokes I"]
        save["products.save_prebaseline(cfg, result)"]
        s2 --> save
    end
    cache --> s2
    save --> pre[("prebaseline/<br/>{name}_{line}_{pol}.csv / .fits")]

    subgraph S3["Stage 3: baseline"]
        s3["products.postbaseline_all(cfg)<br/>low-order fit OUTSIDE cfg.protect_kms,<br/>RFI flags, 1 km/s smoothing"]
    end
    pre --> s3
    s3 --> post[("postbaseline/<br/>{name}_{line}_{pol}.csv, _1kms.csv,<br/>postbaseline_qa.csv")]

    post --> qa["QA before quoting any W<br/>diagnostics, fourier, artifacts<br/>+ per-session jackknife"]
    qa -- "bad session or setting" --> s1
    qa --> ana

    subgraph AN["Analysis: ohreduce.analysis (reads products.read_post)"]
        ana["columns · ratios · kinematics<br/>terminal · scaleheight · beam"]
        dec["decompose.decompose_spectrum<br/>(bayes_spec, MCMC for final fits)"]
    end
    ana --> sci[["Science tables and figures<br/>(in your project repo)"]]
    dec --> sci

    classDef store fill:#eef3fb,stroke:#2a6fbb,color:#111;
    classDef step fill:#ffffff,stroke:#555,color:#111;
    classDef cfgc fill:#fff4e5,stroke:#d9822b,color:#111;
    class raw,cache,pre,post store;
    class sp cfgc;
    class cfg cfgc;
```

Rules that hold at every step:

- Your project repo keeps only **thin wrappers**: a `config.py` that builds `CFG = ProjectConfig(...)` and short
  scripts that call the stages. Anything reusable goes upstream into ohreduce, with its regression test.
- `cfg.protect_kms` (the science window) is never used in a baseline fit, so a broad, weak line cannot be fitted away.
- Never call dysh `average()` yourself. Use `ohreduce.dysh_compat.checked_average`, because dysh 1.0.1 can silently
  keep a topocentric axis.
- Everything is antenna temperature Ta in K. Velocities are LSRK, radio convention.

## Commands

ohreduce is a library and has no command-line tool of its own. You run it through small scripts in your project,
started with `python -m`. The examples assume the `astro_env` environment:

```bash
P=~/.conda/envs/astro_env/bin/python
```

**Install (editable) and check the version**

```bash
cd ~/ohreduce
$P -m pip install -e ".[test,bayes,analysis,plot]"
$P -c "import ohreduce; print(ohreduce.__version__)"
$P -c "import ohreduce; help(ohreduce.ProjectConfig)"     # every config field
```

**Set up a project wrapper** (copy the pattern from `~/AGBT19A_484_outergalaxy/reduction/`)

```text
myproject/
  reduction/
    __init__.py
    config.py      # CFG = ProjectConfig(project=..., sdfits_dir=..., reduced_dir=..., windows=..., ...)
    run.py         # stage 1 loop, stage 2 loop, stage 3 (README: "Reduce a project: the full recipe")
```

**Run the reduction from the project directory**

```bash
cd ~/myproject
$P -m reduction.run                           # stages 1-3; already-cached sessions are skipped
```

**New project: use the standard (simple) flagging.** Put `simple_flagging={}` in the `ProjectConfig`
(README "Simple flagging (GBTIDL-style): the standard"); a config without it runs the legacy path. Stage 1
for all sessions, 8 in parallel:

```bash
$P -c "from reduction.config import CFG; from ohreduce import calibrate; \
calibrate.reduce_sessions(CFG, workers=8)"
```

**Stage 1 in parallel by hand** (sessions are independent; about 1 min and 1.6 GB per session)

```bash
mkdir -p logs
for w in 0 1 2 3; do
  $P -m reduction.run_stage1 --sessions $($P -c "print(*[i for i in range(1, 27) if i % 4 == $w])") \
      > logs/stage1_w$w.log 2>&1 &
done
wait                                          # then run stages 2 and 3 once
```

**Redo one session** after changing a flagging setting

```bash
$P -c "from reduction.config import CFG; from ohreduce import calibrate; \
calibrate.reduce_session(CFG, CFG.raw_dirs[4], overwrite=True)"
```

**Look at a product**

```bash
$P -c "from reduction.config import CFG; from ohreduce import products; \
v, t = products.read_post(CFG, '108+1', 'OH1667'); print(len(v), 1e3 * t.max(), 'mK')"
```

**RRL windows** (radio recombination lines; README "RRL windows: per-line protect ranges")

An IF tuned to a C(n)alpha line also holds He(n)alpha (+27.4 km/s on the C axis) and H(n)alpha (+149.5 km/s, broad).
Give the RRL IFs their **own** ProjectConfig with its own `reduced_dir`, rest frequencies from `ohreduce.rrl` (not the
SDFITS header), per-line protect ranges, and an `analysis_kms` wide enough for the H line:

```python
# reduction/config.py (AGBT20B_044 example)
from ohreduce import ProjectConfig, rrl
RRL_N = {1: 161, 2: 164, 3: 158, 5: 157, 6: 156}          # ifnum -> n
CFG_RRL = ProjectConfig(
    ...,                                                   # project, sdfits_dir, naming as in CFG
    reduced_dir=BASE / "Reduced_RRL",
    windows={f"IF{i}_C{n}": {"ifnums": [i], "lines": [f"H{n}a", f"He{n}a", f"C{n}a"],   # C last = reference
                             "protect_kms": {f"H{n}a": (-150.0, 40.0)}}               # H lines are broad
             for i, n in RRL_N.items()},
    restfreqs=rrl.rrl_restfreqs(RRL_N.values()),
    protect_kms=(-130.0, 25.0),        # C and He, each in its own frame
    analysis_kms=(-400.0, 400.0),      # H reaches ~+190 km/s on the C axis; FSW fold images sit near -700
)
```

Run stages 1-3 with `CFG_RRL` exactly as for OH. Never use one wide `protect_kms` instead of per-line ranges: wide
protect windows leave a baseline-interpolation "dome" of a few mK. Then stack over n and check the stack:

```bash
$P -c "from reduction.config import CFG_RRL as C; from ohreduce import stack; \
r = stack.stack_rrl(C, '104000+2500', element='C'); print(1e3*r['rms'], 1e3*r['rms_expected'], r['n_eff']); \
print(r['table'])"                             # -> Reduced_RRL/rrl_stack/104000+2500_CRRL_stack_II.csv
$P -c "from reduction.config import CFG_RRL as C; from ohreduce import stack; \
print(stack.jackknife_n(C, '104000+2500', w_kms=(-8, 4)))"     # one IF vs the rest; flag = |z| > 3.5
$P -c "from reduction.config import CFG_RRL as C; from ohreduce import fourier; \
print(fourier.survey(C, line='C156a'))"        # QA tools take line=; also diagnostics.baseline_study
```

`stack.jackknife_halves(cfg_a, cfg_b, name, w_kms)` compares two reductions (e.g. session halves, each with its own
`reduced_dir`). Weights are 1/rms^2 per line; the stack represents the weight-averaged `n_eff` (see the
`ohreduce.stack` docstring before modelling it).

**Tests**

```bash
cd ~/ohreduce
$P -m pytest -q -m "not localdata"            # fast, no data needed
$P -m pytest -q -m localdata                  # regression gate: run before changing anything upstream
```

`reduction.run` and `reduction.run_stage1` stand for your project's own wrapper scripts. AGBT24B_320's versions
are `reduction/run_stage1.py` and `reduction/nofold.py`.
