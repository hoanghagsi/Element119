# Reproducing the prediction

All commands run from the repository root with the package importable (`pip install -e .`, or
`export PYTHONPATH=$PWD/src`). Set `MPLBACKEND=Agg` on machines without a display. The production run used
Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.10.9, dynesty 3.2.0 and pycatima 1.982
(`environment.yml`).

## Tier 1 — paper inputs from the stored results (1 min)

```bash
python scripts/unpack_results.py                 # decompress results/**/*.xz, check results/MANIFEST.sha256
python -m shesim.prereg --out build/prereg       # values.tex, tab_*.tex, fig_prediction.*, frozen CSVs
python scripts/verify_prediction.py              # does the same and compares with paper/prereg_50Ti249Bk
```

Expected: every file in `build/prereg` equals the committed one in `paper/prereg_50Ti249Bk`, except the `\Date` line
of `values.tex`. The prediction CSVs are bit-identical and match `SHA256SUMS`.

`shesim.prereg` reads only stored results: the production calibration `results/calib/pcnprior_v2` (evidences,
predictions, posterior samples of the Hauser–Feshbach models for the moment-of-inertia statistic), the sensitivity
variants listed below, `results/screen/reaction_screen.csv`, `results/physics/estar_offset_profile.csv`,
`results/spin` (including `fit_summary.json` of `shesim.spin_fit --summary`) and the checks of the prediction in
`results/calib/pcnprior_v2/prereg_checks*` (see "Checks of the prediction and scoring of a measurement" below).

## Tier 2 — posterior predictive from the stored posterior samples (2 min)

```bash
python scripts/verify_prediction.py --full
# equivalent to
python -m shesim.predict --variant pcnprior_v2 --out build/predict
```

`shesim.predict` draws 4000 parameter sets from the evidence-weighted mixture of the 40 posteriors
(`results/calib/pcnprior_v2/posterior_*.npy`, seed 11), evaluates the emulators trained on the stored KEWPIE2 tables
(`results/physics/kewpie2_wsur_*.csv`) and the CCFULL capture cross sections (`results/physics/ccfull_capture.csv`),
and averages over 20 slices of the target with CATIMA. Expected: `predictions.csv`, `predictions_thin.csv` and
`ranking.csv` equal the stored files byte for byte. The test `tests/test_prediction.py::test_predict_reproduces_production`
does this for ⁵⁰Ti + ²⁴⁹Bk alone in about 20 s.

## Checks of the prediction and scoring of a measurement (2 min)

```bash
python -m shesim.prereg_checks                   # 16 000 posterior draws, fixed seeds; needs `make external`
python -m shesim.prereg_checks score --events 0 --pmua 2 --days 100
python -m shesim.prereg_checks beampool          # beam-level pooling of the random effect (prereg_beampool.json)
```

`shesim.prereg_checks` recomputes, from the stored posterior samples, the numbers of Sec. VI and of the limitations
of the paper: the predictive distribution of the number of events at DGFRS-2 (0.73 mg/cm², 2 pμA, efficiency
uniform in 0.30–0.40, E\* ≈ 41 MeV) for 50–365 beam-days, the outcomes that the count-based test rejects, the
propagation of the Q-value uncertainty of ²⁹⁹119 (needs the mass tables of `make external`), the ⁵⁰Ti bias of the
reaction-level leave-one-out test, the preliminary RIKEN limit for ⁵¹V + ²⁴⁸Cm, the ²⁴⁹Cf grown in from ²⁴⁹Bk and the
leave-one-out accuracy per channel. Expected: `results/calib/pcnprior_v2/prereg_checks.json`,
`prereg_checks_counts.csv` and `prereg_checks_q.csv` equal the stored files (the run is deterministic for a given
library stack). `python -m shesim.spin_fit --summary` (also needs `make external`) reproduces
`results/spin/fit_summary.json` and `fit_prior1/chosen_*.csv` up to differences in the last digits (about 1e-15,
from the linear algebra of the diagonalisation); the numbers in the paper do not change. `prereg_checks beampool`
(no external data needed) reproduces `prereg_beampool.json` up to the last digits (relative 1e-15) as well.

`score` evaluates a reported experiment: the predictive distribution of the number of events N is the Poisson
distribution averaged over the posterior draws of the target-averaged σ. It takes the observed number of events,
the dose (`--dose` in ions, or `--pmua` and `--days`), the layer (`--layer`, mg/cm²), the decay of ²⁴⁹Bk
(`--bk-age-start`: days since separation at the start of the irradiation, or `--bk-frac`), the beam energy before
the backing (`--entry`, or `--estar` for the mid-target E\*), the Ti backing (`--ti`, mg/cm²), the efficiency range
(`--eff lo,hi`) and the beam-energy uncertainty (`--energy-sd`, MeV). It prints P(N ≤ n) and P(N ≥ n) with their
Monte Carlo errors, log P(N = n) and the verdict at the 95 % level (rejected if either tail is below 0.025). It needs
only this repository.

## Tier 3 — from the physics codes (days; a cluster is needed)

### 3.1 External inputs

```bash
python scripts/fetch_external.py        # tables and codes of data/external/SOURCES.tsv, SHA-256 checked
```

Build the two physics codes (a Fortran and a C++11 compiler and GSL are needed):

```bash
(cd tools/ccfull/src && gfortran -O2 -std=legacy -w -o ../build/ccfull ccfull.f)            # mkdir -p tools/ccfull/build first
cp -r tools/kewpie2/src/final_kewpie2 tools/kewpie2/build/
(cd tools/kewpie2/build/final_kewpie2 && mkdir -p Librairies/Objects Executable && \
  make FLAGS="-O3 -std=c++11 -w -I./Librairies/Headers" LIBS="-lm -lgsl -lgslcblas")
```

### 3.2 Physics tables

```bash
python -m shesim.reaction_screen                     # results/screen/reaction_screen.csv (Q, barriers, x_m)
python -m shesim.run_ccfull                          # results/physics/ccfull_capture.csv, ccfull_meta.csv
python -m shesim.run_kewpie2                         # base W_sur table (kewpie2_wsur_base.csv)
python -m shesim.run_kewpie2 --design 48 -j 24       # WE emulator design D.. → kewpie2_wsur_design.csv
python -m shesim.run_kewpie2 --design2 64 -j 24      # wider WE design W..   → kewpie2_wsur_design2.csv
python -m shesim.run_kewpie2 --hf-design 32 --sets WS4+BFWS4 -j 64   # HF design → kewpie2_wsur_hfdesign.csv
```

KEWPIE2 identifies each input line by the last word of its comment; inputs are generated from the original
`input.inp` template, and holes in the barrier tables are filled before the runs (`run_kewpie2.build_tables`).
The Hauser–Feshbach design costs about 40 CPU-minutes per point and energy; run it on a cluster.

### 3.3 Calibration and prediction

The settings of each variant are stored in `results/calib/<variant>/settings.json`.

```bash
# production model average (40 models: 4 trends × 2 capture variants × 4 mass/barrier sets for WE, 8 for HF)
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE,HF --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2 -j 48
python -m shesim.predict --variant pcnprior_v2
python -m shesim.experiment_design --variant pcnprior_v2
python -m shesim.prediction_sheet --variant pcnprior_v2 --alt pcnprior_v2_fbd

# structural alternative: fusion-by-diffusion P_CN
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE+FBD,HF+FBD --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_fbd -j 48
python -m shesim.predict --variant pcnprior_v2_fbd && python -m shesim.experiment_design --variant pcnprior_v2_fbd
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE,WE+FBD --trends bfZN --nlive 150 --name fbd_loo -j 30

# reaction-level leave-one-out test and the 50Ti+242Pu shape test
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE,HF --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_loopost --save-loo-post -j 150
python -m shesim.loo_reaction --variant pcnprior_v2_loopost -j 40
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_xb --xb --save-loo-post -j 120
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_pois3 --poisson 3 --save-loo-post -j 120
python -m shesim.ti_shape pcnprior_v2_loopost pcnprior_v2_xb
python -m shesim.ti_shape pcnprior_v2_pois3
for v in pcnprior_v2_xb pcnprior_v2_pois3; do python -m shesim.predict --variant $v && python -m shesim.experiment_design --variant $v; done

# data on the E* path placed with the authors' Q (MS96 for DGFRS and TASCA) instead of Q_med
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_eauth --eplace auth --save-loo-post -j 120
python -m shesim.calibrate --pcn-prior --loo --emu v2 --evap WE --trends none,pcnZ,bfZ,bfZN --name pcnprior_v2_xb_eauth --xb --eplace auth --save-loo-post -j 120
for v in pcnprior_v2_eauth pcnprior_v2_xb_eauth; do
  python -m shesim.loo_reaction --variant $v -j 40
  python -m shesim.predict --variant $v -n 4000 --thin 50Ti+249Bk,50Ti+249Cf,50Ti+251Cf,50Ti+242Pu,50Ti+244Pu,54Cr+238U
  python -m shesim.experiment_design --variant $v && python -m shesim.ti_shape $v
done
python -m shesim.prereg_checks --variant pcnprior_v2_eauth -n 16000
python -m shesim.prereg_checks beampool --variant pcnprior_v2_eauth -n 16000

# random-effect width scaled by the 95 % range of the reaction-level test (posteriors copied, tau_scale set)
for k in 1.3 1.85; do v=pcnprior_v2_tau${k/./}; mkdir -p results/calib/$v
  cp results/calib/pcnprior_v2/{evidence.csv,posterior_*.npy} results/calib/$v/
  python -c "import json; s=json.load(open('results/calib/pcnprior_v2/settings.json')); s['tau_scale']=$k; json.dump(s, open('results/calib/$v/settings.json','w'), indent=1)"
  python -m shesim.predict --variant $v && python -m shesim.experiment_design --variant $v && python -m shesim.prediction_sheet --variant $v --alt none
done

# 50Ti+242Pu excitation function from the production posteriors
mkdir -p results/calib/pcnprior_v2_pu242
cp results/calib/pcnprior_v2/{evidence.csv,settings.json,posterior_*.npy} results/calib/pcnprior_v2_pu242/
python -m shesim.predict --variant pcnprior_v2_pu242 -n 2000 --reactions 50Ti+242Pu --thin 50Ti+242Pu

# half-lives of the decay chains, J^π, paper inputs
python -m shesim.halflife
python -m shesim.spin_ws
for k in 0 0.5 1; do python -m shesim.spin_fit --workers 64 --folds 5 --maxfev 160 --prior $k; done   # J^π refit
for q in p n; do python -m shesim.spin_fit --workers 64 --folds 5 --maxfev 300 --prior 1 --shape-fit --iso $q --tag shapefit_$q; done
python -m shesim.spin_fit --summary --tag prior1
python -m shesim.prereg_checks
python -m shesim.prereg_checks beampool
python -m shesim.prereg --variant pcnprior_v2 --date 2026-12-13 --out build/prereg   # date of the frozen prediction
```

Nested sampling is stochastic: a new calibration reproduces the posteriors only in distribution. The stored
posterior samples are the ones behind the frozen prediction; Tiers 1–2 reproduce the prediction exactly from them.

## Consistency checks

- `tests/test_prediction.py` — frozen checksums, quantile order, regeneration of the paper inputs, recomputation of
  the ⁵⁰Ti + ²⁴⁹Bk posterior predictive.
- `tests/test_physics_tools.py` — CATIMA energy loss against the stored entrance energies; the Woods–Saxon solver
  on ²⁰⁸Pb (level order, N = 126 and Z = 82 gaps, spin–orbit sign), basis convergence, Gallagher–Moszkowski rule;
  with the external tables, recomputed ground states of ²⁴⁹Cf and ²⁵³Es.
- `tests/test_checks.py` — the count-based test (Poisson mixture: tail probabilities, limits, Monte Carlo errors), the
  macros of the paper from the stored checks and J^π summary, and the scoring of an observed number of events.
- `tests/test_data.py` — schema and physics of the cross-section table (Z, A balance of compound nucleus and
  products, energy ranges, errors), checksums of all stored results, finiteness of the posterior samples.
