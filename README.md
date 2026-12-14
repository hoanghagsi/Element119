# Element119 — pre-registered prediction for ⁵⁰Ti + ²⁴⁹Bk → element 119

[![tests](https://img.shields.io/badge/tests-pytest-blue)](#tests)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](LICENSE-DATA)

This repository holds the code, data, stored results and tests behind the pre-registered prediction of the
⁵⁰Ti + ²⁴⁹Bk → ²⁹⁹119\* evaporation-residue cross sections (paper in [`paper/prereg_50Ti249Bk`](paper/prereg_50Ti249Bk)).
The prediction was frozen on **2026-12-13**, before any result of the experiments in progress was published.

> **Frozen prediction.** The two files below are the pre-registered prediction. Their SHA-256 checksums are printed
> in the paper and stored in [`SHA256SUMS`](paper/prereg_50Ti249Bk/SHA256SUMS); `make verify` checks them and
> regenerates both files from the stored posterior samples.
>
> | file | content | SHA-256 |
> |---|---|---|
> | [`prediction_50Ti249Bk_target.csv`](paper/prereg_50Ti249Bk/prediction_50Ti249Bk_target.csv) | σ₂ₙ…σ₅ₙ and their sum, averaged over a 0.5 mg/cm² ²⁴⁹Bk layer | `a186da3f34d59a4a2d84eee0072afa2b5802a57a64f727a3b1485b5bce66256b` |
> | [`prediction_50Ti249Bk_thin.csv`](paper/prereg_50Ti249Bk/prediction_50Ti249Bk_thin.csv) | the same for a thin target | `49f750f4c3dc625c47e799b528adc134236a8b6a27be9ef04292c83004721973` |

## Main results

| quantity | value |
|---|---|
| recommended energy | E\* ≈ 41 MeV (292 MeV ⁵⁰Ti at the target entrance) |
| σ₃ₙ at E\* ≈ 41 MeV | 4.5 fb (68 %: 1.4–12 fb) |
| σ₄ₙ at E\* ≈ 41 MeV | 3 fb (68 %: 0.98–7.9 fb) |
| model maximum of σ₃ₙ | 13 fb (4–35 fb) at E\* = 34 MeV, less reliable (see paper, Sec. V) |
| P(≥ 1 event in 100 days), DGFRS-2, 2 pμA, E\* ≈ 41 MeV | 0.44 (126 days for P = 0.5) |
| expected events at a dose of 10¹⁹ ions, E\* ≈ 41 MeV | 0.08 |
| leave-one-reaction-out test (51 cross sections, 14 reactions) | rms 0.65 in log₁₀σ; 96 % inside the 95 % interval |
| J^π of the chain heads (deformed Woods–Saxon + BCS, refitted proton potential) | ²⁹⁵119: 1/2⁻ (0.999); ²⁹⁶119: 1⁻ (0.44), 3⁻ (0.33) or 0⁻ (0.14); only the parity is robust |
| count-based test, DGFRS-2, 100 beam-days at E\* ≈ 41 MeV | rejected by ≥ 6 events (P(N ≥ 6) = 0.015); a null result cannot reject it |
| data placed with the authors' mass tables (9 of 51 points move by 1.6–3.3 MeV) | σ₃ₙ at E\* ≈ 41 MeV 4.7 fb (1.4–13 fb); test unchanged |
| random effect shared by beam (share 0.25–0.75 of τ², no refit) | P(≥ 1 event in 100 days) 0.47–0.53; test unchanged |

The cross section is written as σ_ER = σ_cap · P_CN · W_sur with coupled-channels capture (CCFULL), statistical
survival probabilities (KEWPIE2, Weisskopf–Ewing and Hauser–Feshbach forms, Gaussian-process emulators) and an
effective fusion probability. All parts are calibrated together with nested sampling (dynesty) on 51 cross sections
from 14 hot-fusion reactions and 13 upper limits, and 40 model variants are combined by Bayesian model averaging.

## Testing the prediction against a measurement

The test uses the observed number of events. Its predictive distribution is the Poisson distribution averaged over
the posterior draws of the target-averaged σ; the prediction fails if P(N ≥ n) < 0.025 or P(N ≤ n) < 0.025:

```bash
python -m shesim.prereg_checks score --events 2 --pmua 2 --days 100 --layer 0.73 --bk-age-start 31
```

Options and details: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#checks-of-the-prediction-and-scoring-of-a-measurement-2-min).

## Quick start

```bash
git clone https://github.com/hoanghagsi/Element119.git Element119 && cd Element119
mamba env create -f environment.yml && mamba activate element119   # or: pip install -e ".[test]"
pip install -e . --no-deps
make unpack      # decompress the stored results and check them against results/MANIFEST.sha256
make test        # 32 tests, about 1.5 min
make verify      # frozen prediction: SHA-256 + regeneration of the paper inputs
```

`make help` lists all targets. Without `make`, run the scripts directly, e.g. `python scripts/unpack_results.py`
and `python -m pytest`.

## Reproducibility tiers

| tier | what is recomputed | needs | time |
|---|---|---|---|
| 1 | paper inputs (`values.tex`, tables, figure, frozen CSVs) from the stored results | this repository | 1 min |
| 2 | posterior predictive of all reactions from the stored posterior samples (`make verify-full`) | this repository | 2 min |
| 3 | physics tables (CCFULL, KEWPIE2), emulators, calibration (dynesty), J^π and its refit | `make external`, a Fortran/C++ tool chain, a cluster | days |

Details, commands and expected outputs are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Repository layout

```
src/shesim/            Python package (calibration, prediction, experiment design, half-lives, J^π)
data/exp_xs/           measured cross sections and limits used in the calibration (she_xs.csv)
data/experiment/       beams and separator parameters
data/external/         SOURCES.tsv: third-party tables and codes (URL + SHA-256), fetched by scripts/fetch_external.py
results/               stored outputs: physics tables, calibration (posteriors, evidences), predictions, J^π
paper/prereg_50Ti249Bk paper source, generated values/tables/figure and the frozen prediction
scripts/               unpack, verify, fetch external inputs, pack results (maintainers)
tests/                 pytest suite
docs/                  reproducibility guide, data dictionary, method notes
```

## Data and licences

- Code: [MIT](LICENSE). Data and results compiled or produced here: [CC BY 4.0](LICENSE-DATA).
- Third-party inputs are **not redistributed**. `scripts/fetch_external.py` downloads AME2020/NUBASE2020, WS4,
  BRUSLIB (HFB-24, HFB-31, BSkG3), the FRDM2012 table source, CCFULL and KEWPIE2 (GPLv3) from their providers and
  checks the recorded SHA-256 ([`data/external/SOURCES.tsv`](data/external/SOURCES.tsv)).
- The measured cross sections in `data/exp_xs/she_xs.csv` are transcribed from the publications listed in its
  `reference` and `doi` columns; cite those publications when you use them.

## Citation

Please cite the paper and this repository (see [`CITATION.cff`](CITATION.cff)):

- Paper (preprint, with the frozen prediction files): H.-H. Nguyen, "Pre-registered prediction of the 50Ti + 249Bk
  excitation function toward element 119", Zenodo (2026), https://doi.org/10.5281/zenodo.25172702
- This repository, release v1.0.0: https://doi.org/10.5281/zenodo.25172608

## Contact

Hong-Ha Nguyen, GSI Helmholtzzentrum für Schwerionenforschung, Darmstadt, Germany. Questions and issues through the
repository issue tracker.

The code, the data compilation and the documentation were prepared with the assistance of Claude Code (Anthropic;
model Claude Opus 5.5) under the direction of the author, who checked the results and is responsible for them
(see the Acknowledgments of the paper).
