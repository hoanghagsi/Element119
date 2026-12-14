# Changelog

The frozen prediction files never change; a new prediction would be a new release with new checksums.

## [1.0.0] — 2026-12-13

Initial public release, the pre-registered prediction.

- Frozen posterior-predictive distributions for ⁵⁰Ti + ²⁴⁹Bk (target-averaged and thin-target), calibration
  `pcnprior_v2` (40 models, WE + HF), with SHA-256 checksums.
- Stored results: KEWPIE2 and CCFULL tables, emulator designs, posterior samples of the production and the
  fissility-barrier variants, sensitivity variants (τ scaling, Poisson likelihood, fusion-by-diffusion, leave-one-out),
  half-lives of the decay chains, J^π of the chain members.
- J^π from an axially deformed Woods–Saxon potential with BCS pairing (`shesim.spin_ws`), validated on 68 odd-A and
  16 odd-odd nuclei with Z = 92–110.
- Refitted proton Woods–Saxon potential for the J^π probabilities (`shesim.spin_fit`): out-of-sample accuracy
  50 % → 62 % (odd-A), calibrated probabilities; stored fits in `results/spin/fit_*` and `fit_summary.json`.
- Count-based test of the prediction and checks of its inputs (`shesim.prereg_checks`): predictive distribution of
  the number of events, Q-value propagation, ⁵⁰Ti bias, RIKEN ⁵¹V + ²⁴⁸Cm limit, ²⁴⁹Cf in-growth, accuracy per
  channel; `python -m shesim.prereg_checks score` evaluates a reported experiment.
- Checks of the physics behind the prediction:
  - energy placement of the data with the authors' mass tables (`calibrate --eplace auth`, `combine_xs.auth_dq`;
    variants `pcnprior_v2_eauth` and `pcnprior_v2_xb_eauth`);
  - E\* scales of the experiments (MS96) relative to Q_med;
  - measured quasielastic barrier distributions;
  - beam-level pooling of the random effect (`python -m shesim.prereg_checks beampool`, stored as
    `prereg_beampool.json`);
  - comparison with other 2026 predictions at the same beam energy.
  None of them changes the frozen prediction.
- Test suite (pytest), verification script and external-data fetcher with SHA-256 checks.
