# Ground-state spins and parities of the decay-chain members

`shesim.spin_ws` computes ground-state J^π of odd-A and odd-odd nuclei from single-particle levels in an axially
deformed Woods–Saxon potential with BCS pairing. Run: `python -m shesim.spin_ws` (about 2 min; needs the external
tables of `scripts/fetch_external.py`). Outputs: `results/spin/` (see `docs/DATA.md`).

## Method

- **Potential.** Woods–Saxon central, spin–orbit and Coulomb terms with the "universal" parameters of Ćwiok et al.,
  Comput. Phys. Commun. 46, 379 (1987): V₀ = 49.6 MeV, κ = 0.86; neutrons r₀ = 1.347 fm, λ = 35, r₀,so = 1.31 fm;
  protons r₀ = 1.275 fm, λ = 36, r₀,so = 1.32 fm; a = a_so = 0.70 fm. The surface is
  R(θ) = c R₀ [1 + β₂Y₂₀ + β₄Y₄₀ + β₆Y₆₀] with volume conservation; the Woods–Saxon argument is the distance to this
  surface along its normal (first order). The Coulomb potential of a uniformly charged (Z − 1)e drop of the same shape
  is computed by a multipole expansion up to L = 16.
- **Diagonalisation.** Axially deformed harmonic-oscillator basis (cylindrical, N ≤ 16 major shells, ħω₀ = 41 A^{-1/3} MeV,
  deformed frequencies from β₂), separately for each Ω^π block; matrix elements by Gauss quadrature. Levels are labelled
  by their dominant asymptotic component Ω^π[N n_z Λ].
- **Pairing.** BCS with a constant gap Δ = 12/√A MeV. The ground state of an odd-A nucleus is the lowest
  one-quasiparticle state; for an odd-odd nucleus, the lowest proton–neutron two-quasiparticle state with the
  Gallagher–Moszkowski rule (K = Ω_p + Ω_n for parallel intrinsic spins, otherwise |Ω_p − Ω_n|; J = K; K = 0 gives
  "0/1").
- **Shapes.** β₂, β₄, β₆ of WS4 and of FRDM2012. The β₂ of HFB-31 and BSkG3 are derived from quadrupole moments and
  are 20–25 % larger than the shape parameters of a Woods–Saxon surface (0.28–0.30 against 0.23–0.25 for the
  actinides); with them the calculation over-deforms and matches only 13–18 % of the measured odd-A ground states.
  They are therefore not used as shapes; the J^π printed in the HFB-31 and BSkG3 tables are compared instead.
- **Variants.** For each nucleus: 2 shapes × 3 spin–orbit strengths (λ × 0.9, 1.0, 1.1) = 6 calculations.
- **Spherical limit.** The same potential at β = 0, solved on a radial grid; odd-odd J from the Nordheim rules.
- **Checks** (`tests/test_physics_tools.py`): ²⁰⁸Pb neutron levels 3p₁/₂ −7.5, 2g₉/₂ −4.3, 1i₁₃/₂ −9.0 MeV
  (measured −7.37, −3.94, −9.00 MeV); level order and the N = 126, Z = 82 gaps; spin–orbit sign; agreement of the
  basis and radial solutions at β = 0; basis convergence.

## Validation on known nuclei (Z = 92–110, N ≥ 142; NUBASE2020 ground states, systematics excluded)

| class | J^π source | n | exact match | firm assignments only | measured J^π within 0.3 MeV |
|---|---|---|---|---|---|
| odd-A | Woods–Saxon, FRDM2012 shapes | 68 | 54 % | 63 % (38) | 100 % |
| odd-A | Woods–Saxon, WS4 shapes | 68 | 51 % | 50 % (38) | 100 % |
| odd-A | BSkG3 table | 68 | 54 % | 55 % (38) | – |
| odd-A | HFB-31 table | 68 | 44 % | 45 % (38) | – |
| odd-odd | Woods–Saxon, FRDM2012 shapes | 16 | 38 % | 43 % (7) | 94 % |
| odd-odd | Woods–Saxon, WS4 shapes | 16 | 31 % | 43 % (7) | 94 % |
| odd-odd | BSkG3 table | 16 | 19 % | 29 % (7) | – |
| odd-odd | HFB-31 table | 16 | 12 % | 14 % (7) | – |

The Woods–Saxon calculation is as good as the best global table for odd-A nuclei and better for odd-odd nuclei, but
it predicts the exact ground state only about half of the time. Its value lies in the configurations and in the
low-lying alternatives: the measured ground state is almost always among the states within 0.3 MeV.

## Results for the decay chains of ²⁹⁶119 (3n) and ²⁹⁵119 (4n)

Votes: number of the six calculations (2 shapes × 3 spin–orbit strengths) that give each J^π. Configuration and gap
to the first excited state: universal parameters, WS4 / FRDM2012 shapes. Last column: spherical limit.

| chain | nucleus | β₂ (WS4 / FRDM2012) | J^π (votes of 6) | configuration | gap (MeV) | β = 0 |
|---|---|---|---|---|---|---|
| 3n | ²⁹⁶119 | −0.088 / +0.064 | 1⁻ (3), 3⁻ (3) | π1/2⁻[501] ⊗ ν1/2⁺[611] / π1/2⁻[510] ⊗ ν5/2⁺[602] | 0.09 / 0.02 | 0⁻, 1⁻/6⁻ |
| 3n | ²⁹²Ts | +0.073 / +0.075 | 2⁻ (5), 0/1⁻ (1) | π3/2⁻[512] ⊗ ν1/2⁺[611] | 0.06 / 0.03 | 0⁻, 1⁻/6⁻ |
| 3n | ²⁸⁸Mc | +0.065 / +0.064 | 2⁻ (6) | π1/2⁻[550] ⊗ ν5/2⁺[613] | 0.02 / 0.02 | 0⁻, 1⁻/6⁻ |
| 3n | ²⁸⁴Nh | +0.071 / +0.075 | 8⁺ (4), 2⁻ (1), 4⁺ (1) | π13/2⁺[606] ⊗ ν3/2⁺[611] | 0.00 / 0.00 | 0⁻, 3⁺ |
| 3n | ²⁸⁰Rg | +0.130 / +0.130 | 7⁺ (6) | π11/2⁺[615] ⊗ ν3/2⁺[611] | 0.01 / 0.03 | 1⁻/6⁻, 3⁺, 4⁺/9⁺ |
| 3n | ²⁷⁶Mt | +0.185 / +0.198 | 10⁺ (2), 7⁺ (2), 3⁻ (1), 3⁺ (1) | π11/2⁺[615] ⊗ ν9/2⁺[604] / π11/2⁺[615] ⊗ ν3/2⁺[611] | 0.00 / 0.01 | 1⁻/6⁻, 3⁺, 4⁺/9⁺ |
| 3n | ²⁷²Bh | +0.197 / +0.221 | 9⁺ (3), 6⁺ (2), 11⁻ (1) | π5/2⁻[512] ⊗ ν13/2⁻[716] | 0.01 / 0.04 | 1⁻/6⁻, 4⁺/9⁺ |
| 3n | ²⁶⁸Db | +0.212 / +0.232 | 9⁺ (3), 11⁻ (2), 6⁺ (1) | π5/2⁻[512] ⊗ ν13/2⁻[716] | 0.01 / 0.01 | 1⁻/14⁻ |
| 4n | ²⁹⁵119 | +0.073 / +0.075 | 1/2⁻ (6) | π1/2⁻[510] | 0.23 / 0.31 | 5/2⁻ |
| 4n | ²⁹¹Ts | +0.073 / +0.075 | 3/2⁻ (5), 1/2⁻ (1) | π3/2⁻[512] | 0.10 / 0.03 | 5/2⁻ |
| 4n | ²⁸⁷Mc | −0.102 / +0.064 | 5/2⁻ (3), 1/2⁻ (3) | π5/2⁻[503] / π1/2⁻[550] | 0.15 / 0.17 | 5/2⁻ |
| 4n | ²⁸³Nh | +0.072 / +0.075 | 1/2⁻ (5), 13/2⁺ (1) | π1/2⁻[550] | 0.01 / 0.02 | 13/2⁺, 7/2⁻ |
| 4n | ²⁷⁹Rg | +0.134 / +0.164 | 11/2⁺ (3), 9/2⁻ (2), 1/2⁻ (1) | π11/2⁺[615] / π9/2⁻[505] | 0.05 / 0.03 | 13/2⁺, 7/2⁻ |
| 4n | ²⁷⁵Mt | +0.199 / +0.209 | 11/2⁺ (6) | π11/2⁺[615] | 0.23 / 0.29 | 13/2⁺, 7/2⁻ |
| 4n | ²⁷¹Bh | +0.210 / +0.221 | 5/2⁻ (6) | π5/2⁻[512] | 0.10 / 0.11 | 13/2⁺, 7/2⁻ |
| 4n | ²⁶⁷Db | +0.217 / +0.232 | 5/2⁻ (3), 9/2⁺ (2), 1/2⁻ (1) | π5/2⁻[512] | 0.00 / 0.01 | 13/2⁺ |

Reading of the table:

- ²⁹⁵119 (4n) is the most robust case: 1/2⁻ (π1/2⁻[510]) in all six calculations with a gap of 0.23–0.31 MeV. In the
  spherical limit the odd proton is in 2f₅/₂ (5/2⁻).
- ²⁹⁶119 (3n) is undecided between 1⁻ and 3⁻; the two shape sources give opposite signs of β₂ and the first excited
  state lies within 0.1 MeV. Only the negative parity is common to all variants.
- The heads of both chains are nearly spherical in these models (|β₂| ≤ 0.09); deformation grows along the chains to
  β₂ ≈ 0.2 at Bh and Db.
- Most odd-odd members have gaps below 0.05 MeV, so their J^π are model statements, not predictions.

## Refitted proton potential and J^π probabilities (`shesim.spin_fit`)

With the universal parameters, about half of the odd-A ground states are missed. The misses are systematic
near-degeneracies of a few orbitals along whole isotopic chains (e.g. π7/2⁻[514] vs π1/2⁻[521] in Md). Following
Chasman and Ahmad, Phys. Lett. B 392, 255 (1997), `shesim.spin_fit` refits three Woods–Saxon parameters per isospin
to the measured ground states of the odd-A nuclei (Z = 92–110): the spin–orbit scale s (λ → sλ), a radius shift δr
(r₀ and r₀,so) and the diffuseness a (= a_so). A Gaussian prior around the universal values has widths 0.10, 0.05 fm
and 0.05 fm (prior scale k = 1). Each nucleus receives the probability of its measured J^π from a Boltzmann weight
∝ exp(−E_k/T) over its one-quasiparticle states k. T is chosen by cross-validation, so the probabilities are
calibrated out of sample. The WS4 and FRDM2012 shapes are fitted separately and their probabilities averaged.
Odd-odd nuclei are not fitted: they test the refit through the Gallagher–Moszkowski coupling.

Runs: `--prior 0, 0.5, 1` (`results/spin/fit_prior*`), and `--shape-fit` with a β₂ scale and a β₄ shift as extra
parameters (`fit_shapefit_p`, `fit_shapefit_n`, diagnostic). Chosen model: refitted protons (k = 1) and universal
neutrons. The neutron refit and the shape parameters do not improve the out-of-sample scores of the odd-N nuclei.
`python -m shesim.spin_fit --summary` writes the scores of the chosen model to `results/spin/fit_summary.json`;
`shesim.prereg` reads this file for the paper.

Fitted proton parameters (universal: s = 1, δr = 0, a = 0.70 fm):

| shapes | s | δr (fm) | a (fm) |
|---|---|---|---|
| WS4 | 1.14 | −0.002 | 0.66 |
| FRDM2012 | 1.08 | +0.002 | 0.64 |

Out-of-sample accuracy (most probable J^π equal to the measured one):

| test | nuclei | universal | chosen model |
|---|---|---|---|
| 5-fold cross-validation, all odd-A | 68 | 50 % | 62 % |
| — odd Z | 32 | 50 % | 75 % |
| — odd N (neutrons not refitted) | 36 | 50 % | 50 % |
| extrapolation: fit Z ≤ 98, test odd Z ≥ 99 | 16 | 56 % | 62 % |
| odd-odd (not fitted; top-1 / top-2) | 16 | 31 % / 56 % | 44 % / 81 % |

- **Calibration.** Out of sample, every prediction made with a probability above 0.9 was right. That is 11 of 11 in
  cross-validation and 5 of 5 in the extrapolation, the same five nuclei, so 11 distinct nuclei in all.
- **Remaining errors.** Most of the remaining misses are near-degeneracies. In the 9 nuclei with a measured
  competing state within 50 keV, the top-1 accuracy is 22 %, against 68 % for the others.

J^π probabilities of the chain heads (chosen model, ensemble of the two shape sets):

| nucleus | J^π (probability) | configuration (WS4 / FRDM2012 shapes) |
|---|---|---|
| ²⁹⁵119 | 1/2⁻ (0.999) | π1/2⁻[510] / π1/2⁻[510] |
| ²⁹⁶119 | 1⁻ (0.44), 3⁻ (0.33), 0⁻ (0.14), 2⁻ (0.07) | π1/2⁻[501] ⊗ ν1/2⁺[611] (1⁻) / π1/2⁻[510] ⊗ ν5/2⁺[602] (3⁻) |

Z = 119 lies 12 units above the heaviest fitted odd-Z nucleus (Z = 107), and the spherical limit gives 5/2⁻ for
²⁹⁵119. The probabilities hold within the model; they do not include the model error of such an extrapolation.
Per-nucleus results: `fit_prior1/chosen_oos.csv`, `chosen_oddodd.csv`, `chosen_chain_states.csv` and
`chosen_chain_probs.csv`.

## Limitations

Not included: the residual proton–neutron interaction beyond the Gallagher–Moszkowski rule, Coriolis mixing and the
decoupling of K = 1/2 bands, octupole and triaxial shapes, and blocking in the BCS gap. The identification of new
chains therefore rests on the known daughters and the decay energies, not on spins.
