# Reproducibility package

**Fast charging of a three-level transmon quantum battery with neural-network and
Fourier-parametrised optimal control**
V. Stamou, E. Paspalakis, D. Koutromanos, D. Stefanatos (University of Patras)

This package contains the code, settings and result files needed to reproduce every
figure and every number of the results in the manuscript: Figs. 3–8, Tables 3–5 and the
quantitative statements of Secs. 4–6 and the abstract. Figs. 1 and 2 are TikZ drawings in
the manuscript source and need no code. Tables 1 and 2 list the inputs; they are reproduced
in [Parameters](#parameters) below.

Section, equation, table and figure numbers refer to the manuscript.

## Contents

```text
README.md               this file
LICENSE                 MIT license
requirements.txt        pinned dependencies (Python 3.11)
requirements-lock-win64.txt  complete environment used for the verification run (Windows x86-64)
run_all.py              runs all experiments and checks the results
scripts/
  bbnn_train.py         BBNN trainings: single protocols and duration sweep    (Exp. 1, 2)
  bbnn_hyper.py         BBNN hyperparameter study                              (Exp. 4)
  slsqp_fourier.py      Fourier parametrisation + SLSQP                        (Exp. 1)
  stirap_reference.py   linear-ramp STIRAP reference, Fig. 3                  (Exp. 3)
  resonant_reference.py resonant constant-amplitude reference pulse           (Exp. 3)
  solver_crosscheck.py  TorchQC vs QuTiP consistency checks                    (Sec. 4)
  exact_ergotropy.py    exact ergotropy of the final BBNN states               (Sec. 5.4)
  make_figures.py       Figs. 4-8 from the optimisation results
  paper_numbers.py      checks every manuscript number against the results
  compare_results.py    compares a re-run with the shipped reference results
reference_results/      the optimisation results reported in the manuscript (.npz)
  bbnn_main/            18 files  T{5,6,13,15,25,30}_{pop|erg}_{none|weak|strong}.npz
  bbnn_hyper/           18 files  Table 5
  slsqp/                 6 files  T{4p5_H3,4p9_H5,5p3_H5}_{none|weak}.npz
```

`results/` and `figures/` are created when the scripts run.

## Installation

Python 3.11 is required; the results were produced with CPython 3.11.8 on Windows 11 (x86-64).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps torchqc==1.3.0
```

| Package | Version | Used for |
|---|---|---|
| PyTorch | 2.3.0 (CPU) | BBNN, automatic differentiation |
| TorchQC | 1.3.0 | differentiable Lindblad solver (BBNN) |
| QuTiP | 5.2.0 | Lindblad solver for SLSQP, STIRAP and resonant pulse |
| SciPy | 1.16.1 | SLSQP optimiser |
| NumPy | 1.26.4 | |
| Matplotlib | 3.10.5 | figures |

Notes:

- **TorchQC needs `--no-deps`.** Its metadata asks for `numpy>=2.0` and `torch>=2.3.1`, but the
  manuscript results were computed with the versions above, which TorchQC 1.3.0 runs with.
  Without `--no-deps`, pip would upgrade NumPy and PyTorch. Because of this, `pip check` reports
  "torchqc 1.3.0 has requirement numpy>=2.0.0 / torch>=2.3.1". This is expected and harmless.
- **Linux:** the default PyPI wheel of torch 2.3.0 is the CUDA build. For the CPU build, run
  `python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu`
  before installing `requirements.txt`. No GPU is used.
- **Exact environment:** `requirements-lock-win64.txt` lists every package of the environment in
  which this package was verified. On Windows it can be installed in one step with
  `python -m pip install --no-deps -r requirements-lock-win64.txt`.

## Quick start

**1. Check the manuscript against the shipped results (about 2 minutes):**

```bash
python run_all.py
```

This runs the reference calculations (STIRAP ramps, resonant pulse, solver cross-check). It then
redraws Figs. 3–8 into `figures/` from the optimisation results in `reference_results/`, and writes
`results/verification_report.md`, which compares 355 numbers with the manuscript.

**2. Reproduce everything from scratch:**

```bash
python run_all.py --stage all --jobs 4
python scripts/compare_results.py         # optional: compare with reference_results/
```

This re-runs all 42 optimisations into `results/`, then redraws the figures and checks the numbers
from the new results. The run takes about 3.6 hours with 4 parallel jobs on a 4-core laptop CPU
(about 14 hours of CPU time in total; one BBNN training takes 17–25 min, one SLSQP run 3–16 min). Use `--resume` to continue an interrupted run, and
`--list` to print every command without running it.

Individual stages: `--stage references | slsqp | bbnn-main | bbnn-hyper | analysis`. Every script
can also be run on its own; see the commands below and the docstring at the top of each script.

## Experiments and scripts

The four sets of experiments are those listed in Sec. 4 of the manuscript.

### Experiment 1: single protocols at short durations (Table 3, Figs. 4, 5, 8)

| Method | Command | Output |
|---|---|---|
| BBNN, L_F, T = 5 | `python scripts/bbnn_train.py --T 5 --loss pop --noise {none,weak}` | `results/bbnn_main/T5_pop_{none,weak}.npz` |
| BBNN, L_E, T = 6 | `python scripts/bbnn_train.py --T 6 --loss erg --noise {none,weak}` | `results/bbnn_main/T6_erg_{none,weak}.npz` |
| SLSQP, (T, H) = (4.5, 3) | `python scripts/slsqp_fourier.py --T 4.5 --H 3 --noise {none,weak}` | `results/slsqp/T4p5_H3_{none,weak}.npz` |
| SLSQP, (T, H) = (4.9, 5) | `python scripts/slsqp_fourier.py --T 4.9 --H 5 --noise {none,weak}` | `results/slsqp/T4p9_H5_{none,weak}.npz` |
| SLSQP, (T, H) = (5.3, 5) | `python scripts/slsqp_fourier.py --T 5.3 --H 5 --noise {none,weak}` | `results/slsqp/T5p3_H5_{none,weak}.npz` |

The BBNN runs of Experiment 1 are the T = 5 and T = 6 members of the duration sweep
(Experiment 2); see [Notes on provenance](#notes-on-provenance).

### Experiment 2: BBNN duration sweep (Table 4, Figs. 6, 7, 8; Sec. 5.4)

`python scripts/bbnn_train.py --T <T> --loss <loss> --noise <noise>` with
T ∈ {5, 13, 25} and `--loss pop` (L_F, Eq. 16), T ∈ {6, 15, 30} and `--loss erg` (L_E, Eq. 15), and
`--noise none | weak | strong` (Γ21 = 0, 2.4×10⁻³, 0.24): 18 trainings, written to
`results/bbnn_main/T<T>_<loss>_<noise>.npz`.

`python scripts/exact_ergotropy.py` re-propagates the 18 final controls and computes the exact
ergotropy quoted in Sec. 5.4 (`results/reference/exact_ergotropy.csv`).

### Experiment 3: reference protocols (Fig. 3, Tables 3 and 4, Secs. 5.1, 5.3, 5.4)

| Reference | Command | Output |
|---|---|---|
| Linear STIRAP ramp, Eq. 10: 121 values of Ω₀τ ∈ [0.1, 1000], 3 noise levels | `python scripts/stirap_reference.py` | `figures/stirap_baseline.pdf` (Fig. 3); `results/stirap/stirap_baseline.csv`, `stirap_points.csv`, `stirap_summary.csv` |
| Resonant pulse Ωp = Ωs = Ωmax, switched off at t_opt | `python scripts/resonant_reference.py` | `results/reference/resonant_reference.csv` |

### Experiment 4: BBNN hyperparameter study (Table 5; Secs. 5.3, 5.4, 5.6)

`python scripts/bbnn_hyper.py --T <T> --objective {F,E} [options]`. The 18 trainings of Table 5:

| T | Objective | Options | Table 5 row |
|---|---|---|---|
| 5 | F | `--layers 2 --width 32`, `--layers 2 --width 70`, `--layers 4 --width 128`, `--layers 6 --width 70` | network size |
| 5 | F | `--lam 0.1`, `--lam 0.01`, `--lam 0` | regularisation weight |
| 6 | E | `--lam 0.1`, `--lam 0.01`, `--lam 0` | regularisation weight |
| 13, 25 | F | `--lam 0.01` | regularisation weight |
| 15, 30 | E | `--lam 0.01` | regularisation weight |
| 13 | F | `--lam 0.01 --G21 0.24` | strong noise |
| 30 | E | `--lam 0.01 --G21 0.24` | strong noise |
| 30 | E | `--seed 1`, `--seed 2` | random initialisation |

Outputs: `results/bbnn_hyper/T<T>_L<layers>x<width>_<obj>_lam<λ>_it1000_lr0p001_s<seed>_G<Γ21>.npz`.

### Consistency checks (Sec. 4)

`python scripts/solver_crosscheck.py` propagates identical pulses with TorchQC and QuTiP. It also
checks the undriven dissipator, which relaxes |3⟩ to |1⟩ and leaves |1⟩ unchanged
(`results/reference/solver_crosscheck.csv`).

## Where each manuscript item comes from

| Manuscript item | Data | Produced by |
|---|---|---|
| Fig. 3 | STIRAP ramps | `stirap_reference.py` → `figures/stirap_baseline.pdf` |
| Fig. 4 | `bbnn_main/T5_pop_none.npz` | `make_figures.py` → `bbnn_T5_noiseless.pdf` |
| Fig. 5 | `slsqp/T5p3_H5_weak.npz` | `make_figures.py` → `slsqp_T5p3_H5_weak.pdf` |
| Fig. 6 (a)–(f) | `bbnn_main/T{5,6,13,15,25,30}_*.npz` | `make_figures.py` → `sweep_T05.pdf` … `sweep_T30.pdf` |
| Fig. 7 (a), (b) | `bbnn_main/T{5,25}_pop_none.npz` | `make_figures.py` → `dyn_T05_noiseless.pdf`, `dyn_T25_noiseless.pdf` |
| Fig. 8 | `bbnn_main/`, `slsqp/`, `stirap_baseline.csv`, resonant values | `make_figures.py` → `summary_vs_T.pdf` |
| Table 3, BBNN rows | `bbnn_main/T5_pop_*.npz`, `T6_erg_*.npz` | `bbnn_train.py` |
| Table 3, SLSQP rows | `slsqp/*.npz` | `slsqp_fourier.py` |
| Table 3, resonant rows | `resonant_reference.csv` | `resonant_reference.py` |
| Table 3, STIRAP rows | `stirap_points.csv` | `stirap_reference.py` |
| Table 4, r and max P2 | `bbnn_main/*.npz` | `bbnn_train.py` |
| Table 4, r_STIRAP | `stirap_points.csv` | `stirap_reference.py` |
| Table 4, P(t_f)/Pmax | `bbnn_main/*.npz` | `bbnn_train.py` |
| Table 5 | `bbnn_hyper/*.npz`; column r_λ=1 from `bbnn_main/` | `bbnn_hyper.py` |
| Sec. 4, solver agreement | `solver_crosscheck.csv` | `solver_crosscheck.py` |
| Sec. 5.1, STIRAP maxima and thresholds | `stirap_summary.csv`, `stirap_points.csv` | `stirap_reference.py` |
| Sec. 5.4, exact ergotropy (strong noise) | `exact_ergotropy.csv`, `resonant_reference.csv` | `exact_ergotropy.py`, `resonant_reference.py` |

`scripts/paper_numbers.py` evaluates every one of these items and also the in-text values: pulse
features such as "P3 exceeds 0.999 at t ≈ 4.7", iteration counts, loss values, percentage ranges,
and counts of clipped samples. It then compares them with the manuscript. Each check is listed in
`results/verification_report.md`, together with the manuscript section it belongs to.

### Contents of the result files

| File | Arrays |
|---|---|
| `bbnn_main/*.npz` | `time` (t_k, 100 points), `controls` (100×2: Ωp, Ωs), `populations` (100×3), `stored_energy` C(t_k), `charging_power` C/t, `losses` (1000 iterations), `G21`, `T`, `Dt` |
| `bbnn_hyper/*.npz` | as above (without `charging_power`) plus `C_history` (C(t_f) at each iteration), `lam`, `layers`, `width`, `seed` |
| `slsqp/*.npz` | `time`, `fourier_coeffs` (optimal x), `omega_p`, `omega_s`, `populations`, `stored_energy`, `charging_power`, `objective`, `nit` (iterations), `status` (SciPy exit status) |

All quantities are dimensionless: energies in units of ħω̃12, time in units of 1/Ωmax, rates in
units of Ωmax.

## Parameters

### Physical model (Table 1, Secs. 2.1–2.2)

| Quantity | Value | In the code |
|---|---|---|
| Level energies (ε1, ε2, ε3) | (0, 1, 1.915) | `ε1, ε2, ε3` / `EPS` |
| C_max, P_max | 1.915, π/(2 C_max) ≈ 0.820 | `C_max`, `P_max` |
| Control Hamiltonian | H_c = (Ωp/2)(σ12 + σ21) + (Ωs/2)(σ23 + σ32), Eq. 2 | `quantum_simulation`, `simulate` |
| Amplitude bound Ωmax | 1 | clip / constraints |
| Relaxation operators | σ12 = \|1⟩⟨2\| (rate Γ21), σ23 = \|2⟩⟨3\| (rate Γ32), Eq. 4 | `trans12`, `trans23` |
| Pure dephasing | \|j⟩⟨j\| with (γ1, γ2, γ3) = (2, 1, 1) × Γ21/6, Eq. 5 | `proj1..3` |
| Γ32 | 2.21 Γ21 | |
| Noise levels Γ21 | none 0, weak 2.4×10⁻³, strong 0.24 | `--noise`, `--G21` |
| Initial / target state | \|1⟩⟨1\| / \|3⟩⟨3\| | |

### Optimisers (Table 2, Secs. 3.2–3.3)

| Setting | BBNN (`bbnn_train.py`, `bbnn_hyper.py`) | Fourier–SLSQP (`slsqp_fourier.py`) |
|---|---|---|
| Time grid | N = 100, t_k = kΔt, Δt = T/100, t_f = T − Δt | N = 100 points of linspace(0, T), t_f = T |
| Parametrisation | network 1 → 70 → 4×[70] → 2, tanh, output clipped to [−1, 1] (20 162 parameters) | H harmonics of frequency Ωmax, 2(2H+1) coefficients, \|x_i\| ≤ 1 |
| Objective | L_F = 1 − P3(t_f) (`pop`/`F`) or L_E = (C(t_f) − C_max)² (`erg`/`E`), plus λ(L_s + L_b), Eqs. 15–19, λ = 1 | J = −C(T), Eq. 22 |
| Constraints | output clipping; STIRAP boundary conditions as soft penalty L_b | max_k \|Ω_c(t_k)\| ≤ 1 on the grid, Eq. 21 |
| Gradients | automatic differentiation through the RK4 solver | forward finite differences, step 10⁻³ |
| Optimiser | Adam, learning rate 10⁻³, 1000 iterations | SciPy SLSQP, ftol = 10⁻¹⁰, at most 300 iterations |
| Initialisation | `torch.manual_seed(553984)` (Table 5: seeds 1 and 2) | x_i = 1 |
| Dynamics | TorchQC `lindblad_equation`, step Δt | QuTiP `mesolve`, default tolerances |

STIRAP ramps: QuTiP `mesolve`, 400 output points per ramp, atol = 10⁻¹⁰, rtol = 10⁻⁸. Resonant
pulse: t ∈ [0, 6] with 6001 points, atol = 10⁻¹², rtol = 10⁻¹⁰.

## Verification

The package was verified on 2026-11-28 in a newly created virtual environment, installed from
`requirements.txt` as described above (Windows 11, AMD Ryzen 5 3500U, single-threaded jobs).

- **Figures:** all 12 figure files of the manuscript (Figs. 3–8) were regenerated
  pixel-identically, compared at 150 dpi. The STIRAP data file is byte-identical to the one behind
  the manuscript.
- **Numbers:** `paper_numbers.py` compares 355 values with the manuscript, and all 355 pass. Each
  value is computed from the result files and rounded to the precision printed in the manuscript.
  If a printed value ever differs from the correctly rounded one by exactly one unit in its last
  digit (for example after rounding twice, 0.45047 → 0.4505 → 0.451), the report lists it as
  LAST-DIGIT rather than FAIL.
- **Re-computation:** all 42 optimisations (18 BBNN main runs, 18 BBNN hyperparameter runs and
  6 SLSQP runs) were re-run from scratch with `python run_all.py --stage all --jobs 4`. All 42 result
  files are **bitwise identical** to the files in `reference_results/`. Figures and numbers computed
  from the re-run give the same outcome as above: 12 of 12 figures are pixel-identical, and the
  355 checks all pass.

## Notes on provenance

- **Experiment 1 and the duration sweep.** In the original workflow, the single-protocol BBNN runs
  of Experiment 1 and the sweep of Experiment 2 were run with two scripts that had the same
  numerics. For T = 5 (no noise and weak noise) and T = 6 (no noise), the two sets of runs are
  bitwise identical. For T = 6 with weak noise, the single-protocol run used the rounded rate
  Γ32 = 0.0053 instead of 2.21 Γ21 = 0.005304. That changed C(t_f) by 1.0×10⁻⁵ (C/C_max by
  5×10⁻⁶) and left all values of Table 3 unchanged at the printed precision. This is the "differences of order 10⁻⁵"
  mentioned in Sec. 4. To avoid two copies of the same experiment, this package keeps only the
  sweep script, whose rates are exactly those of Table 1.
- **Weak-noise rate in the SLSQP script.** The weak-noise rate is written `24 * 10**-4`, which in
  floating point is 0.0024000000000000002, one ulp from 0.0024. This is the value used for the
  manuscript runs, and it is kept so that the SLSQP optimisation path is reproduced exactly. The
  BBNN scripts use `24e-4`, as in the original runs.
- **Determinism.** All trainings use fixed seeds and no data shuffling. With the pinned packages
  and single-threaded BLAS/OpenMP, which `run_all.py` sets, the runs reproduce bit for bit on the
  reference platform. Other CPUs, operating systems or library builds can change floating-point
  round-off. The trainings are long non-convex optimisations, so this can move the final values in
  the last printed digits. `compare_results.py` quantifies such differences.

## Citation

If you use this code, please cite the manuscript: V. Stamou, E. Paspalakis, D. Koutromanos and
D. Stefanatos, *Fast charging of a three-level transmon quantum battery with neural-network and
Fourier-parametrised optimal control*.

## License

The code and the result files in this repository are released under the MIT License; see
[LICENSE](LICENSE). Copyright (c) 2026 Vasiliki Stamou, Emmanuel Paspalakis, Dimitris Koutromanos,
Dionisis Stefanatos.
