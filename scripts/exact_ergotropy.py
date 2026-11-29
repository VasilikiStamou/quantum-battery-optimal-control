"""
Exact ergotropy E(rho) = Tr[H0 rho] - sum_n eps_n lambda_n(desc) of the final BBNN states
(Sec. 2.3; strong-noise discussion of Sec. 5.4), compared with the stored energy C
and the population-based lower bound E_lb, Eq. (7).

The saved controls of the 18 duration-sweep trainings (bbnn_train.py) are re-propagated with
the same TorchQC call (RK4, Dt = T/100, relaxation operators |1><2|, |2><3|), so C reproduces
the saved value and rho(t_f) is the state reported in the paper. The resonant reference is
treated in resonant_reference.py.

Input : <data>/bbnn_main/T*_*.npz   (default: reference_results, i.e. the manuscript runs)
Output: results/reference/exact_ergotropy.csv and stdout
Example:
    python scripts/exact_ergotropy.py --data results      # after re-training
"""
import argparse
import csv
import os
import warnings

import numpy as np
import torch
from torchqc.states import QuantumState
from torchqc.common_functions import basis_operators, get_density_matrix
from torchqc.dynamics import lindblad_equation
from torchqc.operators import DynamicOperator

warnings.filterwarnings("ignore")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(PKG, "reference_results"),
                help="folder containing bbnn_main/ (default: reference_results)")
ap.add_argument("--outdir", default=os.path.join(PKG, "results", "reference"))
cli = ap.parse_args()
os.makedirs(cli.outdir, exist_ok=True)
SW = os.path.join(cli.data, "bbnn_main")
EPS = np.array([0.0, 1.0, 1.915])
C_MAX = 1.915


def figures_of_merit(rho):
    rho = 0.5 * (rho + rho.conj().T)
    C = float(np.real(np.trace(np.diag(EPS) @ rho)))
    lam = np.sort(np.linalg.eigvalsh(rho))[::-1]
    p = np.sort(np.real(np.diag(rho)))[::-1]
    return C, C - float(EPS @ lam), C - float(EPS @ p)


dims = 3
projectors, transitions, _ = basis_operators(dims)
proj1, proj2, proj3 = projectors
trans12, trans13, trans23 = transitions
trans21, trans32 = trans12.dagger(), trans23.dagger()
rho0 = get_density_matrix(QuantumState.basis(dims)[0])


def torchqc_final_state(controls, T, G21):
    Dt = T / 100
    time = np.arange(0, T, Dt, dtype=np.float32)
    u = torch.from_numpy(controls)
    Op = u[:, 0].reshape(len(time), 1, 1).repeat(1, dims, dims)
    Os = u[:, 1].reshape(len(time), 1, 1).repeat(1, dims, dims)
    H = (Op / 2) * (trans12 + trans21) + (Os / 2) * (trans23 + trans32)
    G32, g2 = 2.21 * G21, G21 / 6
    jumps = [trans12, trans23, proj2, proj1, proj3]
    rates = [G21, G32, g2, 2 * g2, g2]
    _, states = lindblad_equation(rho0, DynamicOperator(dims, H.matrix), time, Dt, jumps, rates)
    return states[-1].matrix.detach().numpy()


rows = []
print(f"{'protocol':22s} {'C/Cmax':>8s} {'E/Cmax':>8s} {'E_lb/Cmax':>9s} {'E/C':>6s} {'saved C/Cmax':>12s}")
for noise in ["none", "weak", "strong"]:
    for T, loss in [(5, "pop"), (6, "erg"), (13, "pop"), (15, "erg"), (25, "pop"), (30, "erg")]:
        name = f"T{T}_{loss}_{noise}"
        d = np.load(os.path.join(SW, name + ".npz"))
        rho = torchqc_final_state(d["controls"], T, float(d["G21"]))
        C, E, Elb = figures_of_merit(rho)
        saved = d["stored_energy"][-1] / C_MAX
        rows.append((name, T, loss, noise, C / C_MAX, E / C_MAX, Elb / C_MAX, E / C, saved))
        print(f"BBNN {name:17s} {C/C_MAX:8.5f} {E/C_MAX:8.4f} {Elb/C_MAX:9.4f} {E/C:6.3f} {saved:12.5f}")

with open(os.path.join(cli.outdir, "exact_ergotropy.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "T", "loss", "noise", "C_over_Cmax", "E_over_Cmax", "Elb_over_Cmax", "E_over_C",
                "saved_C_over_Cmax"])
    w.writerows(rows)
