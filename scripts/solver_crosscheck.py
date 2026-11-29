"""
Consistency checks of Sec. 4 ("Consistency checks") between the two dynamics solvers:
TorchQC (BBNN: RK4, piecewise-constant Hamiltonian) and QuTiP (SLSQP/STIRAP: adaptive mesolve).

  A. Free evolution (zero controls), Gamma21 = 0.24, T = 25: the dissipator of Eq. (4)
     relaxes the full battery |3><3| to the empty state and leaves |1><1| unchanged.
  B. Identical pulses propagated by both solvers on the same N = 100 grid (QuTiP with
     zero-order-hold coefficients): constant resonant fields agree to ~3e-7, linear
     ramps to ~5e-3 (different treatment of the time dependence within a step).

Output: results/reference/solver_crosscheck.csv and stdout
Example:
    python scripts/solver_crosscheck.py
"""
import argparse
import csv
import os
import warnings

import numpy as np
import torch
import qutip
from qutip import qutrit_ops, qutrit_basis, mesolve
from torchqc.states import QuantumState
from torchqc.common_functions import basis_operators, get_density_matrix
from torchqc.dynamics import lindblad_equation
from torchqc.operators import DynamicOperator

warnings.filterwarnings("ignore")
np.set_printoptions(precision=5, suppress=True)
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=os.path.join(PKG, "results", "reference"))
cli = ap.parse_args()
os.makedirs(cli.outdir, exist_ok=True)
DIMS = 3

# ------------------------------------------------------------------ TorchQC --
projectors, transitions, _ = basis_operators(DIMS)
tp1, tp2, tp3 = projectors
t12, t13, t23 = transitions                      # t12 = |1><2|, t23 = |2><3|


def torch_ops(G21):
    G32, g2 = 2.21 * G21, G21 / 6
    g1, g3 = 2 * g2, g2
    return [t12, t23, tp2, tp1, tp3], [G21, G32, g2, g1, g3]


def torch_run(op_fn, os_fn, T, N, rho0_idx, G21):
    Dt = T / N
    time = np.arange(0, T, Dt, dtype=np.float32)[:N]
    op = torch.tensor([op_fn(t) for t in time], dtype=torch.float64).reshape(-1, 1, 1).repeat(1, DIMS, DIMS)
    os_ = torch.tensor([os_fn(t) for t in time], dtype=torch.float64).reshape(-1, 1, 1).repeat(1, DIMS, DIMS)
    H = (op / 2) * (t12 + t12.dagger()) + (os_ / 2) * (t23 + t23.dagger())
    ham = DynamicOperator(DIMS, H.matrix)
    rho0 = get_density_matrix(QuantumState.basis(DIMS)[rho0_idx])
    jumps, rates = torch_ops(G21)
    _, states = lindblad_equation(rho0, ham, time, Dt, jumps, rates)
    pops = np.array([torch.real(torch.diag(s.matrix)).numpy() for s in states])
    return time, pops


# -------------------------------------------------------------------- QuTiP --
qp1, qp2, qp3, q12, q23, _ = qutrit_ops()        # q12 = |1><2|


def qutip_ops(G21):
    G32, g2 = 2.21 * G21, G21 / 6
    g1, g3 = 2 * g2, g2
    return [np.sqrt(G21) * q12, np.sqrt(G32) * q23,
            np.sqrt(g1) * qp1, np.sqrt(g2) * qp2, np.sqrt(g3) * qp3]


def qutip_run(op_fn, os_fn, tlist, rho0_idx, G21):
    """Zero-order-hold coefficients on tlist (piecewise constant, as in TorchQC)."""
    H = [[0.5 * (q12 + q12.dag()), qutip.coefficient(np.array([op_fn(t) for t in tlist]), tlist=tlist, order=0)],
         [0.5 * (q23 + q23.dag()), qutip.coefficient(np.array([os_fn(t) for t in tlist]), tlist=tlist, order=0)]]
    psi0 = qutrit_basis()[rho0_idx]
    r = mesolve(H, psi0 * psi0.dag(), tlist, qutip_ops(G21),
                e_ops=[qp1, qp2, qp3], options={"atol": 1e-11, "rtol": 1e-9, "max_step": tlist[1] - tlist[0]})
    return np.array(r.expect).T


zero = lambda t: 0.0
rows = []

print("=== Test A: free evolution, zero controls, Gamma21 = 0.24, T = 25 ===")
for start, lab in [(0, "|1>"), (2, "|3>")]:
    _, pt = torch_run(zero, zero, 25, 100, start, 0.24)
    tl = np.arange(0, 25, 0.25)
    pq = qutip_run(zero, zero, tl, start, 0.24)
    print(f"start {lab}: TorchQC P(t_f) = {pt[-1]}   QuTiP P(t_f) = {pq[-1]}")
    rows.append(("A", f"free evolution from {lab}", 0.24, *pt[-1], *pq[-1], np.max(np.abs(pt - pq))))

print("\n=== Test B: identical pulses, TorchQC (RK4) vs QuTiP (zero-order hold) ===")
tests = [
    ("resonant constant, T=5", lambda t: 1.0, lambda t: 1.0, 5.0),
    ("STIRAP linear ramp, T=10", lambda t: t / 10, lambda t: 1 - t / 10, 10.0),
    ("STIRAP linear ramp, T=25", lambda t: t / 25, lambda t: 1 - t / 25, 25.0),
]
for name, fp, fs, T in tests:
    for G21 in (0.0, 24e-4, 24e-2):
        t, pt = torch_run(fp, fs, T, 100, 0, G21)
        pq = qutip_run(fp, fs, t.astype(float), 0, G21)
        diff = np.max(np.abs(pt - pq))
        print(f"{name:26s} G21={G21:<7g}: P3 torch={pt[-1, 2]:.5f} qutip={pq[-1, 2]:.5f}  "
              f"max|dP| over trajectory = {diff:.1e}")
        rows.append(("B", name, G21, *pt[-1], *pq[-1], diff))

with open(os.path.join(cli.outdir, "solver_crosscheck.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "case", "Gamma21", "P1_torchqc", "P2_torchqc", "P3_torchqc",
                "P1_qutip", "P2_qutip", "P3_qutip", "max_abs_dP"])
    w.writerows(rows)
