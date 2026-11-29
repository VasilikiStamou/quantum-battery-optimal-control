"""
Resonant constant-amplitude reference pulse Omega_p = Omega_s = Omega_max (Sec. 2.4),
switched off at the time t_opt of maximal stored energy (Experiment 3).

Used in: Table 3 (rows "Resonant pulse"), caption of Table 4 (r = 1, 0.9939, 0.5736),
Sec. 5.3-5.4 (t_opt = 4.44 and 4.15, final populations, exact ergotropy 0.31 Cmax),
Appendix A (0.99387 and 0.5736), dotted lines of Fig. 8.

QuTiP mesolve on t in [0, 6] (6001 points), atol = 1e-12, rtol = 1e-10, for
Gamma21 in {0, 2.4e-3, 0.24} with the collapse operators of Eq. (4).

Output: results/reference/resonant_reference.csv and stdout
Example:
    python scripts/resonant_reference.py
"""
import argparse
import csv
import os
import warnings

import numpy as np
from qutip import qutrit_ops, qutrit_basis, mesolve

warnings.filterwarnings("ignore")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=os.path.join(PKG, "results", "reference"))
cli = ap.parse_args()
os.makedirs(cli.outdir, exist_ok=True)

EPS = np.array([0.0, 1.0, 1.915])
C_MAX = 1.915
T_STAR = np.sqrt(2) * np.pi

p1, p2, p3, t12, t23, _ = qutrit_ops()
H = 0.5 * (t12 + t12.dag()) + 0.5 * (t23 + t23.dag())
H0 = 1.0 * p2 + 1.915 * p3


def figures_of_merit(rho):
    """Stored energy C, exact ergotropy E and population lower bound E_lb (Eqs. (6), (7), Sec. 2.3)."""
    rho = 0.5 * (rho + rho.conj().T)
    C = float(np.real(np.trace(np.diag(EPS) @ rho)))
    lam = np.sort(np.linalg.eigvalsh(rho))[::-1]
    pop = np.sort(np.real(np.diag(rho)))[::-1]
    return C, C - float(EPS @ lam), C - float(EPS @ pop)


rows = []
print(f"T* = sqrt(2) pi / Omega_max = {T_STAR:.4f}")
for G21 in [0.0, 24e-4, 24e-2]:
    G32, g2 = 2.21 * G21, G21 / 6
    c_ops = [np.sqrt(G21) * t12, np.sqrt(G32) * t23, np.sqrt(2 * g2) * p1, np.sqrt(g2) * p2, np.sqrt(g2) * p3]
    tl = np.linspace(0, 6, 6001)
    r = mesolve(H, qutrit_basis()[0], tl, c_ops, options={"atol": 1e-12, "rtol": 1e-10})
    rhos = [s.full() for s in r.states]
    Cs = np.array([np.real(np.trace(np.diag(EPS) @ m)) for m in rhos])
    P = np.array([np.real(np.diag(m)) for m in rhos])
    i = int(np.argmax(Cs))
    C, E, Elb = figures_of_merit(rhos[i])
    maxP2 = P[: i + 1, 1].max()
    rows.append((G21, tl[i], C / C_MAX, P[i, 0], P[i, 1], P[i, 2], maxP2, E / C_MAX, Elb / C_MAX))
    print(f"G21={G21:<6g}: t_opt = {tl[i]:.3f}, C/Cmax = {C / C_MAX:.5f}, "
          f"(P1, P2, P3) = ({P[i, 0]:.4f}, {P[i, 1]:.4f}, {P[i, 2]:.4f}), max P2 = {maxP2:.4f}, "
          f"E/Cmax = {E / C_MAX:.4f}, E_lb/Cmax = {Elb / C_MAX:.4f}, E/C = {E / C:.3f}")

with open(os.path.join(cli.outdir, "resonant_reference.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Gamma21", "t_opt", "C_over_Cmax", "P1", "P2", "P3", "max_P2", "E_over_Cmax", "Elb_over_Cmax"])
    w.writerows(rows)
