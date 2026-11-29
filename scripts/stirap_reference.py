"""
STIRAP linear-ramp reference (Experiment 3; Fig. 3, last rows of Table 3, column
r_STIRAP of Table 4, Sec. 5.1) and resonant-transfer sanity check.

Linear ramp, Eq. (10): Omega_p = Omega0 t/tau, Omega_s = Omega0 (1 - t/tau), Omega0 = Omega_max = 1,
for 121 logarithmically spaced Omega0*tau in [0.1, 1000] and Gamma21 in {0, 2.4e-3, 0.24}.
QuTiP mesolve with atol = 1e-10, rtol = 1e-8; same Hamiltonian, energies, collapse
operators and rates as the optimisation scripts.

Outputs:
    figures/stirap_baseline.pdf              Fig. 3
    results/stirap/stirap_baseline.csv       C(tau) for all 3 x 121 ramps (also used for Fig. 8)
    results/stirap/stirap_points.csv         C/Cmax, P1..P3, max P2 at the durations quoted in the paper
    results/stirap/stirap_summary.csv        maxima / thresholds quoted in Sec. 5.1
    (stdout)                                 the same numbers in readable form

Example:
    python scripts/stirap_reference.py
"""
import argparse
import csv
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qutip
from qutip import qutrit_ops, qutrit_basis, mesolve, expect

warnings.filterwarnings("ignore")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=os.path.join(PKG, "results", "stirap"))
ap.add_argument("--figdir", default=os.path.join(PKG, "figures"))
cli = ap.parse_args()
FIG_DIR, DATA_DIR = cli.figdir, cli.outdir
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------- model ----
EPS = (0.0, 1.0, 1.915)            # bare energies (units of hbar*Omega_max)
C_MAX = EPS[2] - EPS[0]
P_MAX = np.pi / (2 * C_MAX)        # power normalisation used throughout the paper
OMEGA0 = 1.0                       # peak Rabi frequency = Omega_max

proj1, proj2, proj3, trans12, trans23, _ = qutrit_ops()
trans21, trans32 = trans12.dag(), trans23.dag()
H0 = EPS[0] * proj1 + EPS[1] * proj2 + EPS[2] * proj3
H1 = trans12 + trans21             # pump coupling  |1>-|2>
H2 = trans23 + trans32             # Stokes coupling |2>-|3>
psi0 = qutrit_basis()[0]


def collapse_ops(G21):
    """Relaxation |1><2|, |2><3| and pure dephasing, rates as in Eq. (5)."""
    G32 = 2.21 * G21
    g2 = G21 / 6
    g1 = 2 * g2
    g3 = g2
    return [np.sqrt(G21) * trans12, np.sqrt(G32) * trans23,      # |1><2|, |2><3|
            np.sqrt(g1) * proj1, np.sqrt(g2) * proj2, np.sqrt(g3) * proj3]


def stirap_final(tau, G21, n_t=400):
    """Linear ramp: Omega_p = Omega0 t/tau, Omega_s = Omega0 (1 - t/tau)."""
    tlist = np.linspace(0, tau, n_t)
    H = [[0.5 * H1, lambda t, args=None: OMEGA0 * t / tau],
         [0.5 * H2, lambda t, args=None: OMEGA0 * (1 - t / tau)]]
    res = mesolve(H, psi0, tlist, collapse_ops(G21),
                  e_ops=[H0, proj1, proj2, proj3],
                  options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 100000})
    E, p1, p2, p3 = (np.asarray(x) for x in res.expect)
    return E[-1] - EPS[0], p1[-1], p2[-1], p3[-1], p2.max()


# ---------------------------------------- resonant constant-amplitude check --
T_STAR = np.sqrt(2) * np.pi / OMEGA0
tl = np.linspace(0, T_STAR, 2001)
res = mesolve([[0.5 * H1, lambda t, args=None: OMEGA0],
               [0.5 * H2, lambda t, args=None: OMEGA0]],
              psi0, tl, [], e_ops=[proj1, proj2, proj3],
              options={"atol": 1e-12, "rtol": 1e-10})
print(f"Resonant constant pulses Omega_p = Omega_s = Omega_max:")
print(f"  T* = sqrt(2) pi / Omega_max = {T_STAR:.4f}")
print(f"  P1, P2, P3 at T*  = {res.expect[0][-1]:.6f}, {res.expect[1][-1]:.6f}, {res.expect[2][-1]:.6f}")
print(f"  max P2 during transfer = {np.max(res.expect[1]):.6f}")

# --------------------------------------------------------- STIRAP sweep ----
G21_VALUES = [0.0, 24e-4, 24e-2]
LABELS = [r"$\Gamma_{21}=0$", r"$\Gamma_{21}=2.4\times10^{-3}$",
          r"$\Gamma_{21}=2.4\times10^{-1}$"]
COLORS = ["#c0392b", "#1f5fa8", "#222222"]
STYLES = ["-", "--", "-."]
taus = np.logspace(-1, 3, 121)

rows = []
curves = {}
for G21 in G21_VALUES:
    C = np.array([stirap_final(t, G21)[0] for t in taus])
    curves[G21] = C
    rows += [(G21, t, c) for t, c in zip(taus, C)]

np.savetxt(os.path.join(DATA_DIR, "stirap_baseline.csv"), np.array(rows),
           delimiter=",", header="Gamma21,Omega0_tau,stored_energy", comments="")

print("\nSTIRAP linear ramp, final stored energy C(tau)/C_max:")
point_rows = []
for tau in [T_STAR, 4.44, 5.0, 6.0, 10.0, 13.0, 15.0, 25.0, 30.0, 100.0]:
    vals = [stirap_final(tau, G) for G in G21_VALUES]
    point_rows += [(G, tau, v[0] / C_MAX, v[1], v[2], v[3], v[4]) for G, v in zip(G21_VALUES, vals)]
    s = ", ".join(f"G21={G:g}: {v[0]/C_MAX:.4f} (P3={v[3]:.4f}, maxP2={v[4]:.3f})"
                  for G, v in zip(G21_VALUES, vals))
    print(f"  tau={tau:6.2f} -> {s}")
with open(os.path.join(DATA_DIR, "stirap_points.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Gamma21", "Omega0_tau", "C_over_Cmax", "P1", "P2", "P3", "max_P2"])
    w.writerows(point_rows)

summary_rows = []
for G21 in G21_VALUES:
    C = curves[G21]
    i = np.argmax(C / taus)
    j = np.argmax(C)
    print(f"G21={G21:g}: max P/Pmax = {C[i]/taus[i]/P_MAX:.3f} at tau={taus[i]:.2f} "
          f"(C/Cmax there {C[i]/C_MAX:.3f}); max C/Cmax = {C[j]/C_MAX:.4f} at tau={taus[j]:.1f}")
    above = taus[C / C_MAX >= 0.99]
    print(f"           first tau with C/Cmax >= 0.99: {above[0] if len(above) else None}")
    k = int(np.argmax(C / C_MAX >= 0.99)) if len(above) else None
    summary_rows.append((G21, C[i] / taus[i] / P_MAX, taus[i], C[i] / C_MAX, C[j] / C_MAX, taus[j],
                         above[0] if len(above) else np.nan,
                         C[k] / taus[k] / P_MAX if k is not None else np.nan, C[-1] / C_MAX))
with open(os.path.join(DATA_DIR, "stirap_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Gamma21", "max_P_over_Pmax", "tau_at_max_P", "C_over_Cmax_at_max_P",
                "max_C_over_Cmax", "tau_at_max_C", "first_tau_C_ge_0.99", "P_over_Pmax_at_that_tau",
                "C_over_Cmax_at_tau_1000"])
    w.writerows(summary_rows)

# ----------------------------------------------------------------- plot ----
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 10,
    "legend.fontsize": 8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "mathtext.fontset": "cm",
})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
for G21, lab, col, ls in zip(G21_VALUES, LABELS, COLORS, STYLES):
    C = curves[G21]
    ax1.semilogx(taus, C / C_MAX, ls, color=col, lw=1.4, label=lab)
    ax2.semilogx(taus, C / taus / P_MAX, ls, color=col, lw=1.4, label=lab)
for ax in (ax1, ax2):
    ax.axvline(T_STAR, color="0.55", lw=0.8, ls=":")
    ax.set_xlabel(r"$\Omega_0\tau$")
    ax.set_xlim(taus[0], taus[-1])
ax1.set_ylabel(r"$\mathcal{C}(\Omega_0\tau)/\mathcal{C}_{\max}$")
ax2.set_ylabel(r"$\mathcal{P}(\Omega_0\tau)/\mathcal{P}_{\max}$")
ax1.set_ylim(-0.02, 1.05)
ax2.set_ylim(bottom=0)
ax1.legend(loc="upper left", frameon=False)
ax1.text(0.97, 0.06, "(a)", transform=ax1.transAxes, ha="right")
ax2.text(0.97, 0.90, "(b)", transform=ax2.transAxes, ha="right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "stirap_baseline.pdf"))
print("\nSaved", os.path.join(FIG_DIR, "stirap_baseline.pdf"))
