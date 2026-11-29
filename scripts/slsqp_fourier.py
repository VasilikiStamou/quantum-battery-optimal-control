"""
Fourier parametrisation + SLSQP benchmark (Experiment 1, Table 3, Figs. 5 and 8).

Each field is a truncated Fourier series with H harmonics of the angular frequency
Omega_max = 1, Eq. (20); the 2(2H+1) coefficients are bounded by |x_i| <= 1 and the
amplitude bound max_k |Omega_c(t_k)| <= 1 is imposed on the time grid, Eq. (21).
The objective J = -C(T), Eq. (22), is minimised with SciPy's SLSQP (ftol = 1e-10,
at most 300 iterations) using forward finite-difference gradients (step 1e-3);
all coefficients start at x_i = 1. The Lindblad equation is solved with QuTiP
mesolve on N = 100 equally spaced points of [0, T] (t_f = T).

Runs of the manuscript (T, H) = (4.5, 3), (4.9, 5), (5.3, 5), each with --noise none and weak.

Outputs: <outdir>/T{T}_H{H}_{noise}.npz (incl. optimal Fourier coefficients), .txt, .png
Example:
    python scripts/slsqp_fourier.py --T 5.3 --H 5 --noise weak
"""
import argparse
import os
import time as wallclock
import warnings

import numpy as np
from scipy.optimize import Bounds, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qutip
from qutip import expect, qutrit_ops, qutrit_basis, mesolve

warnings.filterwarnings("ignore")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--T", type=float, required=True)
p.add_argument("--H", type=int, required=True)
p.add_argument("--noise", choices=["none", "weak"], required=True)
p.add_argument("--N", type=int, default=100, help="number of time-grid points (manuscript: 100)")
p.add_argument("--maxiter", type=int, default=300, help="SLSQP iteration limit (manuscript: 300)")
p.add_argument("--outdir", default=os.path.join(PKG, "results", "slsqp"))
args = p.parse_args()

OUT = args.outdir
os.makedirs(OUT, exist_ok=True)
tag = f"T{args.T:g}_H{args.H}_{args.noise}".replace(".", "p")

# ------------------------------------------------------------- settings ----
nb_harmonics = args.H
nb_params = 2 * (2 * nb_harmonics + 1)
T = args.T
max_steps = args.N
Dt = T / max_steps

# weak noise: the literal 24 * 10**-4 (= 0.0024000000000000002) is the value used for
# the manuscript; keep it to reproduce the optimisation path exactly.
Γ21 = {"none": 0.0, "weak": 24 * 10**-4}[args.noise]
Γ32 = 2.21 * Γ21
γ2 = Γ21 / 6
γ1 = 2 * γ2
γ3 = γ2

[proj1, proj2, proj3, trans12, trans23, _] = qutrit_ops()
trans21 = trans12.dag()
trans32 = trans23.dag()

# relaxation |1><2| (2->1), |2><3| (3->2), pure dephasing on all levels, Eq. (4)
relax_21, relax_32 = trans12, trans23
c_ops = [np.sqrt(Γ21) * relax_21, np.sqrt(Γ32) * relax_32,
         np.sqrt(γ1) * proj1, np.sqrt(γ2) * proj2, np.sqrt(γ3) * proj3]

ε1, ε2, ε3 = 0, 1, 1.915
H0 = ε1 * proj1 + ε2 * proj2 + ε3 * proj3
H1 = (trans12 + trans21)
H2 = (trans23 + trans32)


def fourier(params, t):
    val = params[0]
    for harmonic in range(1, nb_harmonics + 1):
        val += params[2 * harmonic - 1] * np.cos(harmonic * t) + params[2 * harmonic] * np.sin(harmonic * t)
    return val


def omega_p(t, params):
    return fourier(params[0:2 * nb_harmonics + 1], t)


def omega_s(t, params):
    return fourier(params[2 * nb_harmonics + 1:], t)


def simulate(input_params, with_states=False):
    time = np.linspace(start=0, stop=T, num=max_steps)
    op = lambda t, args=None: omega_p(t, input_params)
    os_ = lambda t, args=None: omega_s(t, input_params)
    H = (1 / 2) * H1 * qutip.coefficient(op, tlist=time) + (1 / 2) * H2 * qutip.coefficient(os_, tlist=time)
    psi0 = qutrit_basis()[0]
    if with_states:
        return mesolve(H, psi0, time, c_ops).states
    return mesolve(H, psi0, time, c_ops, [H0]).expect[0]


def objective(input_params):
    expect_values = simulate(input_params)
    return -float(np.real(expect_values[-1]))      # J = -C(T): maximise the final stored energy


def gradient(params):
    perturbation = 1e-3
    grad_vector = []
    for k in range(len(params)):
        eps = np.zeros(len(params)); eps[k] += perturbation
        # forward difference (f(x+e) - f(x)) / h, f(x) recomputed each time
        grad_vector.append((objective(params + eps) - objective(params)) / perturbation)
    return np.array(grad_vector)


time_grid = np.linspace(start=0, stop=T, num=max_steps)
const_fun1 = lambda params: np.max(np.abs([omega_p(t, params) for t in time_grid]))
const_fun2 = lambda params: np.max(np.abs([omega_s(t, params) for t in time_grid]))
constraints = [{'type': 'ineq', 'fun': lambda q: const_fun1(q)},
               {'type': 'ineq', 'fun': lambda q: const_fun2(q)},
               {'type': 'ineq', 'fun': lambda q: 1 - const_fun1(q)},
               {'type': 'ineq', 'fun': lambda q: 1 - const_fun2(q)}]
bounds = Bounds(-1 * np.ones(nb_params), 1 * np.ones(nb_params))

initial_params = np.ones(nb_params)
t0 = wallclock.time()
res = minimize(objective, initial_params, method='SLSQP', jac=gradient,
               options={'ftol': 1e-10, 'disp': True, 'maxiter': args.maxiter},
               constraints=constraints, bounds=bounds)
runtime = wallclock.time() - t0

# ----------------------------------------------------------- evaluation ----
x = res.x
energies = np.array(simulate(x))
states = simulate(x, with_states=True)
pops = np.array([expect(pr, states) for pr in (proj1, proj2, proj3)]).T
Ωp = np.array([omega_p(t, x) for t in time_grid])
Ωs = np.array([omega_s(t, x) for t in time_grid])
t_fine = np.linspace(0, T, 5001)
max_abs_fine = max(np.max(np.abs([omega_p(t, x) for t in t_fine])), np.max(np.abs([omega_s(t, x) for t in t_fine])))
power = energies / (time_grid + 1e-4)
C_max, P_max = 1.915, np.pi / (2 * 1.915)
Pf = pops[-1]
e = np.array([ε1, ε2, ε3])
erg_lb = energies[-1] - np.sum(e * np.sort(Pf)[::-1])

np.savez(os.path.join(OUT, f"{tag}.npz"), time=time_grid, fourier_coeffs=x, omega_p=Ωp, omega_s=Ωs,
         populations=pops, stored_energy=energies, charging_power=power,
         objective=res.fun, nit=res.nit, status=res.status)

summary = (
    f"T={T} H={nb_harmonics} N={max_steps} G21={Γ21} noise={args.noise}\n"
    f"SLSQP: status={res.status} ({res.message}), nit={res.nit}, J={res.fun:.6f}\n"
    f"P1 = {Pf[0]:.4f}\nP2 = {Pf[1]:.4f}\nP3 = {Pf[2]:.4f}\n"
    f"Final stored energy C = {energies[-1]:.8f}  (C/Cmax = {energies[-1]/C_max:.5f})\n"
    f"Ergotropy lower bound / Cmax = {erg_lb/C_max:.5f}\n"
    f"Final charging power = {power[-1]:.4f} (P/Pmax = {power[-1]/P_max:.4f})\n"
    f"max P2 = {pops[:, 1].max():.4f}\n"
    f"max|Omega| on grid = {max(np.abs(Ωp).max(), np.abs(Ωs).max()):.4f}, on fine grid = {max_abs_fine:.4f}\n"
    f"Omega_p(0)={Ωp[0]:.3f} Omega_p(T)={Ωp[-1]:.3f} Omega_s(0)={Ωs[0]:.3f} Omega_s(T)={Ωs[-1]:.3f}\n"
    f"wall time = {runtime/60:.1f} min\n"
)
print(summary)
open(os.path.join(OUT, f"{tag}.txt"), "w", encoding="utf-8").write(summary)

# ---------------------------------------------------- diagnostic figure ----
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "xtick.direction": "in", "ytick.direction": "in"})
fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
ax[0, 0].plot(time_grid, Ωp, lw=1.2, label=r"$\Omega_p$")
ax[0, 0].plot(time_grid, Ωs, "--", lw=1.2, label=r"$\Omega_s$")
ax[0, 0].set_ylabel(r"$\Omega/\Omega_{\max}$"); ax[0, 0].legend(frameon=False, loc="lower left")
ax[0, 1].plot(time_grid, energies / C_max, lw=1.2); ax[0, 1].set_ylabel(r"$\mathcal{C}(t)/\mathcal{C}_{\max}$")
ax[1, 0].plot(time_grid, power / P_max, lw=1.2); ax[1, 0].set_ylabel(r"$\mathcal{P}(t)/\mathcal{P}_{\max}$")
for k, lab in enumerate([r"$P_1$", r"$P_2$", r"$P_3$"]):
    ax[1, 1].plot(time_grid, pops[:, k], lw=1.2, label=lab)
ax[1, 1].set_ylabel("Populations"); ax[1, 1].legend(frameon=False, loc="center right")
for a, l in zip(ax.flat, "abcd"):
    a.text(0.03, 0.90, f"({l})", transform=a.transAxes)
for a in ax[1]:
    a.set_xlabel(r"$\Omega_{\max} t$")
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"{tag}.png"), dpi=150)
