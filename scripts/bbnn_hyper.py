"""
BBNN hyperparameter study (Experiment 4, Appendix A / Table 5 of the manuscript).

Same model, dynamics and training as bbnn_train.py, with the following settings exposed:
    --T            protocol duration (N = 100 grid points, Dt = T/100)
    --layers       number of hidden layers (main runs: 4)
    --width        neurons per layer (main runs: 70)
    --objective    F : L_F = 1 - P3(t_f)            (bbnn_train.py --loss pop)
                   E : L_E = (C(t_f) - Cmax)^2      (bbnn_train.py --loss erg)
    --lam          weight lambda of the smoothness + boundary penalties, Eq. (19) (main runs: 1)
    --iters, --lr, --seed, --G21   (defaults: 1000, 1e-3, 553984, 2.4e-3 = weak noise)

The 18 trainings of Table 5 are listed in run_all.py (stage "bbnn-hyper").

Outputs: <outdir>/<tag>.npz (incl. the stored-energy history C_history), .txt, .png
Example:
    python scripts/bbnn_hyper.py --T 5 --objective F --lam 0.01
"""
import argparse
import os
import time as wallclock

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchqc.states import QuantumState
from torchqc.common_functions import basis_operators, fidelity, get_density_matrix, expect_val_dm
from torchqc.dynamics import lindblad_equation
from torchqc.operators import DynamicOperator

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--T", type=float, required=True)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--width", type=int, default=70)
p.add_argument("--objective", choices=["F", "E"], default="F")
p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--iters", type=int, default=1000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=553984)
p.add_argument("--G21", type=float, default=24e-4)
p.add_argument("--outdir", default=os.path.join(PKG, "results", "bbnn_hyper"))
args = p.parse_args()

OUT = args.outdir
os.makedirs(OUT, exist_ok=True)
tag = (f"T{args.T:g}_L{args.layers}x{args.width}_{args.objective}_lam{args.lam:g}"
       f"_it{args.iters}_lr{args.lr:g}_s{args.seed}_G{args.G21:g}").replace(".", "p")

nb_steps = 100
T = args.T
Dt = T / nb_steps
time = np.arange(0, T, Dt, dtype=np.float32)
time_tensor = torch.from_numpy(time).reshape(len(time), 1)

Γ21 = args.G21
Γ32 = 2.21 * Γ21
γ2 = Γ21 / 6
γ1 = 2 * γ2
γ3 = γ2

dims = 3
basis = QuantumState.basis(dims)
initial_state = basis[0]
initial_rho = get_density_matrix(basis[0])
target_state_rho = get_density_matrix(basis[2])
projectors, transitions, _ = basis_operators(dims)
proj1, proj2, proj3 = projectors
trans12, trans13, trans23 = transitions
trans21, trans32 = trans12.dagger(), trans23.dagger()
ε1, ε2, ε3 = 0, 1, 1.915
C_max = 1.915
H0 = (ε1 * proj1 + ε2 * proj2 + ε3 * proj3)

# relaxation |1><2| (2->1), |2><3| (3->2), pure dephasing on all levels, Eq. (4)
jump_operators = [trans12, trans23, proj2, proj1, proj3]
damp_rates = [Γ21, Γ32, γ2, γ1, γ3]


def quantum_simulation(u_pred):
    Ωp = u_pred[:, 0].reshape(len(time), 1, 1).repeat(1, dims, dims)
    Ωs = u_pred[:, 1].reshape(len(time), 1, 1).repeat(1, dims, dims)
    H = (Ωp / 2) * (trans12 + trans21) + (Ωs / 2) * (trans23 + trans32)
    _, states = lindblad_equation(initial_rho, DynamicOperator(dims, H.matrix), time, Dt,
                                  jump_operators, damp_rates)
    return states


class NeuralNet(nn.Module):
    """Input layer + `layers` hidden layers, tanh, output clipped to [-1, 1]."""
    def __init__(self, hidden_size, nb_hidden_layers, input_size=1, output_size=2, activation_fn=nn.Tanh):
        super().__init__()
        self.nb_hidden_layers = nb_hidden_layers
        self.hidden_layers, self.hidden_act_layers = [], []
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.relu_input = activation_fn()
        for layer in range(nb_hidden_layers):
            new_layer = nn.Linear(hidden_size, hidden_size)
            self.hidden_layers.append(new_layer)
            self.hidden_act_layers.append(activation_fn())
            self.register_parameter(f"weights_{layer}", new_layer.weight)
            self.register_parameter(f"bias_{layer}", new_layer.bias)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.relu_input(self.input_layer(x))
        for layer in range(self.nb_hidden_layers):
            out = self.hidden_act_layers[layer](self.hidden_layers[layer](out))
        return torch.clip(self.output_layer(out), min=-1.0, max=1.0)


torch.manual_seed(args.seed)
model = NeuralNet(args.width, args.layers)
n_params = sum(p.numel() for p in model.parameters())


def penalties(controls):
    d = controls[1:] - controls[:-1]
    smooth = nn.MSELoss()(d, torch.zeros_like(d))
    Ωp, Ωs = controls[:, 0], controls[:, 1]
    bnd = (nn.MSELoss()(torch.abs(Ωp[0]), torch.tensor(0.0)) +
           nn.MSELoss()(torch.abs(Ωp[-1]), torch.tensor(1.0)) +
           nn.MSELoss()(torch.abs(Ωs[0]), torch.tensor(1.0)) +
           nn.MSELoss()(torch.abs(Ωs[-1]), torch.tensor(0.0)))
    return smooth, bnd


def objective_term(states):
    final = states[-1]
    if args.objective == "F":
        return 1 - fidelity(final, target_state_rho)
    C = expect_val_dm(final, H0)
    return nn.MSELoss()(C, C_max * torch.ones_like(C))


optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
losses, Cs = [], []
best = (-1.0, None)          # best final stored energy over training
t0 = wallclock.time()
for it in range(args.iters):
    controls = model(time_tensor)
    states = quantum_simulation(controls)
    smooth, bnd = penalties(controls)
    loss = objective_term(states) + args.lam * (smooth + bnd)
    with torch.no_grad():
        C_now = float(torch.real(expect_val_dm(states[-1], H0)))
    Cs.append(C_now)
    losses.append(float(loss.detach()))
    if C_now > best[0]:
        best = (C_now, it)
    if it % 100 == 0:
        print(f"[{tag}] it={it} loss={losses[-1]:.6e} C/Cmax={C_now / C_max:.5f}", flush=True)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
runtime = wallclock.time() - t0

with torch.no_grad():
    controls = model(time_tensor)
    states = quantum_simulation(controls)
    pops = torch.stack([torch.real(torch.diag(s.matrix)) for s in states]).numpy()
    stored = np.real(expect_val_dm(states, H0).numpy())
    smooth, bnd = penalties(controls)
controls = controls.numpy()
Pf = pops[-1]
erg_lb = stored[-1] - np.sum(np.array([ε1, ε2, ε3]) * np.sort(Pf)[::-1])
P_max = np.pi / (2 * C_max)

np.savez(os.path.join(OUT, f"{tag}.npz"), time=time, controls=controls, populations=pops,
         stored_energy=stored, losses=np.array(losses), C_history=np.array(Cs),
         T=T, G21=Γ21, lam=args.lam, layers=args.layers, width=args.width, seed=args.seed)
summary = (
    f"{tag}\nparams={n_params}\n"
    f"P1 = {Pf[0]:.5f}\nP2 = {Pf[1]:.5f}\nP3 = {Pf[2]:.5f}\n"
    f"C/Cmax = {stored[-1] / C_max:.5f}\n"
    f"Ergotropy lower bound / Cmax = {erg_lb / C_max:.5f}\n"
    f"best C/Cmax during training = {best[0] / C_max:.5f} at it={best[1]}\n"
    f"P(tf)/Pmax = {stored[-1] / (time[-1] + 1e-4) / P_max:.4f}\n"
    f"max P2 = {pops[:, 1].max():.4f}\n"
    f"final penalties: smooth={float(smooth):.3e} boundary={float(bnd):.3e}\n"
    f"Omega_p(t0)={controls[0, 0]:.3f} Omega_p(tf)={controls[-1, 0]:.3f} "
    f"Omega_s(t0)={controls[0, 1]:.3f} Omega_s(tf)={controls[-1, 1]:.3f}\n"
    f"wall time = {runtime / 60:.1f} min\n")
print(summary)
open(os.path.join(OUT, f"{tag}.txt"), "w", encoding="utf-8").write(summary)

fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].plot(time, controls[:, 0], label=r"$\Omega_p$"); ax[0].plot(time, controls[:, 1], "--", label=r"$\Omega_s$")
ax[0].set_ylim(-1.1, 1.1); ax[0].legend(frameon=False); ax[0].set_xlabel("t")
for k in range(3):
    ax[1].plot(time, pops[:, k], label=f"P{k + 1}")
ax[1].legend(frameon=False); ax[1].set_xlabel("t")
ax[2].plot(np.array(Cs) / C_max); ax[2].set_ylim(0.0 if Γ21 > 0.1 else 0.95, 1.0)
ax[2].set_xlabel("iteration"); ax[2].set_ylabel("C/Cmax")
fig.suptitle(tag, fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(OUT, f"{tag}.png"), dpi=120)
