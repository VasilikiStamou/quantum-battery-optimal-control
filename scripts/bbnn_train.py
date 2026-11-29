"""
BBNN training: black-box neural network trained through the Lindblad dynamics.

Reproduces the BBNN results of the manuscript:
    Experiment 1 (single protocols, Table 3, Fig. 4)   --T 5 --loss pop, --T 6 --loss erg
    Experiment 2 (duration sweep, Table 4, Figs. 6-8)  --T {5,13,25} --loss pop,
                                                       --T {6,15,30} --loss erg
each for --noise none | weak | strong (Gamma21 = 0, 2.4e-3, 0.24).

Settings (Sec. 3.2 and Table 2 of the manuscript):
    time grid      N = 100 points t_k = k*Dt, Dt = T/100, t_f = T - Dt
    network        1 -> 70 (tanh) -> 4 x [70 (tanh)] -> 2, output clipped to [-1, 1]
                   (20 162 parameters), torch seed 553984
    dynamics       TorchQC lindblad_equation (RK4, step Dt), relaxation operators
                   sigma_12 = |1><2| (rate Gamma21) and sigma_23 = |2><3| (rate Gamma32),
                   pure dephasing |j><j| with (g1, g2, g3) = (2, 1, 1) * Gamma21/6,
                   Gamma32 = 2.21 * Gamma21
    loss           pop: L_F = 1 - P3(t_f);  erg: L_E = (C(t_f) - Cmax)^2
                   + smoothness penalty + STIRAP boundary penalties (lambda = 1)
    optimiser      Adam, lr = 1e-3, 1000 iterations

Outputs: <outdir>/T{T}_{loss}_{noise}.npz  (time, controls, populations, stored energy,
         charging power, loss history), .txt (final numbers), .png (diagnostic plot)

Example:
    python scripts/bbnn_train.py --T 5 --loss pop --noise weak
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
p.add_argument("--T", type=int, required=True, choices=[5, 6, 13, 15, 25, 30])
p.add_argument("--loss", choices=["pop", "erg"], required=True)
p.add_argument("--noise", choices=["none", "weak", "strong"], required=True)
p.add_argument("--iterations", type=int, default=1000, help="Adam iterations (manuscript: 1000)")
p.add_argument("--outdir", default=os.path.join(PKG, "results", "bbnn_main"))
args = p.parse_args()

OUT = args.outdir
os.makedirs(OUT, exist_ok=True)
tag = f"T{args.T}_{args.loss}_{args.noise}"

# ------------------------------------------------------------- settings ----
T, Dt = args.T, args.T / 100          # (5, 0.05), (6, 0.06), (13, 0.13), ..., (30, 0.30)
nb_steps = 100
time = np.arange(0, T, Dt, dtype=np.float32)
time_tensor = torch.from_numpy(time).reshape(len(time), 1)

dims = 3
qubit_states_basis = QuantumState.basis(dims)
initial_state = qubit_states_basis[0]
initial_rho = get_density_matrix(qubit_states_basis[0])
target_state_rho = get_density_matrix(qubit_states_basis[2])

projectors, transitions, _ = basis_operators(dims)
proj1, proj2, proj3 = projectors
trans12, trans13, trans23 = transitions        # |1><2|, |1><3|, |2><3|
trans21 = trans12.dagger()                     # |2><1|
trans32 = trans23.dagger()                     # |3><2|

Γ21 = {"none": 0.0, "weak": 24e-4, "strong": 24e-2}[args.noise]

C_max = 1.915
P_max = np.pi / (2 * C_max)
ε1, ε2, ε3 = 0, 1, C_max

# relaxation (lowering) operators of Eq. (4): |2> -> |1> and |3> -> |2>
relax_21, relax_32 = trans12, trans23


def quantum_simulation(initial_state, u_pred, Γ21):
    Γ32 = 2.21 * Γ21
    γ2, γ1, γ3 = Γ21 / 6, 2 * (Γ21 / 6), Γ21 / 6
    Ωp_pred = u_pred[:, 0].reshape(len(time), 1, 1).repeat(1, dims, dims)
    Ωs_pred = u_pred[:, 1].reshape(len(time), 1, 1).repeat(1, dims, dims)
    H1 = (trans12 + trans21)
    H2 = (trans23 + trans32)
    H = (Ωp_pred / 2) * H1 + (Ωs_pred / 2) * H2
    hamiltonian = DynamicOperator(dims, H.matrix)
    jump_operators = [relax_21, relax_32, proj2, proj1, proj3]
    damp_rates = [Γ21, Γ32, γ2, γ1, γ3]
    _, density_states = lindblad_equation(initial_rho, hamiltonian, time, Dt, jump_operators, damp_rates)
    return density_states


max_control = 1.


class NeuralNet(nn.Module):
    def __init__(self, hidden_size=70, nb_hidden_layers=4, input_size=1, output_size=2, activation_fn=nn.Tanh):
        super(NeuralNet, self).__init__()
        self.nb_hidden_layers = nb_hidden_layers
        self.hidden_layers = []
        self.hidden_act_layers = []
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
        out = self.output_layer(out)
        return torch.clip(input=out, min=-max_control, max=max_control)


def criterion_custom(states, controls):
    H0 = (ε1 * proj1 + ε2 * proj2 + ε3 * proj3)
    final_state = states[-1]
    if args.loss == "pop":
        obj = 1 - fidelity(final_state, target_state_rho)
    else:
        final_stored_energy = expect_val_dm(final_state, H0)
        obj = nn.MSELoss()(final_stored_energy, ε3 * torch.ones_like(final_stored_energy))
    controls_diff = controls[1:] - controls[:-1]
    controls_diff_loss = nn.MSELoss()(controls_diff, torch.zeros_like(controls_diff))
    Ωp, Ωs = controls[:, 0], controls[:, 1]
    boundary_loss = (
        nn.MSELoss()(torch.abs(Ωp[0]), torch.tensor(0.0)) +
        nn.MSELoss()(torch.abs(Ωp[-1]), torch.tensor(1.0)) +
        nn.MSELoss()(torch.abs(Ωs[0]), torch.tensor(1.0)) +
        nn.MSELoss()(torch.abs(Ωs[-1]), torch.tensor(0.0))
    )
    return obj + controls_diff_loss + boundary_loss


def training(lr, max_iterations, Γ21):
    torch.manual_seed(553984)
    model = NeuralNet(hidden_size=70, nb_hidden_layers=4, input_size=1, output_size=2)
    controls = model(time_tensor)
    losses = []
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for it in range(max_iterations):
        controls = model(time_tensor)
        states = quantum_simulation(initial_state, controls, Γ21)
        loss = criterion_custom(states, controls)
        losses.append(float(loss.detach().numpy()))
        if it % 100 == 0:
            print(f"[{tag}] Epoch = {it}, Loss = {losses[-1]}", flush=True)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        controls = model(time_tensor)
        states = quantum_simulation(initial_state, controls, Γ21)
    populations = torch.stack([torch.real(torch.diag(s.matrix)) for s in states]).numpy()
    H0 = (ε1 * proj1 + ε2 * proj2 + ε3 * proj3)
    stored = np.real(expect_val_dm(states, H0).numpy())
    return controls.detach().numpy(), stored, populations, np.array(losses)


t0 = wallclock.time()
controls, stored, populations, losses = training(1e-3, args.iterations, Γ21)
runtime = wallclock.time() - t0

charging_power = stored / (time + 1e-4)
P_fin = populations[-1]
erg_lb = stored[-1] - np.sum(np.array([ε1, ε2, ε3]) * np.sort(P_fin)[::-1])

np.savez(os.path.join(OUT, f"{tag}.npz"), time=time, controls=controls, populations=populations,
         stored_energy=stored, charging_power=charging_power, losses=losses, G21=Γ21, T=T, Dt=Dt)

summary = (
    f"T={T} Dt={Dt} loss={args.loss} noise={args.noise} G21={Γ21} iterations={args.iterations}\n"
    f"P1 = {P_fin[0]:.4f}\nP2 = {P_fin[1]:.4f}\nP3 = {P_fin[2]:.4f}\n"
    f"Final stored energy C = {stored[-1]:.8f}  (C/Cmax = {stored[-1] / C_max:.5f})\n"
    f"Ergotropy lower bound / Cmax = {erg_lb / C_max:.5f}\n"
    f"Final charging power = {charging_power[-1]:.4f} (P/Pmax = {charging_power[-1] / P_max:.4f})\n"
    f"max P2 = {populations[:, 1].max():.4f}\n"
    f"final loss = {losses[-1]:.6e}\n"
    f"Omega_p(t0)={controls[0, 0]:.4f} Omega_p(tf)={controls[-1, 0]:.4f} "
    f"Omega_s(t0)={controls[0, 1]:.4f} Omega_s(tf)={controls[-1, 1]:.4f}\n"
    f"training wall time = {runtime / 60:.1f} min\n"
)
print(summary)
open(os.path.join(OUT, f"{tag}.txt"), "w", encoding="utf-8").write(summary)

# ---------------------------------------------------- diagnostic figure ----
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "xtick.direction": "in", "ytick.direction": "in"})
fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
ax[0, 0].plot(time, controls[:, 0], lw=1.2, label=r"$\Omega_p$")
ax[0, 0].plot(time, controls[:, 1], "--", lw=1.2, label=r"$\Omega_s$")
ax[0, 0].set_ylim(-1.1, 1.1); ax[0, 0].set_ylabel(r"$\Omega/\Omega_{\max}$"); ax[0, 0].legend(frameon=False)
ax[0, 1].plot(time, stored / C_max, lw=1.2); ax[0, 1].set_ylabel(r"$\mathcal{C}(t)/\mathcal{C}_{\max}$")
ax[1, 0].plot(time, charging_power / P_max, lw=1.2); ax[1, 0].set_ylabel(r"$\mathcal{P}(t)/\mathcal{P}_{\max}$")
for k, lab in enumerate([r"$P_1$", r"$P_2$", r"$P_3$"]):
    ax[1, 1].plot(time, populations[:, k], lw=1.2, label=lab)
ax[1, 1].set_ylabel("Populations"); ax[1, 1].legend(frameon=False)
for a, l in zip(ax.flat, "abcd"):
    a.text(0.98, 0.92, f"({l})", transform=a.transAxes, ha="right")
for a in ax[1]:
    a.set_xlabel(r"$\Omega_{\max} t$")
fig.suptitle(f"T={T}, loss={args.loss}, noise={args.noise}", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"{tag}.png"), dpi=150)
