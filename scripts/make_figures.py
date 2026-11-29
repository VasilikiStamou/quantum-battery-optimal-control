"""
Figures 4-8 of the manuscript from the saved optimisation results.

    Fig. 4  bbnn_T5_noiseless.pdf          <data>/bbnn_main/T5_pop_none.npz
    Fig. 5  slsqp_T5p3_H5_weak.pdf         <data>/slsqp/T5p3_H5_weak.npz
    Fig. 6  sweep_T05.pdf ... sweep_T30.pdf <data>/bbnn_main/T{5,6,13,15,25,30}_*.npz
    Fig. 7  dyn_T05_noiseless.pdf, dyn_T25_noiseless.pdf   <data>/bbnn_main/T{5,25}_pop_none.npz
    Fig. 8  summary_vs_T.pdf               bbnn_main + slsqp + results/stirap/stirap_baseline.csv

(Fig. 3 is written by stirap_reference.py; Figs. 1 and 2 are TikZ drawings in the manuscript.)

Example:
    python scripts/make_figures.py                   # from the shipped reference_results
    python scripts/make_figures.py --data results    # from your own re-run
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(PKG, "reference_results"),
                help="folder containing bbnn_main/ and slsqp/ (default: reference_results)")
ap.add_argument("--stirap", default=os.path.join(PKG, "results", "stirap", "stirap_baseline.csv"),
                help="STIRAP curves written by stirap_reference.py")
ap.add_argument("--figdir", default=os.path.join(PKG, "figures"))
cli = ap.parse_args()

FIG = cli.figdir
os.makedirs(FIG, exist_ok=True)
SW = os.path.join(cli.data, "bbnn_main")
SL = os.path.join(cli.data, "slsqp")
CSV = cli.stirap

C_MAX = 1.915
P_MAX = np.pi / (2 * C_MAX)
T_STAR = np.sqrt(2) * np.pi
# resonant constant pulse switched off at its optimum (resonant_reference.py)
RES_CEIL = {0.0: 1.0, 24e-4: 0.99387, 24e-2: 0.57362}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 10,
    "legend.fontsize": 8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "mathtext.fontset": "cm",
})
NOISE = [("none", 0.0, r"$\Gamma_{21}=0$", "#c0392b", "-"),
         ("weak", 24e-4, r"$\Gamma_{21}=2.4\times10^{-3}$", "#1f5fa8", "--"),
         ("strong", 24e-2, r"$\Gamma_{21}=2.4\times10^{-1}$", "#222222", "-.")]


def four_panel(t, op, os_, C, pops, fname):
    """(a) controls, (b) C/Cmax, (c) P/Pmax, (d) populations."""
    P = C / (t + 1e-4)
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.3), sharex=True)
    ax[0, 0].plot(t, op, lw=1.4, color="#1f5fa8", label=r"$\Omega_p$")
    ax[0, 0].plot(t, os_, "--", lw=1.4, color="#c0392b", label=r"$\Omega_s$")
    ax[0, 0].set_ylim(-1.12, 1.12)
    ax[0, 0].set_ylabel(r"$\Omega/\Omega_{\max}$")
    ax[0, 0].legend(frameon=False, loc="upper right", ncol=2)
    ax[0, 1].plot(t, C / C_MAX, lw=1.4, color="k")
    ax[0, 1].set_ylabel(r"$\mathcal{C}(t)/\mathcal{C}_{\max}$")
    ax[1, 0].plot(t, P / P_MAX, lw=1.4, color="k")
    ax[1, 0].set_ylabel(r"$\mathcal{P}(t)/\mathcal{P}_{\max}$")
    for k, (lab, col) in enumerate(zip([r"$P_1$", r"$P_2$", r"$P_3$"], ["#1f5fa8", "#e67e22", "#27ae60"])):
        ax[1, 1].plot(t, pops[:, k], lw=1.4, color=col, label=lab)
    ax[1, 1].set_ylabel("Populations")
    ax[1, 1].legend(frameon=False, loc="center left")
    for a, l, xy in zip(ax.flat, "abcd", [(0.03, 0.88), (0.03, 0.88), (0.03, 0.88), (0.90, 0.50)]):
        a.text(*xy, f"({l})", transform=a.transAxes)
    for a in ax[1]:
        a.set_xlabel(r"$\Omega_{\max}t$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


# ---------------------------------------------- Fig. 4: BBNN, T=5, noiseless --
d = np.load(os.path.join(SW, "T5_pop_none.npz"))
four_panel(d["time"], d["controls"][:, 0], d["controls"][:, 1], d["stored_energy"],
           d["populations"], "bbnn_T5_noiseless.pdf")

# ----------------------------------- Fig. 5: SLSQP, T=5.3, H=5, weak noise ----
d = np.load(os.path.join(SL, "T5p3_H5_weak.npz"))
four_panel(d["time"], d["omega_p"], d["omega_s"], d["stored_energy"], d["populations"],
           "slsqp_T5p3_H5_weak.pdf")

# ------------------------------------------------ Fig. 6: duration sweep -----
SWEEP = [(5, "pop"), (6, "erg"), (13, "pop"), (15, "erg"), (25, "pop"), (30, "erg")]
for T, loss in SWEEP:
    fig, (aE, aP) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    for key, G, lab, col, ls in NOISE:
        d = np.load(os.path.join(SW, f"T{T}_{loss}_{key}.npz"))
        t, C = d["time"], d["stored_energy"]
        aE.plot(t, C / C_MAX, ls, color=col, lw=1.3, label=lab)
        aP.plot(t, C / (t + 1e-4) / P_MAX, ls, color=col, lw=1.3)
    aE.set_ylabel(r"$\mathcal{C}(t)/\mathcal{C}_{\max}$")
    aP.set_ylabel(r"$\mathcal{P}(t)/\mathcal{P}_{\max}$")
    aP.set_xlabel(r"$\Omega_{\max}t$")
    aE.set_ylim(-0.03, 1.05)
    aP.set_ylim(bottom=0)
    if T == 5:
        aE.legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"sweep_T{T:02d}.pdf"))
    plt.close(fig)

# ------------------------------- Fig. 7: noiseless dynamics, T=5 and T=25 -----
for T in (5, 25):
    d = np.load(os.path.join(SW, f"T{T}_pop_none.npz"))
    t, u, pops = d["time"], d["controls"], d["populations"]
    fig, (aPop, aC) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    for k, (lab, col) in enumerate(zip([r"$P_1$", r"$P_2$", r"$P_3$"], ["#1f5fa8", "#e67e22", "#27ae60"])):
        aPop.plot(t, pops[:, k], lw=1.3, color=col, label=lab)
    aPop.set_ylabel("Populations")
    aPop.legend(frameon=False, loc="center right", fontsize=7)
    aC.plot(t, u[:, 0], lw=1.3, color="#1f5fa8", label=r"$\Omega_p$")
    aC.plot(t, u[:, 1], "--", lw=1.3, color="#c0392b", label=r"$\Omega_s$")
    aC.set_ylim(-1.12, 1.12)
    aC.set_ylabel(r"$\Omega/\Omega_{\max}$")
    aC.set_xlabel(r"$\Omega_{\max}t$")
    aC.legend(frameon=False, loc="upper right", ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"dyn_T{T:02d}_noiseless.pdf"))
    plt.close(fig)

# ---------------------- Fig. 8: final stored energy versus duration ----------
stirap = np.loadtxt(CSV, delimiter=",", skiprows=1)
fig, ax = plt.subplots(figsize=(4.6, 3.1))
for key, G, lab, col, ls in NOISE:
    m = np.isclose(stirap[:, 0], G)
    tau, C = stirap[m, 1], stirap[m, 2]
    sel = (tau >= 3) & (tau <= 35)
    ax.plot(tau[sel], C[sel] / C_MAX, ls, color=col, lw=1.0, alpha=0.55)
    ax.axhline(RES_CEIL[G], color=col, lw=0.8, ls=":")
    r = []
    for T, loss in SWEEP:
        r.append(np.load(os.path.join(SW, f"T{T}_{loss}_{key}.npz"))["stored_energy"][-1] / C_MAX)
    ax.plot([T for T, _ in SWEEP], r, "o", ms=4.5, color=col, mfc=col if key != "weak" else "white",
            mew=1.2, label=lab)
for key, G in (("none", 0.0), ("weak", 24e-4)):
    vals = []
    for T, H in ((4.5, 3), (4.9, 5), (5.3, 5)):
        tag = f"T{T:g}_H{H}_{key}".replace(".", "p")
        vals.append((T, np.load(os.path.join(SL, tag + ".npz"))["stored_energy"][-1] / C_MAX))
    col = NOISE[0][3] if G == 0 else NOISE[1][3]
    ax.plot(*zip(*vals), "s", ms=4.5, color=col, mfc="none", mew=1.0)
ax.axvline(T_STAR, color="0.55", lw=0.8, ls=":")
ax.set_xlabel(r"$\Omega_{\max}T$")
ax.set_ylabel(r"$\mathcal{C}(t_{\mathrm{f}})/\mathcal{C}_{\max}$")
ax.set_xlim(3, 32)
ax.set_ylim(0.2, 1.04)
from matplotlib.lines import Line2D
extra = [Line2D([], [], color="0.3", marker="o", ls="none", ms=4.5, label="BBNN"),
         Line2D([], [], color="0.3", marker="s", mfc="none", ls="none", ms=4.5, label="SLSQP"),
         Line2D([], [], color="0.3", lw=1.0, alpha=0.55, label="STIRAP ramp"),
         Line2D([], [], color="0.3", lw=0.8, ls=":", label="resonant pulse")]
h, l = ax.get_legend_handles_labels()
ax.legend(h + extra, l + [e.get_label() for e in extra], frameon=False, fontsize=7,
          loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "summary_vs_T.pdf"))
plt.close(fig)
print("figures written to", os.path.normpath(FIG))
