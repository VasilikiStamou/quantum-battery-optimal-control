"""
Check every number of the manuscript's results against the output files of this package.

All entries of Tables 3, 4 and 5 and the quantitative statements of the abstract and of
Secs. 4-6 are recomputed from the result files and compared with the value printed in the
manuscript, to the printed precision (|computed - printed| <= half a unit of the last printed
digit) or, for approximate statements ("t ~ 4.7", "about 0.3"), to the tolerance noted in the
report. The manuscript values are typed in below, next to the place where they appear.

Inputs
    --data   folder with bbnn_main/, bbnn_hyper/, slsqp/      (default: reference_results)
    --quick  folder with stirap/ and reference/ written by
             stirap_reference.py, resonant_reference.py, exact_ergotropy.py,
             solver_crosscheck.py                             (default: results)
Output
    <quick>/verification_report.md and a summary on stdout; exit code 1 if any check fails.

Example:
    python scripts/paper_numbers.py                         # shipped optimisation results
    python scripts/paper_numbers.py --data results          # your own re-run
"""
import argparse
import csv
import os
import sys

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(PKG, "reference_results"))
ap.add_argument("--quick", default=os.path.join(PKG, "results"))
cli = ap.parse_args()

C_MAX = 1.915
P_MAX = np.pi / (2 * C_MAX)
T_STAR = np.sqrt(2) * np.pi
EPS = np.array([0.0, 1.0, 1.915])
NOISES = ("none", "weak", "strong")
G_OF = {"none": 0.0, "weak": 24e-4, "strong": 24e-2}

# ------------------------------------------------------------ load files ----
def npz(*parts):
    return np.load(os.path.join(cli.data, *parts))


def read_csv(*parts):
    with open(os.path.join(cli.quick, *parts), newline="") as f:
        return list(csv.DictReader(f))


SWEEP = [(5, "pop"), (6, "erg"), (13, "pop"), (15, "erg"), (25, "pop"), (30, "erg")]
main = {(T, n): npz("bbnn_main", f"T{T}_{l}_{n}.npz") for T, l in SWEEP for n in NOISES}
SL_CASES = [(4.5, 3), (4.9, 5), (5.3, 5)]
sl = {(T, n): npz("slsqp", f"T{T:g}_H{H}_{n}.npz".replace(".", "p", 1)) for T, H in SL_CASES
      for n in ("none", "weak")}


def hyper(T, L, W, obj, lam, seed=553984, G="0p0024"):
    return npz("bbnn_hyper", f"T{T}_L{L}x{W}_{obj}_lam{lam}_it1000_lr0p001_s{seed}_G{G}.npz")


stirap_pts = {(float(r["Gamma21"]), round(float(r["Omega0_tau"]), 4)): {k: float(v) for k, v in r.items()}
              for r in read_csv("stirap", "stirap_points.csv")}
stirap_sum = {float(r["Gamma21"]): {k: float(v) for k, v in r.items()}
              for r in read_csv("stirap", "stirap_summary.csv")}
reson = {float(r["Gamma21"]): {k: float(v) for k, v in r.items()}
         for r in read_csv("reference", "resonant_reference.csv")}
ergo = {r["run"]: {k: (float(v) if k not in ("run", "loss", "noise") else v) for k, v in r.items()}
        for r in read_csv("reference", "exact_ergotropy.csv")}
xchk = read_csv("reference", "solver_crosscheck.csv")


def st(G, tau):
    return stirap_pts[(G, round(tau, 4))]


# ------------------------------------------------------- derived values ----
def r_of(d):
    return float(d["stored_energy"][-1]) / C_MAX


def pops_f(d):
    return np.asarray(d["populations"])[-1]


def elb(d):
    P = pops_f(d)
    return (float(d["stored_energy"][-1]) - float(EPS @ np.sort(P)[::-1])) / C_MAX


def maxP2(d):
    return float(np.max(np.asarray(d["populations"])[:, 1]))


def ppmax(d):
    t = np.asarray(d["time"])
    return float(d["stored_energy"][-1]) / (float(t[-1]) + 1e-4) / P_MAX


def n_params(L, W):
    return (1 * W + W) + L * (W * W + W) + (W * 2 + 2)


# --------------------------------------------------------------- checks ----
results = []


PASS, LAST, FAIL = "PASS", "LAST-DIGIT", "FAIL"


def chk(where, what, value, printed, dec=None, tol=None):
    """PASS if |value - printed| <= tol, with tol = 0.5 * 10**-dec (correct rounding) by default.

    LAST-DIGIT if a printed value with `dec` decimals is off by exactly one unit in its last
    digit (typically a value rounded twice, e.g. 0.45047 -> 0.4505 -> 0.451): the computation
    is reproduced, but the manuscript entry should read round(value, dec). FAIL otherwise.
    """
    explicit = tol is not None
    if tol is None:
        tol = 0.5 * 10.0 ** (-dec)
    if abs(value - printed) <= tol + 1e-12:
        status = PASS
    elif not explicit and abs(value - printed) <= 2 * tol + 1e-12:
        status = LAST
    else:
        status = FAIL
    shown = f"{printed:g} (+/-{tol:.2g})"
    if status == LAST:
        shown += f"; correctly rounded: {value:.{dec}f}"
    results.append((where, what, f"{value:.6g}", shown, status))


def cond(where, what, value_str, claim, ok):
    results.append((where, what, value_str, claim, PASS if ok else FAIL))


def at_least(value, bound, dec):
    """'value >= bound' at the printed precision of bound."""
    return value >= bound - 0.5 * 10.0 ** (-dec) - 1e-12


# ===================================================== Table 3 (tab:single)
W = "Table 3"
rows_none = [("BBNN L_F, T=5", main[(5, "none")], (1.0000, 1.0000, 0.0000, 0.0000, 1.0000, 0.498)),
             ("BBNN L_E, T=6", main[(6, "none")], (0.9983, 0.9966, 0.0005, 0.0024, 0.9971, 0.473)),
             ("SLSQP H=3, T=4.5", sl[(4.5, "none")], (1.0000, 1.0000, 0.0000, 0.0000, 1.0000, 0.532)),
             ("SLSQP H=5, T=4.9", sl[(4.9, "none")], (1.0000, 1.0000, 0.0000, 0.0000, 1.0000, 0.538)),
             ("SLSQP H=5, T=5.3", sl[(5.3, "none")], (1.0000, 1.0000, 0.0000, 0.0000, 1.0000, 0.535))]
rows_weak = [("BBNN L_F, T=5", main[(5, "weak")], (0.9931, 0.9859, 0.0032, 0.0076, 0.9891, 0.497)),
             ("BBNN L_E, T=6", main[(6, "weak")], (0.9912, 0.9820, 0.0044, 0.0093, 0.9863, 0.472)),
             ("SLSQP H=3, T=4.5", sl[(4.5, "weak")], (0.9940, 0.9876, 0.0027, 0.0069, 0.9904, 0.534)),
             ("SLSQP H=5, T=4.9", sl[(4.9, "weak")], (0.9940, 0.9876, 0.0027, 0.0069, 0.9904, 0.528)),
             ("SLSQP H=5, T=5.3", sl[(5.3, "weak")], (0.9939, 0.9875, 0.0028, 0.0069, 0.9903, 0.529))]
for block, rows in (("no decoherence", rows_none), ("weak noise", rows_weak)):
    for name, d, (r, e, p1, p2, p3, m2) in rows:
        P = pops_f(d)
        chk(W, f"{block}, {name}: C/Cmax", r_of(d), r, 4)
        chk(W, f"{block}, {name}: E_lb/Cmax", elb(d), e, 4)
        for k, v in enumerate((p1, p2, p3)):
            chk(W, f"{block}, {name}: P{k + 1}", float(P[k]), v, 4)
        chk(W, f"{block}, {name}: max P2", maxP2(d), m2, 3)
for G, block, vals in ((0.0, "no decoherence", (4.44, 1.0000, 1.0000, 0.0000, 0.0000, 1.0000, 0.500)),
                       (24e-4, "weak noise", (4.44, 0.9939, 0.9874, 0.0030, 0.0066, 0.9904, 0.500))):
    R = reson[G]
    t, r, e, p1, p2, p3, m2 = vals
    chk(W, f"{block}, resonant pulse: t_opt", R["t_opt"], t, 2)
    chk(W, f"{block}, resonant pulse: C/Cmax", R["C_over_Cmax"], r, 4)
    chk(W, f"{block}, resonant pulse: E_lb/Cmax", R["Elb_over_Cmax"], e, 4)
    for k, v in enumerate((p1, p2, p3)):
        chk(W, f"{block}, resonant pulse: P{k + 1}", R[f"P{k + 1}"], v, 4)
    chk(W, f"{block}, resonant pulse: max P2", R["max_P2"], m2, 3)
for G, lab in ((0.0, "Gamma21=0"), (24e-4, "weak noise")):
    for tau, (r, p3, m2) in {5.0: {0.0: (0.482, 0.054, 0.820), 24e-4: (0.480, 0.054, 0.817)}[G],
                             6.0: {0.0: (0.560, 0.102, 0.876), 24e-4: (0.557, 0.101, 0.874)}[G]}.items():
        s = st(G, tau)
        chk(W, f"STIRAP {lab}, T={tau:g}: C/Cmax", s["C_over_Cmax"], r, 3)
        chk(W, f"STIRAP {lab}, T={tau:g}: P3", s["P3"], p3, 3)
        chk(W, f"STIRAP {lab}, T={tau:g}: max P2", s["max_P2"], m2, 3)

# ===================================================== Table 4 (tab:sweep)
W = "Table 4"
TAB4 = {5: [(1.0000, 0.482, 0.498), (0.9931, 0.480, 0.497), (0.5654, 0.325, 0.456)],
        6: [(0.9983, 0.560, 0.473), (0.9912, 0.557, 0.472), (0.5733, 0.360, 0.455)],
        13: [(1.0000, 0.775, 0.178), (0.9904, 0.757, 0.464), (0.4836, 0.272, 0.539)],
        15: [(0.9996, 0.899, 0.150), (0.9787, 0.873, 0.303), (0.4738, 0.261, 0.450)],
        25: [(1.0000, 0.996, 0.098), (0.9847, 0.949, 0.363), (0.5709, 0.259, 0.456)],
        30: [(0.9995, 1.000, 0.063), (0.9702, 0.942, 0.171), (0.4391, 0.256, 0.652)]}
TAB4_P = {"none": (0.472, 0.392, 0.181, 0.157, 0.094, 0.079),
          "weak": (0.468, 0.390, 0.180, 0.154, 0.093, 0.076),
          "strong": (0.267, 0.225, 0.088, 0.074, 0.054, 0.035)}
for T, _ in SWEEP:
    for n, (r, rs, m2) in zip(NOISES, TAB4[T]):
        d = main[(T, n)]
        chk(W, f"T={T}, {n}: r", r_of(d), r, 4)
        chk(W, f"T={T}, {n}: r_STIRAP", st(G_OF[n], float(T))["C_over_Cmax"], rs, 3)
        chk(W, f"T={T}, {n}: max P2", maxP2(d), m2, 3)
for n in NOISES:
    for (T, _), v in zip(SWEEP, TAB4_P[n]):
        chk(W, f"P(t_f)/Pmax, T={T}, {n}", ppmax(main[(T, n)]), v, 3)
for G, v in ((0.0, 1.0), (24e-4, 0.9939), (24e-2, 0.5736)):
    chk(W, f"caption: resonant reference r, Gamma21={G:g}", reson[G]["C_over_Cmax"], v, 4)

# ===================================================== Table 5 (tab:hyper)
W = "Table 5"
main_r = {5: r_of(main[(5, "weak")]), 6: r_of(main[(6, "weak")]), 13: r_of(main[(13, "weak")]),
          15: r_of(main[(15, "weak")]), 25: r_of(main[(25, "weak")]), 30: r_of(main[(30, "weak")])}
TAB5 = [  # (T, L, W, obj, lam, seed, G, printed r, printed r_lambda=1, printed #params or None)
    (5, 2, 32, "F", "1", 553984, "0p0024", 0.99297, 0.99311, 2242),
    (5, 2, 70, "F", "1", 553984, "0p0024", 0.99305, 0.99311, 10222),
    (5, 4, 128, "F", "1", 553984, "0p0024", 0.99298, 0.99311, 66562),
    (5, 6, 70, "F", "1", 553984, "0p0024", 0.99313, 0.99311, 30102),
    (5, 4, 70, "F", "0p1", 553984, "0p0024", 0.99375, 0.99311, None),
    (5, 4, 70, "F", "0p01", 553984, "0p0024", 0.99386, 0.99311, None),
    (5, 4, 70, "F", "0", 553984, "0p0024", 0.96359, 0.99311, None),
    (6, 4, 70, "E", "0p1", 553984, "0p0024", 0.99151, 0.99119, None),
    (6, 4, 70, "E", "0p01", 553984, "0p0024", 0.99376, 0.99119, None),
    (6, 4, 70, "E", "0", 553984, "0p0024", 0.99361, 0.99119, None),
    (13, 4, 70, "F", "0p01", 553984, "0p0024", 0.99239, 0.99039, None),
    (15, 4, 70, "E", "0p01", 553984, "0p0024", 0.98217, 0.97867, None),
    (25, 4, 70, "F", "0p01", 553984, "0p0024", 0.98529, 0.98474, None),
    (30, 4, 70, "E", "0p01", 553984, "0p0024", 0.97961, 0.97025, None),
    (13, 4, 70, "F", "0p01", 553984, "0p24", 0.45078, 0.48360, None),
    (30, 4, 70, "E", "0p01", 553984, "0p24", 0.43883, 0.43910, None),
    (30, 4, 70, "E", "1", 1, "0p0024", 0.96862, 0.97025, None),
    (30, 4, 70, "E", "1", 2, "0p0024", 0.96147, 0.97025, None),
]
for T, L, Wd, obj, lam, seed, G, r, r1, npar in TAB5:
    d = hyper(T, L, Wd, obj, lam, seed, G)
    lab = f"T={T}, {L}x{Wd}, {obj}, lambda={lam.replace('p', '.')}, seed={seed}, G21={G.replace('p', '.')}"
    chk(W, f"{lab}: r", r_of(d), r, 5)
    ref = r_of(main[(T, "strong" if G == "0p24" else "weak")])
    chk(W, f"{lab}: r_lambda=1 (main run)", ref, r1, 5)
    if npar is not None:
        chk(W, f"{L} layers x {Wd}: number of parameters", n_params(L, Wd), npar, 0)

# ============================================================ text checks
W = "Sec. 2-4"
chk(W, "T* = sqrt(2) pi / Omega_max", T_STAR, 4.44, 2)
chk(W, "P_max = pi / (2 Cmax)", P_MAX, 0.820, 3)
chk(W, "Gamma32 = 2.21 Gamma21 (strong noise) = 0.53", 2.21 * 0.24, 0.53, 2)
chk(W, "BBNN network: 20 162 parameters", n_params(4, 70), 20162, 0)
chk(W, "Fourier H=3: 2(2H+1) = 14 coefficients", 2 * (2 * 3 + 1), 14, 0)
chk(W, "Fourier H=5: 22 coefficients", 2 * (2 * 5 + 1), 22, 0)
const = [float(r["max_abs_dP"]) for r in xchk if r["test"] == "B" and r["case"].startswith("resonant")]
ramps = [float(r["max_abs_dP"]) for r in xchk if r["test"] == "B" and r["case"].startswith("STIRAP")]
cond(W, "TorchQC vs QuTiP, constant fields: agree to within 3e-7", f"max {max(const):.2g}", "<= 3e-7",
     max(const) <= 3.05e-7)
cond(W, "TorchQC vs QuTiP, linear ramps (N=100): agree to within 5e-3", f"max {max(ramps):.2g}", "<= 5e-3",
     max(ramps) <= 5e-3)
fa1 = [r for r in xchk if r["test"] == "A" and "|1>" in r["case"]][0]
fa3 = [r for r in xchk if r["test"] == "A" and "|3>" in r["case"]][0]
cond(W, "no driving: |1><1| unchanged (both solvers)",
     f"P1 = {float(fa1['P1_torchqc']):.6f} / {float(fa1['P1_qutip']):.6f}", "P1 = 1",
     abs(float(fa1["P1_torchqc"]) - 1) < 1e-9 and abs(float(fa1["P1_qutip"]) - 1) < 1e-9)
cond(W, "no driving: full battery relaxes to the empty state (both solvers)",
     f"P1(25) = {float(fa3['P1_torchqc']):.4f} / {float(fa3['P1_qutip']):.4f}, P3 ~ 0",
     "P1 -> 1, P3 -> 0",
     float(fa3["P1_torchqc"]) > 0.99 and float(fa3["P1_qutip"]) > 0.99 and float(fa3["P3_torchqc"]) < 1e-4)

W = "Abstract / Sec. 6"
d5 = main[(5, "none")]
cond(W, "BBNN T=5, no noise: P3 > 0.9999", f"{pops_f(d5)[2]:.6f}", "> 0.9999", pops_f(d5)[2] > 0.9999)
cond(W, "SLSQP T=4.5, no noise: C/Cmax > 0.99999", f"{r_of(sl[(4.5, 'none')]):.7f}", "> 0.99999",
     r_of(sl[(4.5, "none")]) > 0.99999)
chk(W, "STIRAP stores 48 % at T=5 (lower end)", 100 * st(0.0, 5.0)["C_over_Cmax"], 48, 0)
chk(W, "STIRAP stores 56 % at T=6 (upper end)", 100 * st(0.0, 6.0)["C_over_Cmax"], 56, 0)
chk(W, "STIRAP needs T >~ 18.5 to exceed 99 %", stirap_sum[0.0]["first_tau_C_ge_0.99"], 18.5, tol=0.1)
chk(W, "SLSQP weak noise stores 99.40 %", 100 * r_of(sl[(4.5, "weak")]), 99.40, 2)
chk(W, "BBNN weak noise 99.1 % (T=6)", 100 * r_of(main[(6, "weak")]), 99.1, 1)
chk(W, "BBNN weak noise 99.3 % (T=5)", 100 * r_of(main[(5, "weak")]), 99.3, 1)
chk(W, "resonant pulse weak noise 99.39 %", 100 * reson[24e-4]["C_over_Cmax"], 99.39, 2)
chk(W, "STIRAP weak noise never exceeds 96.3 %", 100 * stirap_sum[24e-4]["max_C_over_Cmax"], 96.3, 1)
best_strong = max([r_of(main[(T, "strong")]) for T, _ in SWEEP] + [reson[0.24]["C_over_Cmax"]])
chk(W, "strong noise: no protocol stores more than 57 %", 100 * best_strong, 57, 0)
eoc = [ergo[f"T{T}_{l}_strong"]["E_over_C"] for T, l in SWEEP]
eoc_res = reson[0.24]["E_over_Cmax"] / reson[0.24]["C_over_Cmax"]
cond(W, "strong noise: at most about half of the stored energy is extractable",
     f"max E/C = {max(eoc + [eoc_res]):.3f}", "~ 0.5 (<= 0.55)", max(eoc + [eoc_res]) <= 0.555)
chk(W, "max P2 falls from 0.50 (T=5) ...", maxP2(main[(5, "none")]), 0.50, 2)
chk(W, "... to 0.06 (T=30)", maxP2(main[(30, "none")]), 0.06, 2)
chk(W, "weak noise: slower transfer costs up to 2.4 % vs resonant reference",
    100 * (reson[24e-4]["C_over_Cmax"] - min(r_of(main[(T, "weak")]) for T, _ in SWEEP)), 2.4, 1)
opt_weak = [r_of(main[(5, "weak")]), r_of(main[(6, "weak")])] + [r_of(sl[(T, "weak")]) for T, _ in SL_CASES]
chk(W, "optimised protocols, weak noise: 99.1 % (lower end)", 100 * min(opt_weak), 99.1, 1)
chk(W, "optimised protocols, weak noise: 99.4 % (upper end)", 100 * max(opt_weak), 99.4, 1)

W = "Sec. 5.1"
chk(W, "STIRAP, no noise: 42 % at tau = T*", 100 * st(0.0, T_STAR)["C_over_Cmax"], 42, 0)
chk(W, "STIRAP, no noise: average power peaks at P/Pmax ~ 0.23", stirap_sum[0.0]["max_P_over_Pmax"], 0.23, 2)
chk(W, "... near Omega0 tau ~ 5", stirap_sum[0.0]["tau_at_max_P"], 5, tol=0.5)
cond(W, "... where the battery is less than half charged", f"{stirap_sum[0.0]['C_over_Cmax_at_max_P']:.3f}",
     "< 0.5", stirap_sum[0.0]["C_over_Cmax_at_max_P"] < 0.5)
chk(W, "STIRAP, weak: maximum C/Cmax = 0.963", stirap_sum[24e-4]["max_C_over_Cmax"], 0.963, 3)
chk(W, "... at Omega0 tau ~ 20", stirap_sum[24e-4]["tau_at_max_C"], 20, tol=1.0)
chk(W, "STIRAP, weak: 0.95 at tau = 25", st(24e-4, 25.0)["C_over_Cmax"], 0.95, 2)
chk(W, "STIRAP, weak: 0.94 at tau = 30", st(24e-4, 30.0)["C_over_Cmax"], 0.94, 2)
chk(W, "STIRAP, weak: 0.82 at tau = 100", st(24e-4, 100.0)["C_over_Cmax"], 0.82, 2)
chk(W, "STIRAP, strong: never more than 37 %", 100 * stirap_sum[0.24]["max_C_over_Cmax"], 37, 0)
chk(W, "... at Omega0 tau ~ 6.8", stirap_sum[0.24]["tau_at_max_C"], 6.8, tol=0.1)
chk(W, "STIRAP, strong: long ramps approach C/Cmax ~ 0.25", stirap_sum[0.24]["C_over_Cmax_at_tau_1000"], 0.25, 2)
cond(W, "STIRAP, strong: P/Pmax <= 0.155", f"{stirap_sum[0.24]['max_P_over_Pmax']:.4f}", "<= 0.155",
     stirap_sum[0.24]["max_P_over_Pmax"] <= 0.1555)

W = "Sec. 1 / Sec. 6"
ratio_T = stirap_sum[0.0]["first_tau_C_ge_0.99"] / 6.0
cond(W, "optimised durations (<= 6) more than three times shorter than STIRAP at 99 %", f"{ratio_T:.2f}x",
     "> 3", ratio_T > 3)
for n in ("weak", "strong"):
    seqp = [ppmax(main[(T, n)]) for T, _ in SWEEP]
    cond(W, f"{n} noise: final charging power decreases monotonically with T",
         " > ".join(f"{x:.3f}" for x in seqp), "monotonic", all(a > b for a, b in zip(seqp, seqp[1:])))

W = "Sec. 5.2"
r_opt_none = [r_of(main[(5, "none")]), r_of(main[(6, "none")])] + [r_of(sl[(T, "none")]) for T, _ in SL_CASES]
cond(W, "no noise: every optimised protocol stores more than 99.8 %", f"min {min(r_opt_none):.5f}", "> 0.998",
     min(r_opt_none) > 0.998)
t5, u5, P5 = np.asarray(d5["time"]), np.asarray(d5["controls"]), np.asarray(d5["populations"])
chk(W, "BBNN T=5: P2 rises to 0.498", maxP2(d5), 0.498, 3)
t999 = float(t5[np.argmax(P5[:, 2] > 0.999)])
chk(W, "BBNN T=5: P3 exceeds 0.999 at t ~ 4.7", t999, 4.7, tol=0.05)
t_pump = float(t5[np.argmax(u5[:, 0] <= -1.0)])
chk(W, "BBNN T=5: pump reaches -Omega_max within t ~ 0.4", t_pump, 0.4, tol=0.05)
t_stokes = float(t5[np.where(u5[:, 1] <= -1.0)[0][-1]])
chk(W, "BBNN T=5: Stokes switched off from -Omega_max at t ~ 4.25", t_stokes, 4.25, tol=0.05)
chk(W, "BBNN T=5: Omega_s(t_f) ~ 0", float(u5[-1, 1]), 0.0, tol=0.05)
chk(W, "BBNN T=5: ramps cost about 0.3 in duration relative to T*", t999 - T_STAR, 0.3, tol=0.1)
d6 = main[(6, "none")]
chk(W, "BBNN T=6 (L_E): max P2 = 0.47", maxP2(d6), 0.47, 2)
chk(W, "BBNN T=6 (L_E): P3 = 0.9971", float(pops_f(d6)[2]), 0.9971, 4)
LE = (float(d6["stored_energy"][-1]) - C_MAX) ** 2
chk(W, "BBNN T=6: L_E = (C - Cmax)^2 ~ 1e-5", LE * 1e5, 1.0, 0)
chk(W, "BBNN T=6: total loss ~ 3.8e-4", float(np.asarray(d6["losses"])[-1]) * 1e4, 3.8, 1)
for T, _ in SL_CASES:
    cond(W, f"SLSQP T={T:g}, no noise: C/Cmax > 0.99999", f"{r_of(sl[(T, 'none')]):.7f}", "> 0.99999",
         r_of(sl[(T, "none")]) > 0.99999)
chk(W, "SLSQP T=4.5 is 1.3 % longer than T*", 100 * (4.5 / T_STAR - 1), 1.3, 1)
m2s = [maxP2(sl[(T, n)]) for T, _ in SL_CASES for n in ("none", "weak")]
cond(W, "SLSQP: max P2 = 0.53-0.54", f"{min(m2s):.3f}-{max(m2s):.3f}", "0.53-0.54",
     min(m2s) >= 0.525 and max(m2s) < 0.545)
chk(W, "SLSQP T=4.9, no noise: converged after 52 iterations", int(sl[(4.9, "none")]["nit"]), 52, 0)
cond(W, "SLSQP T=4.9, no noise: terminated successfully", f"status {int(sl[(4.9, 'none')]['status'])}",
     "status 0", int(sl[(4.9, "none")]["status"]) == 0)
for T in (4.5, 5.3):
    d = sl[(T, "none")]
    cond(W, f"SLSQP T={T:g}, no noise: stopped at the iteration limit", f"nit {int(d['nit'])}", "nit 300",
         int(d["nit"]) == 300)
    deficit = C_MAX - float(d["stored_energy"][-1])
    cond(W, f"SLSQP T={T:g}, no noise: Cmax - C(t_f) < 3e-6", f"{deficit:.2e}", "< 3e-6", 0 <= deficit < 3e-6)

W = "Sec. 5.3"
chk(W, "resonant pulse, weak: C/Cmax = 0.99387", reson[24e-4]["C_over_Cmax"], 0.99387, 5)
chk(W, "resonant pulse, weak: t_opt = 4.44", reson[24e-4]["t_opt"], 4.44, 2)
chk(W, "resonant pulse, weak: P3 = 0.9904", reson[24e-4]["P3"], 0.9904, 4)
for T, v in ((4.5, 0.99396), (4.9, 0.99396), (5.3, 0.99391)):
    chk(W, f"SLSQP T={T:g}, weak: C/Cmax", r_of(sl[(T, "weak")]), v, 5)
    cond(W, f"SLSQP T={T:g}, weak: within 1e-4 of the resonant reference",
         f"{r_of(sl[(T, 'weak')]) - reson[24e-4]['C_over_Cmax']:+.1e}", "|diff| < 1e-4",
         abs(r_of(sl[(T, "weak")]) - reson[24e-4]["C_over_Cmax"]) < 1e-4)
    cond(W, f"SLSQP T={T:g}, weak: E_lb >= 0.987 Cmax", f"{elb(sl[(T, 'weak')]):.5f}", ">= 0.987",
         at_least(elb(sl[(T, "weak")]), 0.987, 3))
dsl = sl[(5.3, "weak")]
tsl, Psl = np.asarray(dsl["time"]), np.asarray(dsl["populations"])
t_leave = float(tsl[np.argmax(Psl[:, 0] <= 0.98)])
chk(W, "SLSQP T=5.3, weak: P1 > 0.98 up to t ~ 1", t_leave, 1.0, tol=0.15)
for T in (5, 6):
    d = main[(T, "weak")]
    cond(W, f"BBNN T={T}, weak: P3 >= 0.986", f"{pops_f(d)[2]:.4f}", ">= 0.986", at_least(pops_f(d)[2], 0.986, 3))
    cond(W, f"BBNN T={T}, weak: E_lb >= 0.982 Cmax", f"{elb(d):.5f}", ">= 0.982 (to 3 digits)",
         at_least(elb(d), 0.982, 3))
chk(W, "BBNN T=5, weak: 0.08 percentage points below the resonant reference",
    100 * (reson[24e-4]["C_over_Cmax"] - r_of(main[(5, "weak")])), 0.08, 2)
chk(W, "BBNN T=6, weak: 0.27 percentage points below the resonant reference",
    100 * (reson[24e-4]["C_over_Cmax"] - r_of(main[(6, "weak")])), 0.27, 2)
chk(W, "BBNN lambda=0.01: 0.99386 at T=5", r_of(hyper(5, 4, 70, "F", "0p01")), 0.99386, 5)
chk(W, "BBNN lambda=0.01: 0.99376 at T=6", r_of(hyper(6, 4, 70, "E", "0p01")), 0.99376, 5)
drops = [r_of(main[(T, "none")]) - r_of(main[(T, "weak")]) for T in (5, 6)] + \
        [r_of(sl[(T, "none")]) - r_of(sl[(T, "weak")]) for T, _ in SL_CASES]
cond(W, "decoherence reduces the stored energy by 0.6-0.7 %", f"{100 * min(drops):.2f}-{100 * max(drops):.2f} %",
     "0.6-0.7 %", 0.55 <= 100 * min(drops) and 100 * max(drops) < 0.75)

W = "Sec. 5.4"
r_none = [r_of(main[(T, "none")]) for T, _ in SWEEP]
cond(W, "no noise: r >= 0.998 at every duration", f"min {min(r_none):.5f}", ">= 0.998", min(r_none) >= 0.998)
for T, v in ((5, 0.50), (13, 0.18), (25, 0.10), (30, 0.06)):
    chk(W, f"no noise: max P2 at T={T}", maxP2(main[(T, "none")]), v, 2)
seq = [maxP2(main[(T, "none")]) for T, _ in SWEEP]
cond(W, "no noise: max P2 decreases monotonically with T", " > ".join(f"{x:.3f}" for x in seq), "monotonic",
     all(a > b for a, b in zip(seq, seq[1:])))
d25 = main[(25, "none")]
t25, u25 = np.asarray(d25["time"]), np.asarray(d25["controls"])
chk(W, "T=25: Omega_s = -Omega_max for t <~ 4.5", float(t25[np.where(u25[:, 1] <= -1.0)[0][-1]]), 4.5, tol=0.3)
chk(W, "T=25: Omega_p reaches -Omega_max at t ~ 18", float(t25[np.argmax(u25[:, 0] <= -1.0)]), 18, tol=0.5)
cond(W, "T=25: Omega_p(t_0) = 0", f"{u25[0, 0]:.4f}", "~ 0", abs(u25[0, 0]) < 0.05)
cond(W, "no noise: BBNN beats the STIRAP ramp at every T <= 15",
     ", ".join(f"{r_of(main[(T, 'none')]) - st(0.0, float(T))['C_over_Cmax']:+.3f}" for T in (5, 6, 13, 15)),
     "r > r_STIRAP", all(r_of(main[(T, "none")]) > st(0.0, float(T))["C_over_Cmax"] for T in (5, 6, 13, 15)))
r_weak = [r_of(main[(T, "weak")]) for T, _ in SWEEP]
chk(W, "weak: BBNN stores 97.0 % (lower end)", 100 * min(r_weak), 97.0, 1)
chk(W, "weak: BBNN stores 99.3 % (upper end)", 100 * max(r_weak), 99.3, 1)
for T, r, m in ((15, 0.9787, 0.30), (30, 0.9702, 0.17), (13, 0.9904, 0.46)):
    chk(W, f"weak T={T}: r", r_of(main[(T, "weak")]), r, 4)
    chk(W, f"weak T={T}: max P2", maxP2(main[(T, "weak")]), m, 2)
d30 = main[(30, "weak")]
t30, P30 = np.asarray(d30["time"]), np.asarray(d30["populations"])
early = t30 <= 18.0
cond(W, "weak T=30: battery mostly empty until t ~ 18 (P1 >= 0.90)", f"min P1(t<=18) = {P30[early, 0].min():.3f}",
     ">= 0.90 (to 2 digits)", P30[early, 0].min() >= 0.895)
cond(W, "weak T=30: up to 10 % temporarily in the excited levels", f"max(P2+P3)(t<=18) = "
     f"{(P30[early, 1] + P30[early, 2]).max():.3f}", "<= 0.10 (to 2 digits)",
     (P30[early, 1] + P30[early, 2]).max() <= 0.105)
gains = [r_of(hyper(T, 4, 70, o, "0p01")) - r_of(main[(T, "weak")]) for T, o in ((13, "F"), (15, "E"), (25, "F"), (30, "E"))]
chk(W, "lambda=0.01 at T=13-30: gain 0.06 pp (lower end)", 100 * min(gains), 0.06, 2)
chk(W, "lambda=0.01 at T=13-30: gain 0.9 pp (upper end)", 100 * max(gains), 0.9, 1)
lam_r = [r_of(hyper(T, 4, 70, o, "0p01")) for T, o in ((13, "F"), (15, "E"), (25, "F"), (30, "E"))]
chk(W, "lambda=0.01 at T=13-30: r between 0.980 ...", min(lam_r), 0.980, 3)
chk(W, "... and 0.992", max(lam_r), 0.992, 3)
chk(W, "T=30, seed 1: 0.969", r_of(hyper(30, 4, 70, "E", "1", seed=1)), 0.969, 3)
chk(W, "T=30, seed 2: 0.961", r_of(hyper(30, 4, 70, "E", "1", seed=2)), 0.961, 3)
cond(W, "weak: BBNN stores more than the STIRAP ramp at every T",
     f"min diff {min(r_of(main[(T, 'weak')]) - st(24e-4, float(T))['C_over_Cmax'] for T, _ in SWEEP):+.3f}",
     "> 0", all(r_of(main[(T, "weak")]) > st(24e-4, float(T))["C_over_Cmax"] for T, _ in SWEEP))
# strong noise
chk(W, "strong: 1/Gamma32 ~ 1.9", 1 / (2.21 * 0.24), 1.9, 1)
Rs = reson[0.24]
chk(W, "strong: resonant reference r = 0.5736", Rs["C_over_Cmax"], 0.5736, 4)
chk(W, "strong: resonant t_opt = 4.15", Rs["t_opt"], 4.15, 2)
for k, v in enumerate((0.261, 0.346, 0.393)):
    chk(W, f"strong: resonant final P{k + 1}", Rs[f"P{k + 1}"], v, 3)
r_strong = [r_of(main[(T, "strong")]) for T, _ in SWEEP]
chk(W, "strong: BBNN between r = 0.44 ...", min(r_strong), 0.44, 2)
chk(W, "... and 0.57", max(r_strong), 0.57, 2)
for T in (5, 6, 25):
    rel = (Rs["C_over_Cmax"] - r_of(main[(T, "strong")])) / Rs["C_over_Cmax"]
    cond(W, f"strong T={T}: within 1.5 % of the resonant reference", f"{100 * rel:.2f} %", "<= 1.5 %",
         rel <= 0.015)
chk(W, "strong T=6: r = 0.5733", r_of(main[(6, "strong")]), 0.5733, 4)
dpop = np.max(np.abs(pops_f(main[(6, "strong")]) - np.array([Rs["P1"], Rs["P2"], Rs["P3"]])))
cond(W, "strong T=6: final populations agree with the reference to 5e-4", f"{dpop:.1e}", "<= 5e-4", dpop <= 5e-4)
r_mid = [r_of(main[(T, "strong")]) for T in (13, 15, 30)]
chk(W, "strong T=13, 15, 30: 0.44 ...", min(r_mid), 0.44, 2)
chk(W, "... to 0.48", max(r_mid), 0.48, 2)
rs_st = [st(0.24, float(T))["C_over_Cmax"] for T, _ in SWEEP]
chk(W, "strong: STIRAP stores 0.26 ...", min(rs_st), 0.26, 2)
chk(W, "... to 0.36", max(rs_st), 0.36, 2)
E_b = [ergo[f"T{T}_{l}_strong"]["E_over_Cmax"] for T, l in SWEEP]
chk(W, "strong: exact ergotropy E/Cmax = 0.11 (BBNN, lower end)", min(E_b), 0.11, 2)
chk(W, "strong: exact ergotropy E/Cmax = 0.31 (BBNN, upper end)", max(E_b), 0.31, 2)
chk(W, "strong: exact ergotropy of the resonant reference 0.31", Rs["E_over_Cmax"], 0.31, 2)
eoc_all = eoc + [eoc_res]
chk(W, "strong: E = 26 % of C (lower end)", 100 * min(eoc_all), 26, 0)
chk(W, "strong: E = 55 % of C (upper end)", 100 * max(eoc_all), 55, 0)
El_b = [ergo[f"T{T}_{l}_strong"]["Elb_over_Cmax"] for T, l in SWEEP]
chk(W, "strong: E_lb/Cmax = 0.01 (lower end)", min(El_b), 0.01, 2)
chk(W, "strong: E_lb/Cmax = 0.13 (upper end)", max(El_b), 0.13, 2)
dev = max(abs(ergo[f"T{T}_{l}_{n}"]["C_over_Cmax"] - ergo[f"T{T}_{l}_{n}"]["saved_C_over_Cmax"])
          for T, l in SWEEP for n in NOISES)
cond(W, "re-propagated final states reproduce the saved C (exact_ergotropy.py)", f"max diff {dev:.1e}",
     "< 1e-5", dev < 1e-5)
for d_name in ("weak",):
    gap = max(ergo[f"T{T}_{l}_{d_name}"]["C_over_Cmax"] - ergo[f"T{T}_{l}_{d_name}"]["Elb_over_Cmax"]
              for T, l in ((5, "pop"), (6, "erg")))
    gap_sl = max(r_of(sl[(T, n)]) - elb(sl[(T, n)]) for T, _ in SL_CASES for n in ("none", "weak"))
    cond("Sec. 2.3", "Table 3 protocols: C and E_lb differ by less than 1 % of Cmax",
         f"max {100 * max(gap, gap_sl):.2f} %", "< 1 %", max(gap, gap_sl) < 0.01)

W = "Sec. 5.5"
chk(W, "SLSQP T=4.5, no noise: P/Pmax = 0.52", ppmax(sl[(4.5, "none")]), 0.52, 2)
chk(W, "BBNN T=5, no noise: P/Pmax = 0.47", ppmax(main[(5, "none")]), 0.47, 2)
chk(W, "BBNN T=30, no noise: P/Pmax = 0.08", ppmax(main[(30, "none")]), 0.08, 2)
chk(W, "STIRAP reaches 0.99 at tau ~ 18.5 with P/Pmax ~ 0.13", stirap_sum[0.0]["P_over_Pmax_at_that_tau"], 0.13, 2)
ratio = ppmax(main[(5, "none")]) / stirap_sum[0.0]["P_over_Pmax_at_that_tau"]
chk(W, "optimised protocols: about four times higher average power", ratio, 4, tol=0.5)
cond(W, "weak: linear ramp never reaches 99 %", f"max {stirap_sum[24e-4]['max_C_over_Cmax']:.4f}", "< 0.99",
     stirap_sum[24e-4]["max_C_over_Cmax"] < 0.99)

W = "Sec. 5.6"
d_l0 = hyper(5, 4, 70, "F", "0")
Ch = np.asarray(d_l0["C_history"]) / C_MAX
chk(W, "lambda=0, T=5: reached 0.992 within ten iterations", float(Ch[:10].max()), 0.992, 3)
chk(W, "lambda=0, T=5: final constant pulse stores 0.964 Cmax", r_of(d_l0), 0.964, 3)
u0 = np.asarray(d_l0["controls"])
cond(W, "lambda=0, T=5: both outputs clipped at -Omega_max over the whole interval",
     f"{int((u0 <= -1.0).sum())} of {u0.size} values at -1", "all", bool((u0 <= -1.0).all()))
u1 = np.asarray(main[(5, "weak")]["controls"])
nclip = [int((u1[:, c] <= -1.0).sum()) for c in (0, 1)]
cond(W, "lambda=1, T=5: 89 of the 100 values of each field at -Omega_max", f"{nclip[0]} / {nclip[1]}", "89 / 89",
     nclip == [89, 89])
r_size = [r_of(hyper(5, L, Wd, "F", "1")) for L, Wd in ((2, 32), (2, 70), (4, 128), (6, 70))]
chk(W, "network size: between 0.99297 ...", min(r_size), 0.99297, 5)
chk(W, "... and 0.99313", max(r_size), 0.99313, 5)
chk(W, "strong noise, lambda=0.01: 0.451 at T=13", r_of(hyper(13, 4, 70, "F", "0p01", G="0p24")), 0.451, 3)
chk(W, "strong noise, lambda=0.01: 0.439 at T=30", r_of(hyper(30, 4, 70, "E", "0p01", G="0p24")), 0.439, 3)

# ---------------------------------------------------------------- report ----
count = {s: sum(r[4] == s for r in results) for s in (PASS, LAST, FAIL)}
headline = (f"{len(results)} checks: {count[PASS]} PASS, {count[LAST]} LAST-DIGIT "
            f"(printed value off by one unit in its last digit), {count[FAIL]} FAIL")
def shown_path(p):
    try:
        return os.path.relpath(p, PKG)
    except ValueError:          # different drive (Windows)
        return os.path.abspath(p)


lines = [f"# Verification of the manuscript numbers\n",
         f"Optimisation results: `{shown_path(cli.data)}`; reference calculations: "
         f"`{shown_path(cli.quick)}`\n",
         f"**{headline}.**\n",
         "PASS: the computed value rounds to the printed one (or satisfies the stated tolerance or "
         "inequality). LAST-DIGIT: the printed value differs from the correctly rounded one by one "
         "unit in its last digit (double rounding); the correctly rounded value is given.\n",
         "| Where | Quantity | Computed | Manuscript | Result |", "|---|---|---|---|---|"]
for where, what, val, printed, status in results:
    lines.append(f"| {where} | {what} | {val} | {printed} | {status if status == PASS else '**' + status + '**'} |")
os.makedirs(cli.quick, exist_ok=True)
report = os.path.join(cli.quick, "verification_report.md")
with open(report, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for where, what, val, printed, status in results:
    if status != PASS:
        print(f"{status:10s} [{where}] {what}: computed {val}, manuscript {printed}")
print(f"{headline}; report: {report}")
sys.exit(0 if count[FAIL] == 0 else 1)
