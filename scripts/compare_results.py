"""
Compare re-computed optimisation results with the shipped reference results.

For every .npz file in reference_results/{bbnn_main,bbnn_hyper,slsqp} that also exists in
results/, report whether all arrays are bitwise identical and, if not, the largest absolute
difference of the controls and of the final stored energy C(t_f)/Cmax.

On the reference platform (Windows 11, x86-64, packages of requirements.txt, single-threaded)
the re-runs are expected to be bitwise identical. On other platforms or library builds,
floating-point round-off can change the optimisation path slightly; differences in
C(t_f)/Cmax below the printed precision of the manuscript (1e-4 .. 1e-5) are then expected.

Example:
    python scripts/compare_results.py
"""
import argparse
import glob
import os

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--new", default=os.path.join(PKG, "results"))
ap.add_argument("--ref", default=os.path.join(PKG, "reference_results"))
cli = ap.parse_args()

C_MAX = 1.915
n_same = n_cmp = 0
for sub in ("bbnn_main", "bbnn_hyper", "slsqp"):
    for ref_file in sorted(glob.glob(os.path.join(cli.ref, sub, "*.npz"))):
        new_file = os.path.join(cli.new, sub, os.path.basename(ref_file))
        if not os.path.exists(new_file):
            continue
        a, b = np.load(ref_file), np.load(new_file)
        keys = [k for k in a.files if k in b.files and k not in ("objective", "nit", "status")]
        same = all(np.array_equal(a[k], b[k]) for k in keys) and \
            all(np.array_equal(a[k], b[k]) for k in ("nit", "status") if k in a.files)
        ctrl = ("omega_p", "omega_s") if sub == "slsqp" else ("controls",)
        d_ctrl = max(float(np.max(np.abs(a[k] - b[k]))) for k in ctrl)
        d_r = abs(float(a["stored_energy"][-1] - b["stored_energy"][-1])) / C_MAX
        n_cmp += 1
        n_same += same
        print(f"{sub}/{os.path.basename(ref_file):55s} "
              f"{'bitwise identical' if same else f'max|d controls| = {d_ctrl:.1e}, |d r| = {d_r:.1e}'}")
print(f"\n{n_same} of {n_cmp} re-computed result files are bitwise identical to the reference results.")
