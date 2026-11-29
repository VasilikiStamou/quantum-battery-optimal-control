"""
Run the experiments of the manuscript and check the results.

Stages (run in this order when several are given):
    references  STIRAP ramps (Fig. 3), resonant reference pulse, solver cross-check   ~10 min
    slsqp       6 Fourier-SLSQP optimisations (Table 3, Figs. 5, 8)                     ~1.3 h CPU
    bbnn-main   18 BBNN trainings: T = 5..30 x 3 noise levels (Tables 3-4, Figs. 4, 6-8) ~7 h CPU
    bbnn-hyper  18 BBNN trainings of the hyperparameter study (Table 5)                 ~7 h CPU
    analysis    exact ergotropy, Figs. 4-8, check of all manuscript numbers             ~2 min

Shortcuts:
    quick = references + analysis, using the shipped optimisation results (reference_results/)
    all   = every stage, analysis on the newly computed results (results/)

Usage:
    python run_all.py                         # = --stage quick
    python run_all.py --stage all --jobs 4    # full reproduction, 4 trainings in parallel
    python run_all.py --stage slsqp bbnn-main --jobs 4 --resume
    python run_all.py --list                  # print every command without running it

Every job runs single-threaded (OMP/MKL/OpenBLAS_NUM_THREADS=1), as the manuscript runs did;
logs are written to results/logs/.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PKG = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(PKG, "scripts")
RES = os.path.join(PKG, "results")
REF = os.path.join(PKG, "reference_results")

# --------------------------------------------------------------- job lists --
BBNN_MAIN = [(T, loss, noise) for T, loss in [(5, "pop"), (6, "erg"), (13, "pop"), (15, "erg"),
                                               (25, "pop"), (30, "erg")]
             for noise in ("none", "weak", "strong")]
SLSQP = [(T, H, noise) for T, H in [(4.5, 3), (4.9, 5), (5.3, 5)] for noise in ("none", "weak")]
BBNN_HYPER = [  # Table 5: (T, objective, extra arguments)
    (5, "F", ["--layers", "2", "--width", "32"]),
    (5, "F", ["--layers", "2", "--width", "70"]),
    (5, "F", ["--layers", "4", "--width", "128"]),
    (5, "F", ["--layers", "6", "--width", "70"]),
    (5, "F", ["--lam", "0.1"]),
    (5, "F", ["--lam", "0.01"]),
    (5, "F", ["--lam", "0"]),
    (6, "E", ["--lam", "0.1"]),
    (6, "E", ["--lam", "0.01"]),
    (6, "E", ["--lam", "0"]),
    (13, "F", ["--lam", "0.01"]),
    (15, "E", ["--lam", "0.01"]),
    (25, "F", ["--lam", "0.01"]),
    (30, "E", ["--lam", "0.01"]),
    (13, "F", ["--lam", "0.01", "--G21", "0.24"]),
    (30, "E", ["--lam", "0.01", "--G21", "0.24"]),
    (30, "E", ["--seed", "1"]),
    (30, "E", ["--seed", "2"]),
]


def hyper_tag(T, obj, extra):
    a = dict(zip(extra[::2], extra[1::2]))
    tag = (f"T{float(T):g}_L{int(a.get('--layers', 4))}x{int(a.get('--width', 70))}_{obj}"
           f"_lam{float(a.get('--lam', 1)):g}_it1000_lr0.001_s{int(a.get('--seed', 553984))}"
           f"_G{float(a.get('--G21', 24e-4)):g}")
    return tag.replace(".", "p")


def jobs_for(stage, data_dir):
    """List of (name, argv, expected output file or None)."""
    py = sys.executable
    if stage == "references":
        return [("stirap_reference", [py, os.path.join(S, "stirap_reference.py")], None),
                ("resonant_reference", [py, os.path.join(S, "resonant_reference.py")], None),
                ("solver_crosscheck", [py, os.path.join(S, "solver_crosscheck.py")], None)]
    if stage == "slsqp":
        return [(f"slsqp_T{T:g}_H{H}_{n}",
                 [py, os.path.join(S, "slsqp_fourier.py"), "--T", f"{T:g}", "--H", str(H), "--noise", n],
                 os.path.join(RES, "slsqp", f"T{T:g}_H{H}_{n}".replace(".", "p") + ".npz"))
                for T, H, n in SLSQP]
    if stage == "bbnn-main":
        return [(f"bbnn_T{T}_{l}_{n}",
                 [py, os.path.join(S, "bbnn_train.py"), "--T", str(T), "--loss", l, "--noise", n],
                 os.path.join(RES, "bbnn_main", f"T{T}_{l}_{n}.npz"))
                for T, l, n in BBNN_MAIN]
    if stage == "bbnn-hyper":
        return [(f"hyper_{hyper_tag(T, o, x)}",
                 [py, os.path.join(S, "bbnn_hyper.py"), "--T", str(T), "--objective", o] + x,
                 os.path.join(RES, "bbnn_hyper", hyper_tag(T, o, x) + ".npz"))
                for T, o, x in BBNN_HYPER]
    if stage == "analysis":
        return [("exact_ergotropy", [py, os.path.join(S, "exact_ergotropy.py"), "--data", data_dir], None),
                ("make_figures", [py, os.path.join(S, "make_figures.py"), "--data", data_dir], None),
                ("paper_numbers", [py, os.path.join(S, "paper_numbers.py"), "--data", data_dir], None)]
    raise ValueError(stage)


ORDER = ["references", "slsqp", "bbnn-main", "bbnn-hyper", "analysis"]


def run(job, resume):
    name, argv, out = job
    if resume and out and os.path.exists(out):
        print(f"[skip] {name} (output exists)", flush=True)
        return name, 0, 0.0
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    log = os.path.join(RES, "logs", f"{name}.log")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    print(f"[start] {name}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=PKG)
    dt = time.time() - t0
    print(f"[{'done' if rc == 0 else 'FAILED'}] {name} ({dt / 60:.1f} min, log: {os.path.relpath(log, PKG)})",
          flush=True)
    return name, rc, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["quick"],
                    choices=ORDER + ["quick", "all"])
    ap.add_argument("--jobs", type=int, default=1, help="number of optimisations run in parallel")
    ap.add_argument("--data", choices=["reference", "results"], default=None,
                    help="optimisation results used by the analysis stage (default: 'results' if an "
                         "optimisation stage is run in the same call, otherwise 'reference')")
    ap.add_argument("--resume", action="store_true", help="skip optimisations whose output already exists")
    ap.add_argument("--list", action="store_true", help="print the commands and exit")
    a = ap.parse_args()

    stages = set()
    for s in a.stage:
        stages |= {"quick": {"references", "analysis"}, "all": set(ORDER)}.get(s, {s})
    stages = [s for s in ORDER if s in stages]
    trains = any(s in stages for s in ("slsqp", "bbnn-main", "bbnn-hyper"))
    data = a.data or ("results" if trains else "reference")
    data_dir = RES if data == "results" else REF

    if a.list:
        for s in stages:
            print(f"# stage {s}")
            for name, argv, _ in jobs_for(s, data_dir):
                print(" ".join(os.path.relpath(x, PKG) if os.path.isabs(x) and x.startswith(PKG) else
                               ("python" if x == sys.executable else x) for x in argv))
        return 0

    # the optimisation stages share one pool of --jobs workers
    groups, train = [], [s for s in stages if s in ("slsqp", "bbnn-main", "bbnn-hyper")]
    for s in stages:
        if s in train:
            if s == train[0]:
                groups.append((" + ".join(train), [j for t in train for j in jobs_for(t, data_dir)], True))
        else:
            groups.append((s, jobs_for(s, data_dir), False))

    failed = []
    for s, jobs, parallel in groups:
        print(f"=== stage {s}: {len(jobs)} job(s) ===", flush=True)
        if parallel and a.jobs > 1:
            with ThreadPoolExecutor(max_workers=a.jobs) as ex:
                out = list(ex.map(lambda j: run(j, a.resume), jobs))
        else:
            out = [run(j, a.resume) for j in jobs]
        failed += [n for n, rc, _ in out if rc != 0]
        if s == "analysis":
            rep = os.path.join(RES, "verification_report.md")
            if os.path.exists(rep):
                with open(rep, encoding="utf-8") as f:
                    print(next(l for l in f if l.startswith("**")).strip("*\n"))
    if failed:
        print("FAILED jobs:", ", ".join(failed), "- see results/logs/")
        return 1
    print("All jobs finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
