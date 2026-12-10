"""Run both benchmarks and all paired comparisons. Run from any working directory."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "RAYON_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import platform
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import scipy, cvxpy, clarabel, matplotlib, sympy
from bench1_2d.system import Oscillator
from bench2_unicycle.system import StraightCruise,Unicycle
from common.experiments import OUT, FIG, ROOT, prepare, propagation, table, save, run_trials, save_design
from common.offline import PREFIXES, Library

warnings.filterwarnings("ignore",
                        message="The problem includes expressions that don't support CPP backend.*")
warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    start = time.time()
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    save_design()
    jobs = []
    timing_jobs = []
    oscillator = None
    for s in (Oscillator(), Unicycle(),StraightCruise()):
        if s.name=="unicycle_straight_certificate":
            libs,_=prepare(s,include_linear=False)
            jobs.append((libs[False],"proposed",s.name,args.trials))
            continue
        libs, prefix = prepare(s)
        lib = libs[False]
        timing_jobs.append((lib,"proposed","timing_"+s.name+"_serial",min(args.trials,12)))
        for method in ("proposed", "nominal", "robust", "linear", "feedback"):
            jobs.append((libs[method == "linear"], method, s.name + "_" + method, args.trials))
        if s.name == "oscillator":
            oscillator = lib
            jobs.append((lib, "uniform", "oscillator_uniform", args.trials))
            propagation(lib)
            sweeps = []
            G = lib.gains
            for size, alpha in [(m, s.alpha) for m in sorted({*PREFIXES,s.Mcal})] + [(s.Mcal, a)
                                                                   for a in (.05, .10, .15, .20)]:
                tuned = Library(s, lib.model, prefix[size], lib.reg, G, alpha)
                U = np.linspace(-.8, .8, s.N)
                support = det = stoch = 0.
                raw = []
                for u in U:
                    c = tuned.coefficients(s.lift(np.zeros(2)), np.array([u]), support, "proposed")
                    det = c["a"] * det + c["d"]
                    stoch = c["a"] * stoch + c["cap"]
                    support = c["a"] * support + c["d"] + tuned.wbar
                    raw.append(c["risk"] / tuned.wbar)
                sweeps.append(
                    dict(M=size,
                         alpha=alpha,
                         eta=tuned.eta,
                         raw_ratio=np.mean(raw),
                         capped_ratio=np.mean(np.minimum(raw, 1)),
                         tauN=det + stoch,
                         supportN=support,
                         ed=tuned.cal["ed"],
                         ew=tuned.cal["ew"],
                         L=tuned.cal["L"]))
                if size == s.Mcal and alpha < s.alpha:
                    jobs.append((tuned, "proposed", f"oscillator_alpha{int(alpha*100):02d}", args.trials))
            table("sensitivity.csv", sweeps)
    print("Offline libraries and coverage written", flush=True)
    results = []
    plans = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_trials, j) for j in jobs]
        for f in as_completed(futures):
            metrics, trajectory = f.result()
            results.append(metrics)
            plans.extend(trajectory)
    table("representative_plans.csv",
          sorted(plans, key=lambda r: (r["benchmark"], r["method"], r["k"], r["i"])))
    table("performance.csv", sorted(results, key=lambda r: r["name"]))
    timings=[]
    for case in timing_jobs:
        metrics,_=run_trials(case)
        timings.append(metrics)
    table("serial_timing.csv",timings)
    from bench1_2d.stress import run_stress
    run_stress(oscillator)
    import datetime
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    save(
        "environment.json",
        dict(
            start_epoch=start,
            end_epoch=time.time(),
            simulation_s=time.time() - start,
            cpu=cpu,
            threads=os.cpu_count(),
            workers=args.workers,
            trials=args.trials,
            os=platform.platform(),
            python=sys.version,
            packages={p.__name__: p.__version__
                      for p in (np, scipy, cvxpy, clarabel, matplotlib, sympy)},
            solvers=cvxpy.installed_solvers(),
            tex_sha256=hashlib.sha256((ROOT.parent / "tubebkmpc.tex").read_bytes()).hexdigest()))
    if not args.data_only:
        from make_report import build
        build()


if __name__ == "__main__":
    main()
