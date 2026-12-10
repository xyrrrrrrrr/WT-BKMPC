"""Continuous-noise strict Algorithm 1 tests on the frozen fourth-round library."""

import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bench1_2d.system import Oscillator
from bench1_2d.final_noise_control import CertifiedController
from common.experiments import row
from refine import archived_library


SIM = Path(__file__).resolve().parents[1]
OUT = SIM / "results/final_noise"
SEEDS = dict(experiment_a=942177, experiment_b=943317)
STEPS = 64


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/name).write_text(json.dumps(value, default=encode, indent=2, allow_nan=False)+"\n",
                          encoding="utf8")


def table(name, records):
    with (OUT/name).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def trajectory(job):
    experiment, trial = job
    system = Oscillator()
    system.steps = STEPS
    lib = archived_library(system)
    ctrl = CertifiedController(lib, "proposed", strict_mode=True)
    is_stress = experiment == "B"
    seed = [SEEDS["experiment_b" if is_stress else "experiment_a"], trial]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    if is_stress:
        archived = json.loads((SIM/"results/stress_summary.json").read_text(encoding="utf8"))
        x = np.array(archived["x0"])
        stratum = "archived_endpoint_stress"
        original_seed = ctrl.plan(system.lift(x), np.array(archived["seed_controls"]),
                                  0., 0., 0, system.lift(x))
        if not original_seed.full:
            raise RuntimeError("The archived endpoint seed is no longer fully feasible")
    else:
        x, stratum = system.initial_case(rng)
        original_seed = None
    initial = x.copy()
    atoms, probabilities = system.noise()
    disturbance = rng.choice(atoms, p=probabilities, size=STEPS)
    if is_stress:
        disturbance[0] = system.wmax
    records, plans = [], []
    for k, omega in enumerate(disturbance):
        started = perf_counter()
        if k == 0 and is_stress:
            # Algorithm 1 permits a verified full feasible seed. Preserve the
            # archived active plan so the initial stress radius is identical.
            p = original_seed
            ctrl.last = p
            ctrl.last_flag = "full"
            ctrl.baseline = p.J
            ctrl.diagnostics = {}
            action, flag, good = p.u[0].copy(), "full", None
        else:
            action, p, flag, good = ctrl.step(x, k)
        elapsed = 1000*(perf_counter()-started)
        successor = system.f(x, action) + system.noise_direction*omega
        record = row(ctrl, p, x, action, successor, omega, k, flag, good, trial, elapsed, stratum)
        for key, default in (("previous_full", False), ("shifted_full", False),
                             ("previous_mixed_radius", 0.), ("previous_support_radius", 0.),
                             ("shifted_cost", p.J), ("shifted_hard_margin", p.hard),
                             ("shifted_state_margin", p.state), ("consecutive_backup_steps", 0)):
            record[key] = ctrl.diagnostics.get(key, default)
        records.append(record)
        plans.append(dict(trial=trial, k=k, z=p.z, u=p.u, r=p.r, d=p.d, w=p.w,
                          regions=[c["s"] for c in p.c]))
        x = successor
    return dict(experiment=experiment, trial=trial, initial=initial, seed=seed,
                initial_stratum=stratum, initial_direct_seed=is_stress,
                compile_ms=ctrl.solver.compile_ms, dpp=ctrl.solver.prob.is_dpp(),
                original_seed_controls=original_seed.u if is_stress else None,
                records=records, plans=plans)


def summarize(name, entries, lib):
    records = [record for entry in entries for record in entry["records"]]
    bound = float((lib.cQ + lib.cR)*lib.rinf**2)
    windows, eligible, shifts = [], [], []
    recovery = []
    max_increase = max_excess = -np.inf
    tails = []
    tail_nonzero = []
    for entry in entries:
        rows = entry["records"]
        stage = np.array([r["cost"] for r in rows])
        nominal = np.array([r["J"] for r in rows])
        max_increase = max(max_increase, float(np.diff(nominal).max()))
        average = np.cumsum(stage)/np.arange(1, STEPS+1)
        finite_bound = (np.sqrt(nominal[0]/np.arange(1, STEPS+1))+np.sqrt(bound))**2
        max_excess = max(max_excess, float((average-finite_bound).max()))
        tails.extend(stage[-16:])
        tail_nonzero.append(sum(r["omega"] != 0 for r in rows[-16:]))
        shifts.extend(r["shifted_full"] for r in rows[1:] if r["previous_full"])
        for k in range(STEPS-lib.sys.N+1):
            safe = not any(r["state_violation"] for r in rows[k:k+lib.sys.N])
            windows.append(safe)
            if rows[k]["flag"] == "full":
                eligible.append(safe)
        start = None
        for r in rows:
            if r["flag"] == "backup" and start is None:
                start = r["k"]
            if r["flag"] == "full" and start is not None:
                recovery.append(dict(trial=entry["trial"], trigger=start, recovery=r["k"],
                                     steps=r["k"]-start))
                start = None
        if start is not None:
            recovery.append(dict(trial=entry["trial"], trigger=start, recovery=None, steps=None))
    summary = dict(name=name, benchmark="oscillator", method="proposed", trials=len(entries),
                   steps=STEPS, N=lib.sys.N, alpha=lib.alpha, eta=lib.eta,
                   Pmax=lib.sys.Pmax, Bmax=lib.sys.Bmax, strict=True, soft_fallback=False,
                   bound=bound, shifted_trials=len(shifts),
                   shifted_full_pct=100*np.mean(shifts) if shifts else None,
                   windows=len(windows), eligible_windows=len(eligible),
                   joint_safe_pct=100*np.mean(windows),
                   full_start_joint_safe_pct=100*np.mean(eligible),
                   input_violation_pct=100*np.mean([r["input_violation"] for r in records]),
                   full_pct=100*np.mean([r["flag"] == "full" for r in records]),
                   backup_pct=100*np.mean([r["flag"] == "backup" for r in records]),
                   max_J_increase=max_increase, max_average_bound_excess=max_excess,
                   tail_length=16, tail_max=max(tails), tail_mean=np.mean(tails),
                   tail_std=np.std(tails), tail_max_bound_ratio=max(tails)/bound,
                   tail_mean_bound_ratio=np.mean(tails)/bound,
                   tail_nonzero_disturbances=tail_nonzero, backup_episodes=recovery,
                   all_recovery_within_N_minus_1=all(e["steps"] is not None and
                                                   e["steps"] <= lib.sys.N-1 for e in recovery),
                   rmse=np.sqrt(np.mean([r["err2"] for r in records])),
                   stage=np.mean([r["cost"] for r in records]),
                   solver_avg=np.mean([r["solver_ms"] for r in records]),
                   decision_avg=np.mean([r["decision_ms"] for r in records]),
                   decision_p95=np.percentile([r["decision_ms"] for r in records], 95),
                   avg_iters=np.mean([r["iterations"] for r in records]),
                   compile_ms=[e["compile_ms"] for e in entries], dpp=all(e["dpp"] for e in entries),
                   seed_metadata=[{key:entry[key] for key in ("trial", "initial", "seed",
                                  "initial_stratum", "initial_direct_seed", "original_seed_controls")}
                                  for entry in entries])
    if name == "experiment_b":
        summary.update(trigger=recovery[0]["trigger"] if recovery else None,
                       recovery=recovery[0]["recovery"] if recovery else None,
                       elapsed_steps=recovery[0]["steps"] if recovery else None, limit=lib.sys.N-1,
                       first_measured_error=records[0]["next_error"],
                       first_mixed_radius=records[0]["tau1"],
                       first_support_radius=records[0]["support1"],
                       post_impulse_nonzero=sum(r["omega"] != 0 for r in records[1:]))
    table(name+".csv", records)
    save(name+"_plans.json", [plan for entry in entries for plan in entry["plans"]])
    save(name+"_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = archived_library(Oscillator())
    if not lib.terminal_audit(*lib.sys.reference(lib.model, 160))["verified"]:
        raise RuntimeError("The frozen oscillator terminal certificate must pass")
    # Execute B first to make its actual stress data available for plotting.
    b = trajectory(("B", 0))
    stress = summarize("experiment_b", [b], lib)
    print("Experiment B", stress["trigger"], stress["recovery"], flush=True)
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = [executor.submit(trajectory, ("A", trial)) for trial in range(args.trials)]
        for task in as_completed(pending):
            entry = task.result()
            entries.append(entry)
            if len(entries) % 10 == 0:
                print(f"Experiment A completed {len(entries)}/{args.trials}", flush=True)
    entries.sort(key=lambda entry:entry["trial"])
    a = summarize("experiment_a", entries, lib)
    save("execution.json", dict(trials=args.trials, steps=STEPS, workers=args.workers,
                               wall_seconds=perf_counter()-started, seeds=SEEDS,
                               experiments=[a, stress]))
    print(json.dumps({name:{key:value[key] for key in ("full_pct", "input_violation_pct",
                     "max_J_increase", "max_average_bound_excess", "tail_max")}
                     for name,value in (("A",a),("B",stress))}, default=encode, indent=2))


if __name__ == "__main__":
    main()
