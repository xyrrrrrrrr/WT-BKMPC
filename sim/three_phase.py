"""Replay four MPC methods against a shared three-phase tracking reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from bench1_2d.system import Oscillator
from bench2_unicycle.system import Unicycle
from common.experiments import OUT, run_trials, save, table
from figures.plot_results import meta, read
from refine import archived_library, FROZEN

METHODS = ("proposed", "robust", "linear", "nominal")
STEPS = 24
FROZEN_FIGURES = ("fig1_input_dependence", "fig2_tube_propagation",
                  "fig4_lyapunov_backup", "fig5_ablation")
FROZEN_FILES = tuple(Path("results")/name for name in (*FROZEN, "unicycle_audit.json",
                     "unicycle_linear_audit.json")) + tuple(
    Path("figures")/(figure+"."+ext) for figure in FROZEN_FIGURES for ext in ("pdf","png"))


def profile(steps, baseline, wall, peak):
    k = np.minimum(np.arange(steps),STEPS)
    return PchipInterpolator([0, 3, 7.5, 12, 15.5, 20, 24],
                             [baseline, baseline, wall, peak, wall, baseline, baseline])(k)


class ThreePhaseOscillator(Oscillator):
    steps = STEPS
    peak = .82
    measure_initial = True

    def initial_case(self, rng):
        equilibrium = self.shared_reference[:self.n]
        return equilibrium + rng.uniform([-.020,-.018],[.020,.018]), "safe_start"

    def tracking_reference(self, model, steps):
        zf,uf = self.reference(model,steps)
        p = profile(steps+1,zf[0,0],self.wall,self.peak)
        ref = self.lift(np.column_stack([p[:-1],zf[:,1]]))
        q = zf[:,1]
        u = (p[1:] - self.f(ref[:,:self.n],np.zeros_like(uf))[:,0]) / (
            self.G_constant[0] + self.G_state[0]*q)
        return ref,np.clip(u[:,None],self.umin,self.umax)


class ThreePhaseUnicycle(Unicycle):
    steps = STEPS
    peak = .167
    safe_y = .069
    initial_lower = np.array([-.004,.062,-.008])
    initial_upper = np.array([.004,.076,.008])

    def reference(self, model, steps):
        return np.tile([0.,self.safe_y,0.],(steps,1)), np.zeros((steps,2))

    def tracking_reference(self, model, steps):
        y = profile(steps+2,self.safe_y,self.wall,self.peak)
        theta = np.arcsin(np.diff(y)/(self.cruise*self.dt))
        # Use physical feedforward and a common, zero-longitudinal-offset target.
        v = self.cruise/np.cos(theta[:-1])-self.cruise
        ref = np.column_stack([np.zeros(steps),y[:steps],theta[:-1]])
        inputs = np.column_stack([v,np.diff(theta)/self.dt])
        return ref,inputs


def snapshots():
    return {path.as_posix():hashlib.sha256((OUT.parent/path).read_bytes()).hexdigest()
            for path in FROZEN_FILES}


def replay_tubes(plant, method, rows, peak):
    """Recover full forecast slices for one archived rollout."""
    from common.control import Controller

    plant.peak=peak
    controller=Controller(archived_library(plant),method)
    index=0 if plant.n==2 else 1
    projection=controller.lib.state_proj[index]
    result=[]
    for row in rows:
        k=int(row["k"])
        state=np.array([float(row[f"x{i}"]) for i in range(plant.n)])
        u,plan,flag,_=controller.step(state,k)
        recorded=np.array([float(row[f"u{i}"]) for i in range(plant.m)])
        if flag!=row["flag"] or not np.allclose(u,recorded,atol=2e-7,rtol=0):
            raise RuntimeError(f"{plant.name} {method} forecast replay diverged at step {k}")
        if flag!="full":
            continue
        radii=plan.r if method=="robust" else plan.d+plan.w
        for i in range(1,min(plant.N,len(rows)-k)+1):
            center=plan.z[i,index]
            radius=projection*radii[i]
            result.append(dict(benchmark=plant.name,method=method,trial=int(row["trial"]),
                               plan_step=k,horizon=i,step=k+i,center=center,radius=radius,
                               lower=center-radius,upper=center+radius))
    return result


def execute(job):
    cls, method, trials, peak, pilot = job
    s = cls()
    if peak is not None:
        s.peak = peak
    lib = archived_library(s,method=="linear")
    return run_trials((lib,method,f"round4_{s.name}_{method}",trials),
                      write=not pilot,seed_offset=421 if pilot else 0)[0]


def execute_solver_budget(job):
    cls, method, peak = job
    plant = cls()
    plant.peak = peak
    plant.Pmax, plant.Bmax = 20, 16
    library = archived_library(plant)
    tag = f"solver_budget_{plant.name}_{method}"
    return run_trials((library, method, tag, 100))[0]


def compare_solver_budget(workers):
    if snapshots() != meta("round4_frozen.json")["files"]:
        raise RuntimeError("A frozen input differs from its pre-run SHA-256")
    cases = meta("round4_execution.json")["cases"]
    jobs = [(cls, method, cases[cls.name]["peak"])
            for cls in (ThreePhaseOscillator, ThreePhaseUnicycle)
            for method in ("proposed", "robust")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        boosted = list(pool.map(execute_solver_budget, jobs))
    original = {row["name"]: row for row in read("round4_performance.csv")}
    comparison = []
    for row in boosted:
        case, method = row["benchmark"], row["method"]
        baseline = original[f"round4_{case}_{method}"]
        for key in ("benchmark", "method", "trials", "steps", "N", "alpha"):
            if str(row[key]) != baseline[key]:
                raise RuntimeError(f"{case} {method}: changed comparison parameter {key}")
        old = read(baseline["name"] + ".csv")
        new = read(row["name"] + ".csv")
        paired_fields = ["trial", "k", "omega", "stratum"]
        if len(old) != len(new) or any(
            any(a[key] != b[key] for key in paired_fields)
            or (a["k"] == "0" and any(a[f"x{i}"] != b[f"x{i}"] for i in range(2 if case == "oscillator" else 3)))
            for a, b in zip(old, new)
        ):
            raise RuntimeError(f"{case} {method}: initial states or noise differ")
        comparison.extend([{**baseline, "Pmax":5, "Bmax":9}, {**row, "Pmax":20, "Bmax":16}])
    if snapshots() != meta("round4_frozen.json")["files"]:
        raise RuntimeError("Budget comparison modified a frozen file")
    table("solver_budget_comparison.csv", comparison)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--oscillator-only",action="store_true")
    parser.add_argument("--compare-solver-budget",action="store_true")
    parser.add_argument("--oscillator-peak",type=float)
    parser.add_argument("--unicycle-peak",type=float)
    args=parser.parse_args()
    if args.compare_solver_budget:
        compare_solver_budget(args.workers)
        return
    start=time.perf_counter()
    if not args.pilot:
        if snapshots()!=meta("round4_frozen.json")["files"]:
            raise RuntimeError("A frozen input differs from its pre-run SHA-256")
    specs=((ThreePhaseOscillator,args.oscillator_peak),(ThreePhaseUnicycle,args.unicycle_peak))
    if args.oscillator_only:
        specs=specs[:1]
    jobs=[(cls,m,8 if args.pilot else 100,peak,args.pilot) for cls,peak in specs for m in METHODS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result=list(pool.map(execute,jobs))
    if args.pilot:
        table("round4_pilot.csv",result)
        return
    prior=meta("round4_execution.json") if args.oscillator_only else {}
    if args.oscillator_only:
        result.extend(r for r in read("round4_performance.csv") if r["benchmark"]=="unicycle")
    table("round4_performance.csv",result)
    cases=prior.get("cases",{})
    for cls,peak in specs:
        s=cls()
        if peak is not None:
            s.peak=peak
        library=archived_library(s)
        ref,uref=s.tracking_reference(library.model,s.steps+1)
        terminal,ut=s.reference(library.model,160)
        cases[s.name]=dict(steps=s.steps,peak=s.peak,ref=ref,inputs=uref,terminal=terminal[0],
                           terminal_input=ut[0],terminal_audit=library.terminal_audit(terminal,ut),
                           upper_wall=s.hx[s.n-2],lower_wall=-s.hx[2*s.n-2])
    if snapshots()!=meta("round4_frozen.json")["files"]:
        raise RuntimeError("Replay modified a frozen file")
    save("round4_execution.json",dict(seconds=time.perf_counter()-start,workers=args.workers,cases=cases))


if __name__=="__main__":
    main()
