"""Boundary disturbance with a feasible benchmark plan and the certified shifted backup."""
from copy import copy
from time import perf_counter
import numpy as np
from scipy.optimize import brentq
from common.control import Controller
from common.experiments import row,table,save
from common.offline import SEEDS


def run_stress(base):
    lib=copy(base)
    s=lib.sys=copy(base.sys)
    s.Bmax=1
    ctrl=Controller(lib,"proposed")
    rng=np.random.default_rng(SEEDS["stress"])
    attempts=[]
    selection=None
    for it in range(280):
        z=s.lift(np.array([rng.uniform(.17,.60),rng.uniform(.82,1.268)]))
        u=np.tile(np.array([s.reference_input]),(s.N,1))
        u[0]=np.clip((s.wall-rng.uniform(.050,.15)-s.f(z[:2],np.zeros(1))[0])
                     /(s.G_constant[0]+s.G_state[0]*z[1]),-1.,1.)
        gap=rng.uniform(3e-5,.007)
        u[2:]+=rng.uniform(-.24,.19,size=(s.N-2,1))

        def candidate(value):
            u[1]=value
            return ctrl.plan(z,u.copy(),0.,0.,0,z)

        def constraint(value):
            p=candidate(value)
            return p.z[2,0]+lib.state_proj[0]*(p.d[2]+p.w[2])-s.wall+gap

        entry=dict(attempt=it,p0=z[0],q0=z[1],gap=gap,outcome="no_root",seed_controls="")
        attempts.append(entry)
        try:
            value=brentq(constraint,-.999,.999)
        except ValueError:
            continue
        plan=candidate(value)
        entry["seed_controls"]=" ".join(map(str,plan.u.ravel()))
        if not plan.full:
            entry["outcome"]="infeasible_seed"
            continue
        x=z[:2]
        for start_with_active in (False,True):
            ctrl.reset()
            if start_with_active:
                # Corollary 1 starts from any active full plan. Retain this
                # verified seed as a deterministic input to the stress fixture.
                active=plan
                applied=plan.u[0]
                ctrl.last=plan
            else:
                applied,active,_,_=ctrl.step(x,0,plan)
            perturbed=s.f(x,applied)+s.wmax*s.noise_direction
            if lib.pnorm(s.lift(perturbed)-active.z[1])<=active.d[1]+active.w[1]:
                entry["outcome"]="inside_mixed"
                continue
            _,_,flag,_=ctrl.step(perturbed,1)
            entry["outcome"]=flag
            if flag=="backup":
                selection=(x.copy(),plan,start_with_active)
                break
        if selection is not None:
            break
    table("stress_design_search.csv",attempts)
    if selection is None:
        # Still archive a trajectory and mark the recovery target as unobserved.
        x=np.array([.31,.97])
        plan=ctrl.guess(s.lift(x),0)
        start_with_active=False
    else:
        x,plan,start_with_active=selection
    initial=x.copy()
    ctrl.reset()
    records=[]
    zero=0.
    for k in range(75):
        start=perf_counter()
        if k==0 and start_with_active:
            applied,p,flag,good=plan.u[0],plan,"full",None
            ctrl.last=p
            ctrl.baseline=p.J
        else:
            applied,p,flag,good=ctrl.step(x,k,plan if k==0 else None)
        duration=1000*(perf_counter()-start)
        w=s.wmax if k==0 else zero
        next_x=s.f(x,applied)+w*s.noise_direction
        records.append(row(ctrl,p,x,applied,next_x,w,k,flag,good,0,duration,"stress"))
        x=next_x
    table("stress.csv",records)
    backup=next((r["k"] for r in records if r["flag"]=="backup"),None)
    recovered=next((r["k"] for r in records if backup is not None and r["k"]>backup and r["flag"]=="full"),None)
    nominal=np.array([r["J"] for r in records])
    ell=np.array([r["cost"] for r in records])
    b=np.sqrt(lib.cQ+lib.cR)*lib.rinf
    t=np.arange(1,len(ell)+1)
    average=(np.sqrt(nominal[0]/t)+b)**2
    save("stress_summary.json",
         dict(trigger=backup,recovery=recovered,elapsed_steps=recovered-backup if recovered is not None else None,
              limit=s.N-1,zero_input_violations=not any(r["input_violation"] for r in records),
              max_J_increase=max(np.diff(nominal)),max_avg_excess=max(np.cumsum(ell)/t-average),bound=b*b,
              tail_max=max(ell[-15:]),tail_length=15,first_measured_error=records[0]["next_error"],
              first_mixed_radius=records[0]["tau1"],first_support_radius=records[0]["support1"],sign=1,
              x0=initial,seed_controls=plan.u,Bmax=s.Bmax,optimized_initial=not start_with_active,
              seed_full=plan.full,search_seed=SEEDS["stress"],attempts=len(attempts)))
    print(f"Stress trigger {backup}, recovery {recovered}",flush=True)
