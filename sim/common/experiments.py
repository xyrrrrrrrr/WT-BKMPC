"""Raw measurements, paired rollouts and independent gate checks."""
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numpy.linalg import norm
from common.control import Controller
from common.offline import SEEDS, fit, gains, datasets, Library

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"


def jsonable(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    raise TypeError(type(v).__name__)


def save(name, data):
    (OUT / name).write_text(json.dumps(data, default=jsonable, indent=2, allow_nan=False),
                            encoding="utf8")


def table(name, rows):
    if not rows: return
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def save_design():
    from bench1_2d.system import Oscillator
    from bench2_unicycle.system import StraightCruise,Unicycle
    from common.control import TOL, CONTROL_TOL, REL_COST_TOL
    a,b,c = Oscillator(),Unicycle(),StraightCruise()
    save(
        "design_parameters.json",
        dict(oscillator=dict(euler_rate_multiplier=1 / a.dt,
                             F_linear=a.F_linear,
                             cubic=a.cubic,
                             G_constant=a.G_constant,
                             G_state=a.G_state,
                             dictionary=a.dictionary,
                             tail_probability=a.tail,
                             reference_input=a.reference_input,
                             boundary_probability=a.boundary_probability,boundary_q=a.boundary_q,
                             boundary_gap=a.boundary_gap,id_grid=[9,11],
                             initial_lower=a.initial_lower,
                             initial_upper=a.initial_upper,
                             gain_targets=[[a.gain_target(u,i)[0] for u in a.anchors] for i in range(len(a.bounds))]),
             unicycle=dict(cruise=b.cruise,
                           heading_amplitude=b.amplitude,
                           frequency=b.frequency,
                           lateral_center=b.mid_y, phase=b.phase,longitudinal_scale=b.longitudinal_scale,
                           heading_domain=b.heading_domain,
                           tail_probability=b.tail,
                           initial_lower=b.initial_lower,
                           initial_upper=b.initial_upper,
                           LQR_Q=b.lqr_Q,
                           LQR_R=b.lqr_R,
                           physical_speed=[b.cruise+b.umin[0],b.cruise+b.umax[0]]),
             straight=dict(longitudinal_scale=c.longitudinal_scale,heading_domain=c.heading_domain),
             feasibility_tolerance=TOL,
             input_stop=CONTROL_TOL,relative_cost_stop=REL_COST_TOL,
             cost_decrease_tolerance=1e-10,
             injection_support_probability="deterministic challenge"))


def prepare(s, include_linear=True):
    ids, prefix = datasets(s)
    raw = []
    noise, pmf = s.noise()
    for j, u in enumerate(s.uid):
        for i, x in enumerate(s.idstates):
            raw.extend(
                dict(kind="id", prefix=s.M, state=i, input=j, omega=v, count=int(c))
                for v, c in zip(noise, ids[j, i]))
    for size, cc in prefix.items():
        for i in range(len(s.calstates)):
            for j in range(len(s.anchors)):
                raw.extend(
                    dict(kind="cal", prefix=size, state=i, input=j, omega=v, count=int(c))
                    for v, c in zip(noise, cc[i, j]))
    table(s.name + "_sample_counts.csv", raw)
    libs = {}
    common_model=None
    for linear in (False, True) if include_linear else (False,):
        model, rank, cond = fit(s, ids, linear)
        if linear and s.name=="unicycle":
            from common.static_linear import operating_linear_model
            model = operating_linear_model(s,common_model)
        if not linear:
            common_model=model
        reg = s.regularity(model)
        G = gains(s, model,linear=linear)
        lib = Library(s, model, prefix[s.Mcal], reg, G, s.alpha, linear)
        libs[linear] = lib
        ref, ur = s.reference(model, 160)
        if s.name=="oscillator" and not linear:
            s.shared_reference=ref[0].copy()
        terminal=lib.terminal_audit(ref,ur)
        cfg = dict(benchmark=s.name,
                   linear=linear,
                   mode=s.mode,
                   n=s.n,
                   m=s.m,
                   h=s.h,
                   dt=s.dt,
                   Nid=len(s.idstates),
                   M=s.M,
                   Ncal=len(s.calstates),
                   Mcal=s.Mcal,
                   nZ=len(s.bounds),
                   J=len(s.anchors),
                   N=s.N,
                   alpha=s.alpha,
                   eta=lib.eta,
                   beta=s.beta,
                   grid_T=s.T,
                   Pmax=s.Pmax,
                   Bmax=s.Bmax,
                   Q=s.Q,
                   R=s.R,
                   QN=s.QN,
                   state_H=s.H,
                   state_b=s.hx,
                   library=[s.library_low,s.library_high],
                   U=[s.umin, s.umax],
                   regions=s.bounds,
                   anchors=s.anchors,
                   calstates=s.calstates,
                   reference=ref,
                   reference_inputs=ur,
                   identification_states=s.idstates,
                   identification_inputs=s.uid,
                   seed=SEEDS,
                   noise_atoms=noise,
                   noise_probabilities=pmf,
                   noise_direction=s.noise_direction,
                   longitudinal_scale=getattr(s,"longitudinal_scale",1.),
                   cruise=getattr(s,"cruise",0.),
                   steps=s.steps,
                   rank=rank,
                   condition=cond,
                   A=model.A,
                   B=model.B,
                   P=lib.P,
                   K=lib.K,
                   a=lib.a,
                   kappa=lib.kap,
                   reg=reg,
                   cal=lib.cal,
                   lmi=lib.lmi,
                   rho=lib.rho,
                   kappa_bound=lib.kbar,
                   rho_eff=lib.reff,
                   screening=lib.screening,
                   dmax=lib.dmax,
                   wbar=lib.wbar,
                   tau_inf=lib.rinf,
                   rf=s.rf,
                   gamma=lib.gamma,
                   cQ=lib.cQ,
                   cR=lib.cR,
                   margins=terminal["margins"],terminal_regions=terminal["regions"],
                   reference_defect=float(terminal["defect"]),terminal_certified=terminal["verified"],
                   measured_mean_error=lib.audit_mean,
                   W1_coupling_upper=lib.audit_transport,
                   Delta=lib.delta,
                   centers=lib.cent,
                   regional_ed=lib.ed,
                   regional_ew=lib.ew,
                   thresholds=lib.grid,
                   Gamma=lib.table)
        save(s.name + ("_linear_audit.json" if linear else "_audit.json"), cfg)
    return libs, prefix


def row(ctrl, p, x, u, xp, w, k, flag, good, trial, elapsed, stratum="default"):
    s = ctrl.s
    e = x - ctrl.refs[k, :s.n]
    ue = u - ctrl.urefs[k]
    error=s.physical_error(e) if hasattr(s,"physical_error") else e
    velocity_error=s.drift_velocity_error(e) if hasattr(s,"drift_velocity_error") else error
    actual_u=u+(np.array([s.cruise,0.]) if hasattr(s,"cruise") else 0.)
    radii = p.d + p.w
    out = dict(trial=trial,
               k=k,
               stratum=stratum,
               omega=float(w),
               flag=flag,
               good="" if good is None else int(good),
               cost=float(np.sum(s.Q * e**2) + np.sum(s.R * ue**2)),
               err2=float(error @ error),
               drift_err2=float(velocity_error@velocity_error),
               effort=float(u @ u),
               physical_effort=float(actual_u@actual_u),
               J=p.J,
               baseline_J=ctrl.baseline,
               hard_margin=p.hard,
               state_margin=p.state,
               wall_gap=float(ctrl.hx[0 if s.n==2 else 1]-xp[0 if s.n==2 else 1]),
               state_violation=int(np.max(ctrl.H @ xp - ctrl.hx) > 2e-7),
               input_violation=int(np.min(np.minimum(s.umax - u, u - s.umin)) < -2e-7),
               measured_error=ctrl.lib.pnorm(s.lift(x) - p.z[0]),
               next_error=ctrl.lib.pnorm(s.lift(xp) - p.z[1]),
               tau1=radii[1],
               support1=p.r[1],
               tauN=radii[-1],
               supportN=p.r[-1],
               status=ctrl.status,
               decision_ms=elapsed,
               region=p.c[0]["s"],
               active_weights=int(np.sum(p.c[0]["w"] > 1e-8)),
               weight_sum=float(np.sum(p.c[0]["w"])),
               weight_min=float(np.min(p.c[0]["w"])),
               weight_reconstruction=norm(p.c[0]["w"] @ s.anchors - p.u[0]),
               **ctrl.counts)
    for name, a in [("x", x), ("next", xp), ("u", u), ("ref", ctrl.refs[k, :s.n]),
                    ("center1", p.z[1, :s.n]), ("weights", p.c[0]["w"])]:
        out.update({name + str(j): float(v) for j, v in enumerate(a)})
    return out


def run_trials(args, *, write=True, seed_offset=0):
    lib, method, tag, number = args
    ctrl = Controller(lib, method)
    s = ctrl.s
    rows = []
    plans = []
    noise, probs = s.noise()
    for trial in range(number):
        rng = np.random.default_rng(np.random.SeedSequence([SEEDS["closed_loop"]+seed_offset, trial, s.n]))
        x,stratum=s.initial_case(rng) if hasattr(s,"initial_case") else (s.initial(rng),"corridor")
        seq = rng.choice(noise, p=probs, size=s.steps)
        ctrl.reset()
        for k, w in enumerate(seq):
            start = perf_counter()
            u, p, flag, good = ctrl.step(x, k)
            elapsed = 1000 * (perf_counter() - start)
            xp = s.f(x, u) + s.noise_direction * w
            rows.append(row(ctrl, p, x, u, xp, w, k, flag, good, trial, elapsed,stratum))
            rows[-1]["support_wall_impossible"]=int(
                k==0 and s.name=="oscillator" and s.f(x,s.umin)[0]+lib.wbar>s.hx[0])
            if trial == 0 and tag == s.name + "_" + method:
                for i, c in enumerate(p.c):
                    plans.append(
                        dict(benchmark=s.name,
                             method=method,
                             trial=trial,
                             k=k,
                             i=i,
                             region=c["s"],
                             weights=json.dumps(c["w"].tolist()),
                             z=json.dumps(p.z[i].tolist()),
                             u=json.dumps(p.u[i].tolist()),
                             z_next=json.dumps(p.z[i + 1].tolist()),
                             a=c["a"],
                             kappa=c["kap"],
                             threshold_index=c["q"],
                             dbar=c["d"],
                             w_raw=c["risk"],
                             w_cap=c["cap"],
                             tau_d=p.d[i + 1],
                             tau_w=p.w[i + 1],
                             support=p.r[i + 1],
                             flag=flag))
            x = xp
    if write:
        table(tag + ".csv", rows)
    windows = [
        max(r["state_violation"] for r in rows[start + i:start + i + s.N])
        for start in range(0, len(rows), s.steps) for i in range(s.steps - s.N + 1)
    ]
    eligible = [
        max(r["state_violation"] for r in rows[start + i:start + i + s.N])
        for start in range(0, len(rows), s.steps) for i in range(s.steps - s.N + 1)
        if rows[start + i]["flag"] == "full"
    ]
    avg = lambda key: float(np.mean([v[key] for v in rows]))
    groups=np.reshape(rows,(number,s.steps))
    approach=[v for v in rows if v["stratum"]=="approach"]
    boundary=[p for p in groups if p[0]["stratum"]=="wall"]
    solves=sum(r["solves"] for r in rows)
    result = dict(name=tag,
                  method=method,
                  benchmark=s.name,
                  trials=number,
                  steps=s.steps,
                  N=s.N,
                  alpha=lib.alpha,
                  rmse=np.sqrt(avg("err2")),
                  drift_rmse=np.sqrt(avg("drift_err2")),
                  stage=avg("cost"),
                  effort=avg("effort"),
                  physical_effort=avg("physical_effort"),
                  joint_pct=100 * np.mean(windows),
                  windows=len(windows),
                  eligible_windows=len(eligible),
                  initial_joint_pct=100*np.mean([any(r["state_violation"] for r in p[:s.N]) for p in groups]),
                  full_start_joint_pct=100 * np.mean(eligible) if eligible else None,
                  input_pct=100 * avg("input_violation"),
                  full_pct=100 * np.mean([v["flag"] == "full" for v in rows]),
                  backup_pct=100 * np.mean([v["flag"] == "backup" for v in rows]),
                  no_plan_pct=100 * np.mean([v["flag"] == "no_plan" for v in rows]),
                  initial_full_pct=100*np.mean([p[0]["flag"]=="full" for p in groups]),
                  boundary_initial_full_pct=100*np.mean([p[0]["flag"]=="full" for p in boundary]) if boundary else None,
                  robust_first_step_impossible_pct=100*sum(p[0]["support_wall_impossible"] for p in groups)/number,
                  approach_stage=float(np.mean([v["cost"] for v in approach])) if approach else None,
                  approach_rmse=float(np.sqrt(np.mean([v["err2"] for v in approach]))) if approach else None,
                  approach_drift_rmse=float(np.sqrt(np.mean([v["drift_err2"] for v in approach]))) if approach else None,
                  active_pct=100*np.mean([abs(r["state_margin"])<=2e-5 and r["flag"]=="full" for r in rows]),
                  solver_avg=avg("solver_ms"),
                  solver_max=max(v["solver_ms"] for v in rows),
                  solve_wall_avg=avg("wall_solve_ms"),
                  solve_wall_max=max(v["wall_solve_ms"] for v in rows),
                  decision_avg=avg("decision_ms"),
                  decision_p95=float(np.percentile([v["decision_ms"] for v in rows],95)),
                  decision_max=max(v["decision_ms"] for v in rows),
                  deadline_miss_pct=100*np.mean([v["decision_ms"]>1000*s.dt for v in rows]),
                  avg_iters=avg("iterations"),
                  accepted_iters=avg("passes"),
                  seed_avg_iters=avg("seed_iters"),
                  main_avg_iters=avg("main_iters"),
                  max_iters=max(r["iterations"] for r in rows),
                  mean_per_solve_ms=sum(r["solver_ms"] for r in rows)/max(1,solves),
                  max_per_solve_ms=max(r["solve_max_ms"] for r in rows),
                  early_stop_input=sum(r["halt"]=="input" for r in rows),
                  early_stop_cost=sum(r["halt"]=="cost" for r in rows),
                  dpp=ctrl.solver.prob.is_dpp() if ctrl.solver else None,
                  compile_ms=ctrl.solver.compile_ms if ctrl.solver else None,
                  tauN=avg("tauN"),
                  supportN=avg("supportN"),
                  regions=sorted(set(r["region"] for r in rows)),
                  switches=sum(rows[k]["region"] != rows[k - 1]["region"] for k in range(1, len(rows))
                               if rows[k]["k"] > 0),
                  max_active=max(r["active_weights"] for r in rows),
                  min_weight=min(r["weight_min"] for r in rows),
                  max_weight_error=max(r["weight_reconstruction"] for r in rows))
    print(tag, "RMSE", round(result["rmse"], 5), "full", result["full_pct"], flush=True)
    return result, plans


def propagation(lib):
    s = lib.sys
    U = np.array([[-.27], [.22], [.39], [.07], [.19]])
    ctrl = Controller(lib, "proposed")
    x0 = np.array([.07, .32])
    z = s.lift(x0)
    p = ctrl.plan(z, U, 0., 0., 0, z)
    if not p.full:
        raise ValueError(f"Fixed propagation plan must be full: hard={p.hard:g}, state={p.state:g}")
    rng = np.random.default_rng(SEEDS["propagation"])
    noise, pr = s.noise()
    disturbances = rng.choice(noise, p=pr, size=(1000, s.N))
    states = np.tile(x0, (1000, 1))
    raw = []
    covered = np.ones(len(states), dtype=bool)
    stage = []
    for k, c in enumerate(p.c):
        inputs = U[k] + (s.lift(states) - p.z[k]) @ c["K"].T
        states = s.f(states, inputs) + disturbances[:, k, None] * s.noise_direction
        errors = lib.pnorm(s.lift(states) - p.z[k + 1],axis=1)
        hit = errors <= p.d[k + 1] + p.w[k + 1] + 1e-12
        covered &= hit
        raw.extend(
            dict(trial=t,
                 step=k + 1,
                 omega=disturbances[t, k],
                 error=v,
                 covered=int(hit[t]),
                 state1=states[t, 0],
                 state2=states[t, 1],
                 input=inputs[t, 0]) for t, v in enumerate(errors))
        stage.append(
            dict(step=k + 1,
                 u=U[k, 0],
                 tau=p.d[k + 1] + p.w[k + 1],
                 support=p.r[k + 1],
                 tau_inf=lib.rinf,
                 risk=c["risk"],
                 wbar=lib.wbar,
                 ratio=c["risk"] / lib.wbar,
                 coverage=np.mean(hit),
                 max_error=max(errors)))
    table("propagation_raw.csv", raw)
    table("propagation.csv", stage)
    save(
        "coverage.json",
        dict(joint=float(np.mean(covered)),
             paths=len(states),
             all_steps=stage,
             plan_hard_margin=p.hard,
             plan_state_margin=p.state,
             radius_order=bool(np.all(p.d + p.w <= p.r + 1e-12) and np.all(p.r <= lib.rinf + 1e-12)),
             support_contains=all(r["max_error"] <= r["support"] for r in stage)))
    rows = []
    for v in np.linspace(-1, 1, 121):
        kw = {}
        for method in ("proposed", "uniform"):
            c = lib.coefficients(z, np.array([v]), .03, method)
            kw.update({method + "_d": c["d"], method + "_risk": c["risk"], method + "_cap": c["cap"]})
        rows.append(dict(u=v, wbar=lib.wbar, **kw))
    table("input_scan.csv", rows)
    return stage
