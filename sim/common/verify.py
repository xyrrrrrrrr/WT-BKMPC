"""Recompute the offline certificate, raw rollout metrics, and both rounds of gates."""

from itertools import product
import numpy as np
from scipy.stats import beta
from common.experiments import OUT,save,table
from common.offline import metric_factors
from figures.plot_results import read,meta


def check_certificate(cfg, plant, sample_file):
    A,B,K,P=(np.asarray(cfg[k]) for k in ("A","B","K","P"))
    root,invroot=metric_factors(P)
    c=np.linalg.norm(root,2)
    n,m,h=(cfg[key] for key in ("n","m","h"))
    I=np.eye(h)
    X=np.linalg.inv(P)
    regular=cfg["reg"]
    state_proj=np.linalg.norm(np.asarray(cfg["state_H"])@invroot[:n],axis=1)
    noise=np.asarray(cfg["noise_atoms"])
    p_true=np.asarray(cfg["noise_probabilities"])
    support=regular["Lphi"]*(noise[-1]-noise[0])*np.linalg.norm(plant.noise_direction)
    rho,kappa=cfg["rho"],cfg["kappa_bound"]
    size=cfg["Mcal"]
    cal=cfg["cal"]
    cells=cal["L"]
    prob=cal["beta_anchor"]
    log_cells=cells*np.log(2)+np.log1p(-2*np.exp(-cells*np.log(2)))-np.log(prob)
    ed=support*np.sqrt(2*np.log(2/prob)/size)
    zeta=min(support,2*regular["Lphi"]*cal["tau_w"]+support*np.sqrt(log_cells/(2*size)))
    freq=np.array([int(r["count"]) for r in read(sample_file)
                   if r["kind"]=="cal" and int(r["prefix"])==size])
    freq=freq.reshape(cfg["nZ"],cfg["J"],len(noise))/size
    eh,ek=[],[]
    cd,ra,rw,tabs,amax,kmax,derr,werr=[],[],[],[],[],[],[],[]
    for j,bounds in enumerate(cfg["regions"]):
        anchor=np.array(cfg["calstates"][j])
        corners=np.array(list(product(*np.asarray(bounds).T)))
        delta=np.max(np.linalg.norm(corners[:,:n]-anchor,axis=1))
        for i,v in enumerate(cfg["anchors"]):
            matrix=A+np.tensordot(v,B,axes=1)
            gain=K[j,i]
            Y=gain@X
            bb= B @ np.r_[1.,plant.lift(anchor)]
            assert bb.shape==(m,h)
            ek.append(np.linalg.eigvalsh(np.block([[kappa**2*np.eye(m),Y],[Y.T,X]]))[0])
            kappanorm=np.linalg.norm(gain@invroot,2)
            contractions=[]
            for z in corners:
                mat=matrix[:,1:]+(B@np.r_[1.,z]).T@gain
                E=mat@X
                eh.append(np.linalg.eigvalsh(np.block([[rho**2*X,E.T],[E,X]]))[0])
                contractions.append(np.linalg.norm(root@mat@invroot,2))
            amax.append(max(contractions)-cfg["a"][j][i])
            kmax.append(kappanorm-cfg["kappa"][j][i])
            succ=plant.f(anchor,v)+noise[:,None]*plant.noise_direction
            resid=plant.lift(succ)-matrix@np.r_[1.,plant.lift(anchor)]
            mean=freq[j,i]@resid
            true_mean=p_true@resid
            error=np.linalg.norm(mean-true_mean)
            coupling=np.abs(np.cumsum(p_true-freq[j,i])[:-1])@np.linalg.norm(np.diff(resid,axis=0),axis=1)
            derr.append(error)
            werr.append(error+coupling)
            cd.append(np.linalg.norm(mean-np.array(cfg["centers"][j][i])))
            er=ed+regular["Ldx"]*delta
            ew=ed+zeta+regular["Lwx"]*delta
            ra.append((np.linalg.norm(root@mean),er))
            rw.append(abs(ew-cfg["regional_ew"][j][i]))
            thr=np.array(cfg["thresholds"])
            normed=np.linalg.norm((resid-mean)@root,axis=1)
            gamma=thr+freq[j,i]@np.maximum(normed[:,None]-thr,0.)/cfg["eta"]
            tabs.append(max(abs(gamma-cfg["Gamma"][j][i])))
    dmax=max(center+c*radius for center,radius in ra)
    dmax+=.5*c*regular["Hdu"]*np.linalg.norm(np.subtract(*cfg["U"]))**2
    reff=rho+regular["Ldu"]*kappa
    screen=reff+c*np.linalg.norm(invroot[:n],2)*regular["Ldx"]
    rinf=(dmax+c*support)/(1-reff) if reff<1 else None
    eb=np.linalg.eigvalsh(X-I)[0]
    defects=[]
    zref=np.array(cfg["reference"])
    uref=np.array(cfg["reference_inputs"])
    for z,u,z_next in zip(zref,uref,zref[1:]):
        matrix=A+np.tensordot(u,B,axes=1)
        defects.append(np.linalg.norm(root@(matrix@np.r_[1.,z]-z_next)))
    radii_error=max(abs(ed-cal["ed"]),abs(ed+zeta-cal["ew"]),abs(dmax-cfg["dmax"]),
                    abs(support*c-cfg["wbar"]))
    margins=None
    if rinf is not None and cfg["margins"] is not None:
        ball=rinf+cfg["rf"]
        selected=np.asarray(cfg["regions"])[np.asarray(cfg["terminal_regions"])]
        p=np.linalg.norm(invroot,axis=1)
        lo,hi=np.array(cfg["U"])
        H=np.array(cfg["state_H"])
        margins=dict(
            region=float(np.min(np.minimum(zref-selected[:,0],selected[:,1]-zref)-ball*p)),
            state=float(np.min(cfg["state_b"]-zref[:,:n]@H.T-ball*state_proj)),
            input=float(np.min(np.minimum(hi-uref,uref-lo)-kappa*ball)))
        radii_error=max(radii_error,abs(rinf-cfg["tau_inf"]),
                        *(abs(value-cfg["margins"][key]) for key,value in margins.items()))
    event=max(derr)<=ed and max(werr)<=ed+zeta
    lmi=(min(eh)>0 and min(ek)>0 and eb>=-2e-8 and max(abs(np.array(amax)))<1e-8 and
         max(abs(np.array(kmax)))<1e-8)
    design=np.column_stack([np.ones(cfg["Nid"]),plant.lift(np.asarray(cfg["identification_states"]))])
    rank=np.linalg.matrix_rank(design)
    errors=max(radii_error,max(cd),max(rw),max(tabs))
    terminal=bool(margins is not None and min(margins.values())>0 and max(defects)<1e-10
                  and screen<1 and lmi)
    return dict(min_contraction_eigenvalue=min(eh),min_gain_eigenvalue=min(ek),min_X_eigenvalue=eb,
                lmi=lmi,calibration_event=event,terminal_certified=terminal,rank=rank,
                condition=np.linalg.cond(design),formula_max_discrepancy=errors,
                recomputed_ed=ed,recomputed_zeta=zeta,actual_mean_error=max(derr),
                actual_W1_coupling=max(werr),recomputed_dmax=dmax,recomputed_rinf=rinf,
                rho_eff=reff,screening=screen,recomputed_terminal_margins=margins,
                reference_defect=max(defects),raw_histogram_center_error=max(cd),
                raw_histogram_CVaR_table_error=max(tabs))


def verify():
    from bench1_2d.system import Oscillator
    from bench2_unicycle.system import Unicycle,StraightCruise
    a=meta("oscillator_audit.json")
    b=meta("unicycle_audit.json")
    c=meta("unicycle_straight_certificate_audit.json")
    osc=check_certificate(a,Oscillator(),"oscillator_sample_counts.csv")
    robot=check_certificate(b,Unicycle(),"unicycle_sample_counts.csv")
    straight=check_certificate(c,StraightCruise(),"unicycle_straight_certificate_sample_counts.csv")
    st=meta("coverage.json")
    stress=meta("stress_summary.json")
    raw=read("propagation_raw.csv")
    paths=np.ones(st["paths"],dtype=bool)
    for r in raw:
        paths[int(r["trial"])] &= float(r["error"])<=st["all_steps"][int(r["step"])-1]["tau"]+1e-12
    successes=int(paths.sum())
    count=len(paths)
    ci=[beta.ppf(.025,successes,count-successes+1) if successes else 0.,
        beta.ppf(.975,successes+1,count-successes) if successes<count else 1.]
    ratios=np.array([r["ratio"] for r in st["all_steps"]])
    perf={r["name"]:r for r in read("performance.csv")}
    pairing={}
    ref_equal={}
    discrepancy=0.
    weight_error=0.
    total=0
    by_trial={}
    stops={}
    example_checks=[]
    regimes=[]
    controls={}
    for name,r in perf.items():
        records=read(name+".csv")
        total+=len(records)
        n=2 if r["benchmark"]=="oscillator" else 3
        group=r["benchmark"]
        # Include the actual physical state at the common starting instant only.
        keys=[(v["trial"],v["k"],v["omega"],v["stratum"],
               tuple(v[f"x{i}"] for i in range(n)) if v["k"]=="0" else ()) for v in records]
        refs=[tuple(v[f"ref{i}"] for i in range(n)) for v in records]
        k0,t0=by_trial.setdefault(group,(keys,refs))
        pairing[group]=pairing.get(group,True) and keys==k0
        ref_equal[group]=ref_equal.get(group,True) and refs==t0
        steps,N=int(r["steps"]),int(r["N"])
        violations=np.array([int(v["state_violation"]) for v in records]).reshape(-1,steps)
        windows=np.lib.stride_tricks.sliding_window_view(violations,N,axis=1).max(axis=-1)
        full=np.array([v["flag"]=="full" for v in records]).reshape(-1,steps)
        eligible=full[:,:windows.shape[1]]
        if np.any(eligible):
            discrepancy=max(discrepancy,abs(100*np.mean(windows[eligible])-float(r["full_start_joint_pct"])))
        if group=="unicycle" or name in ("oscillator_linear","oscillator_feedback"):
            controls[name]=np.array([[float(v[f"u{i}"]) for i in range(1 if n==2 else 2)] for v in records])
        if group=="oscillator" and "alpha" not in name:
            trial_records=np.array(records).reshape(-1,steps)
            for stratum,description in (("approach","Regime I"),("wall","Regime II")):
                select=np.array([v[0]["stratum"]==stratum for v in trial_records])
                selected=trial_records[select].ravel()
                feedback=r["method"]=="feedback"
                regimes.append(dict(regime=description,method=r["method"],trials=int(select.sum()),
                                     rmse=np.sqrt(np.mean([float(v["err2"]) for v in selected])),
                                     stage=np.mean([float(v["cost"]) for v in selected]),
                                     joint_pct=100*np.mean(windows[select]),
                                     initial_full_pct=None if feedback else 100*np.mean(full[select,0]),
                                     full_pct=None if feedback else 100*np.mean(full[select])))
        observed=[np.sqrt(np.mean([float(v["err2"]) for v in records])),
                  np.mean([float(v["cost"]) for v in records]),100*np.mean(windows),
                  100*np.mean([v["flag"]=="full" for v in records])]
        discrepancy=max(discrepancy,max(abs(np.subtract(observed,[float(r[k]) for k in ("rmse","stage","joint_pct","full_pct")]))))
        weight_error=max(weight_error,max(float(v["weight_reconstruction"]) for v in records))
        stop_cap=int(r["max_iters"])
        stops[name]=stop_cap<=5
        if name in ("oscillator_proposed","unicycle_straight_certificate"):
            q=a if n==2 else c
            b2=(q["cQ"]+q["cR"])*q["tau_inf"]**2
            J=np.array([float(v["J"]) for v in records]).reshape(-1,steps)
            cost=np.array([float(v["cost"]) for v in records]).reshape(-1,steps)
            t=np.arange(1,steps+1)
            average=(np.sqrt(J[:,:1]/t)+np.sqrt(b2))**2
            example_checks.append(dict(name=name,max_J_increase=float(np.max(np.diff(J,axis=1))),
                 max_average_excess=float(np.max(np.cumsum(cost,axis=1)/t-average)),
                 zero_input_violations=all(v["input_violation"]=="0" for v in records)))
    proposed=perf["oscillator_proposed"]
    nominal=perf["oscillator_nominal"]
    robust=perf["oscillator_robust"]
    uniform=perf["oscillator_uniform"]
    up=perf["unicycle_proposed"]
    un=perf["unicycle_nominal"]
    ur=perf["unicycle_robust"]
    ul=perf["unicycle_linear"]
    feedback=perf["oscillator_feedback"]
    robot_feedback=perf["unicycle_feedback"]
    f=lambda r,k:float(r[k])
    all_alpha=[perf[f"oscillator_alpha{j:02d}"] for j in (5,10,15)]+[proposed]
    costs=np.array([f(r,"stage") for r in all_alpha])
    rmse=np.array([f(r,"rmse") for r in all_alpha])
    drift_rmse=np.array([f(r,"drift_rmse") for r in all_alpha])
    gap=f(proposed,"initial_full_pct")-f(robust,"initial_full_pct")
    uniform_gap=100*(f(uniform,"stage")/f(proposed,"stage")-1)
    robust_gap=100*(f(robust,"stage")/f(proposed,"stage")-1)
    sensitivity=read("sensitivity.csv")
    gates=[
        osc["lmi"] and osc["terminal_certified"] and osc["calibration_event"] and osc["formula_max_discrepancy"]<1e-10
        and osc["rank"]==a["h"]+1 and osc["condition"]<5e3 and a["nZ"]>=2,
        count>=1000 and successes/count>=1-a["alpha"] and max(ratios)<1 and st["radius_order"]
        and st["support_contains"] and st["plan_hard_margin"]>=-2e-7 and st["plan_state_margin"]>=-2e-7,
        all(pairing.values()) and all(ref_equal.values()) and min(int(r["trials"]) for r in perf.values())>=100
        and stress["elapsed_steps"] is not None and stress["elapsed_steps"]<=stress["limit"]
        and stress["zero_input_violations"] and stress["max_J_increase"]<1e-7 and stress["max_avg_excess"]<1e-7,
        len(sensitivity)>=9 and f(uniform,"tauN")>=f(proposed,"tauN")-1e-7,
    ]
    targets=dict(
        round3_robot_proposed=f(up,"initial_full_pct")>=85 and f(up,"full_pct")>=95 and
            f(up,"joint_pct")<100*b["alpha"] and f(up,"input_pct")==0 and
            up["full_start_joint_pct"]!="" and f(up,"full_start_joint_pct")<=2,
        round3_robot_robust=25<=f(ur,"full_pct")<=75 and
            all(f(ur,k)>f(up,k) for k in ("stage","rmse")),
        round3_robot_nominal=15<=f(un,"joint_pct")<=35,
        round3_robot_feedback=20<=f(robot_feedback,"joint_pct")<=50,
        round3_robot_linear=(f(ul,"full_pct")<f(up,"full_pct") and f(ul,"stage")>f(up,"stage")
            and f(ul,"joint_pct")>f(up,"joint_pct") and
            np.max(np.abs(controls["unicycle_robust"]-controls["unicycle_linear"]))>1e-4),
        oscillator_nominal_joint_window_target=15<=f(nominal,"joint_pct")<=45,
        oscillator_feedback_separation=f(feedback,"joint_pct")>=15 or f(feedback,"stage")>=1.08*f(proposed,"stage"),
        oscillator_proposed_safety=f(proposed,"joint_pct")<=10 and f(proposed,"input_pct")==0,
        oscillator_robust_separation=gap>=5 or (robust_gap>=8 and f(robust,"rmse")>f(proposed,"rmse")),
        oscillator_uniform_cost_separation=abs(uniform_gap)>=1.,
        oscillator_risk_stage_decreases=bool(np.all(np.diff(costs)<0)),
        oscillator_risk_rmse_decreases=bool(np.all(np.diff(rmse)<0)),
        oscillator_multiple_regions=f(proposed,"switches")>0 and a["nZ"]>=2,
        robot_cruise_SDP_and_screening=robot["lmi"] and robot["screening"]<1,
        robot_S_bend_terminal=robot["terminal_certified"],
        robot_straight_full_certificate=straight["terminal_certified"] and straight["calibration_event"],
        robot_nominal_joint_window_target=15<=f(un,"joint_pct")<=40,
        robot_proposed_safety=f(up,"joint_pct")<100*b["alpha"] and f(up,"input_pct")==0,
        robot_proposed_outperforms_robust=all(f(up,k)<f(ur,k) for k in ("rmse","stage")) and f(up,"full_pct")>f(ur,"full_pct"),
        robot_proposed_outperforms_linear=all(f(up,k)<f(ul,k) for k in ("rmse","stage")) and f(up,"full_pct")>f(ul,"full_pct"),
        robot_proposed_outperforms_feedback=all(f(up,k)<f(robot_feedback,k) for k in ("rmse","stage")),
        scp_budget=all(stops.values()) and f(proposed,"accepted_iters")>1 and f(up,"accepted_iters")>1,
        )
    result=dict(gates={f"Gate {i+1}":"PASS" if value else "FAIL" for i,value in enumerate(gates)},
                targets=targets,offline=dict(oscillator=osc,unicycle=robot,straight=straight),
                raw_rollout_rows=total,paired_disturbances_and_initial_states=all(pairing.values()),
                common_physical_reference=all(ref_equal.values()),metric_discrepancy=discrepancy,
                successes=successes,clopper_pearson95=ci,strict_shrink_percent=100*(1-ratios.mean()),
                robust_cost_gap_pct=robust_gap,robust_initial_gap_pp=gap,uniform_cost_gap_pct=uniform_gap,
                risk_stage=costs,risk_rmse=rmse,risk_drift_rmse=drift_rmse,
                largest_barycentric_reconstruction_error=weight_error,certified_rollout_checks=example_checks)
    from refine import hashes
    frozen=meta("round3_frozen.json")["files"]
    result["frozen_hashes_verified"]=hashes()==frozen
    figures=meta("figure_qa.json")
    result["figure_qa_verified"]=figures["pass_all"] and len(figures["figures"])==6
    result["oscillator_linear_feedback_max_control_difference"]=float(np.max(np.abs(
        controls["oscillator_linear"]-controls["oscillator_feedback"])))
    if not result["frozen_hashes_verified"] or not result["figure_qa_verified"]:
        raise RuntimeError("Frozen results or figure validation failed")
    regimes.sort(key=lambda r:(r["regime"],r["method"]))
    table("round3_regimes.csv",regimes)
    if (OUT/"round4_execution.json").exists():
        result["round4"]=verify_three_phase()
    if (OUT/"plotted_tube_slices.csv").exists():
        result["plotted_tube_envelopes"]=verify_plotted_tubes()
    if (OUT/"solver_budget_comparison.csv").exists():
        result["solver_budget"]=verify_solver_budget()
    save("verification.json",result)
    return result


def verify_solver_budget():
    from three_phase import ThreePhaseOscillator, ThreePhaseUnicycle

    plants={plant.name:plant for plant in (ThreePhaseOscillator(),ThreePhaseUnicycle())}
    cases=meta("round4_execution.json")["cases"]
    summary=read("solver_budget_comparison.csv")
    assert len(summary)==8
    for data in summary:
        name=data["name"]
        rows=read(name+".csv")
        plant=plants[data["benchmark"]]
        assert len(rows)==100*plant.steps
        assert [(int(r["trial"]),int(r["k"])) for r in rows]==[
            (trial,step) for trial in range(100) for step in range(plant.steps)]

        def array(prefix,count):
            return np.array([[float(r[f"{prefix}{i}"]) for i in range(count)] for r in rows])

        x,xp,u=array("x",plant.n),array("next",plant.n),array("u",plant.m)
        case=cases[plant.name]
        ref=np.tile(np.array(case["ref"])[:plant.steps,:plant.n],(100,1))
        uref=np.tile(np.array(case["inputs"])[:plant.steps],(100,1))
        omega=np.array([float(r["omega"]) for r in rows])
        assert np.array_equal(array("ref",plant.n),ref)
        assert np.allclose(xp,plant.f(x,u)+omega[:,None]*plant.noise_direction,rtol=0,atol=1e-12)
        assert max(int(r["iterations"]) for r in rows)<=int(data["Pmax"])
        error=x-ref
        physical=plant.physical_error(error) if hasattr(plant,"physical_error") else error
        bad=(xp@plant.H.T-plant.hx).max(axis=1).reshape(100,plant.steps)>2e-7
        windows=np.lib.stride_tricks.sliding_window_view(bad,plant.N,axis=1).any(axis=-1)
        metrics=dict(rmse=np.sqrt(np.sum(physical**2,axis=1).mean()),
                     stage=np.mean(np.sum(error**2*plant.Q,axis=1)+np.sum((u-uref)**2*plant.R,axis=1)),
                     joint_pct=100*windows.mean(),
                     input_pct=100*np.any((u<plant.umin-2e-7)|(u>plant.umax+2e-7),axis=1).mean(),
                     full_pct=100*np.mean([r["flag"]=="full" for r in rows]))
        for key,value in metrics.items():
            if not np.isclose(float(data[key]),value,rtol=0,atol=1e-9):
                raise RuntimeError(f"{name}: independently computed {key} differs")
    return dict(verified=True,rollouts_per_configuration=100,configurations=len(summary))


def verify_three_phase():
    from three_phase import METHODS, ThreePhaseOscillator, ThreePhaseUnicycle, snapshots

    raw=meta("round4_execution.json")
    runs={r["name"]:r for r in read("round4_performance.csv")}
    frozen=snapshots()==meta("round4_frozen.json")["files"]
    if not frozen:
        raise RuntimeError("Fourth-round frozen artifacts changed")
    checks={}
    segments=[]
    for plant in (ThreePhaseOscillator(),ThreePhaseUnicycle()):
        name=plant.name
        info=raw["cases"][name]
        steps=info["steps"]
        coordinate=0 if plant.n==2 else 1
        audit=meta(name+"_audit.json")
        projection=np.sqrt(np.linalg.inv(np.array(audit["P"]))[coordinate,coordinate])
        ref=np.array(info["ref"])
        degree=steps//3
        outside=ref[:steps,coordinate]>info["upper_wall"]
        if not np.array_equal(outside,np.repeat([False,True,False],degree)):
            raise RuntimeError(f"{name}: reference does not follow the three specified thirds")
        if not np.allclose(ref[-1,:plant.n],info["terminal"][:plant.n],atol=1e-10):
            raise RuntimeError(f"{name}: target does not return to the terminal equilibrium")
        if plant.n==2 and getattr(plant,"measure_initial",False):
            inputs=np.array(info["inputs"])
            residual=plant.f(ref[:-1,:plant.n],inputs[:-1])[:,0]-ref[1:,0]
            if np.max(np.abs(residual))>1e-12:
                raise RuntimeError("Oscillator position and reference input disagree")
        same=None
        commands={}
        results={}
        for method in METHODS:
            key=f"round4_{name}_{method}"
            rows=read(key+".csv")
            metric=runs[key]
            expected=[(j,i) for j in range(100) for i in range(steps)]
            if [(int(r["trial"]),int(r["k"])) for r in rows]!=expected:
                raise RuntimeError(f"{key}: expected 100 complete trials")
            matrix=lambda key,length:np.array([[float(r[key+str(i)]) for i in range(length)] for r in rows])
            x,xp=matrix("x",plant.n),matrix("next",plant.n)
            u=matrix("u",plant.m)
            commands[method]=u
            w=np.array([float(r["omega"]) for r in rows])
            if same is None:
                same=(x[::steps,:],w)
            if not np.array_equal(x[::steps,:],same[0]) or not np.array_equal(w,same[1]):
                raise RuntimeError(f"{key}: random inputs differ across methods")
            refs=matrix("ref",plant.n)
            if not np.array_equal(refs,np.tile(ref[:steps,:plant.n],(100,1))):
                raise RuntimeError(f"{key}: MPC references differ")
            if not np.allclose(plant.f(x,u)+w[:,None]*plant.noise_direction,xp,atol=1e-12,rtol=0):
                raise RuntimeError(f"{key}: physical transition mismatch")
            flag=np.array([r["flag"] for r in rows]).reshape(100,steps)
            state=(xp@plant.H.T-plant.hx).max(axis=1).reshape(100,steps)>2e-7
            hard=np.any((u<plant.umin-2e-7)|(u>plant.umax+2e-7),axis=1)
            windows=np.lib.stride_tricks.sliding_window_view(state,plant.N,axis=1).any(axis=-1)
            exact=dict(joint_pct=100*windows.mean(),full_pct=100*(flag=="full").mean(),
                       input_pct=100*hard.mean(),initial_full_pct=100*(flag[:,0]=="full").mean())
            error=x-refs
            physical=plant.physical_error(error) if hasattr(plant,"physical_error") else error
            ur=np.tile(np.array(info["inputs"])[:steps],(100,1))
            stage=np.sum(error**2*plant.Q,axis=-1)+np.sum((u-ur)**2*plant.R,axis=-1)
            square=(physical**2).sum(axis=-1)
            exact.update(stage=stage.mean(),rmse=np.sqrt(square.mean()))
            if method in ("proposed","robust"):
                radius=np.array([float(r["tau1" if method=="proposed" else "support1"]) for r in rows])
                upper=matrix("center1",plant.n)[:,coordinate]+projection*radius
                gaps=(info["upper_wall"]-upper).reshape(100,steps)[:,degree:2*degree]
                accepted=gaps[(flag=="full")[:,degree:2*degree]]
                if not len(accepted) or accepted.min() < -3e-7:
                    raise RuntimeError(f"{key}: verified first-step tubes exceed the wall")
                exact["middle_tube_min_wall_gap"]=float(accepted.min())
                exact["middle_tube_median_wall_gap"]=float(np.median(accepted))
            for label,value in exact.items():
                if label.startswith("middle_tube_"):
                    continue
                if not np.isclose(value,float(metric[label]),rtol=0,atol=1e-9):
                    raise RuntimeError(f"{key}: independently computed {label} differs")
            for index,label in enumerate(("safe_in","outside_reference","safe_out")):
                block=slice(index*degree,(index+1)*degree)
                segments.append(dict(benchmark=name,method=method,phase=label,
                                     rmse=np.sqrt(square.reshape(100,steps)[:,block].mean()),
                                     stage=stage.reshape(100,steps)[:,block].mean(),
                                     state_violation_pct=100*state[:,block].mean(),
                                     full_pct=100*(flag[:,block]=="full").mean()))
            results[method]=exact
        wt,robust,linear,nominal=(results[m] for m in METHODS)
        checks[name]=dict(proposed=wt["full_pct"]>=(95 if plant.n==2 else 90) and
            wt["joint_pct"]<=5 and wt["input_pct"]==0,
            nominal=nominal["joint_pct"]>=20,robust=robust["stage"]>wt["stage"] and robust["rmse"]>wt["rmse"],
            linear=(linear["full_pct"]<wt["full_pct"] and (plant.n==2 or
                    (linear["stage"]>wt["stage"] and linear["rmse"]>wt["rmse"] and linear["joint_pct"]>wt["joint_pct"]))),
            linear_distinct_from_robust=not np.array_equal(commands["robust"],commands["linear"]),
            terminal_anchor_certified=info["terminal_audit"]["verified"],
            mid_phase_upper_wall_gap={m:{summary:results[m][f"middle_tube_{summary}_wall_gap"]
                                        for summary in ("min","median")} for m in ("proposed","robust")})
    table("round4_segments.csv",segments)
    return dict(frozen_hashes_verified=frozen,cases=checks)


def verify_plotted_tubes():
    cases=meta("round4_execution.json")["cases"]
    qa=meta("figure_qa.json")["tube_envelopes"]
    slices=read("plotted_tube_slices.csv")
    envelopes=read("plotted_tube_envelopes.csv")
    for case,info in cases.items():
        for method in ("proposed","robust"):
            source=[r for r in slices if r["benchmark"]==case and r["method"]==method]
            band=[r for r in envelopes if r["benchmark"]==case and r["method"]==method]
            assert len(band)==info["steps"]
            horizon=meta(case+"_audit.json")["N"]
            assert all(1<=int(r["horizon"])<=horizon for r in source)
            for r in source:
                p,i,k=(int(r[key]) for key in ("plan_step","horizon","step"))
                center,radius,lo,hi=(float(r[key]) for key in ("center","radius","lower","upper"))
                assert p+i==k and radius>=0 and lo==center-radius and hi==center+radius
                assert hi<=info["upper_wall"]+3e-7 and lo>=info["lower_wall"]-3e-7
            gaps=[]
            covered=0
            for row in band:
                step=int(row["step"])
                assert all(row["trial"]==r["trial"] for r in source)
                candidates=[r for r in source if int(r["step"])==step]
                lo,hi=(float(row[key]) for key in ("lower","upper"))
                if candidates:
                    assert lo==min(float(r["lower"]) for r in candidates)
                    assert hi==max(float(r["upper"]) for r in candidates)
                    covered+=1
                    if 8<=step<16:
                        gaps.append(info["upper_wall"]-hi)
                else:
                    assert np.isnan(lo) and np.isnan(hi)
            assert covered==qa[case][method]["covered_steps"]
            if gaps:
                assert min(gaps)==qa[case][method]["middle_min_gap"]
            if method=="proposed":
                assert covered==info["steps"] and abs(min(gaps))<=3e-7
    return qa


if __name__=="__main__":
    verify()
