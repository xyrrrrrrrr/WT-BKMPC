"""Replay the requested cases from the archived predictors, SDP, and calibration counts."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
from bench1_2d.system import Oscillator
from bench2_unicycle.system import Unicycle
from common.experiments import OUT, save, run_trials, table
from common.offline import Model, Gains, Library, SEEDS
from figures.plot_results import read, meta

FROZEN=("oscillator_audit.json","oscillator_linear_audit.json","oscillator_sample_counts.csv",
        "oscillator_proposed.csv","oscillator_nominal.csv","oscillator_robust.csv","oscillator_feedback.csv",
        "oscillator_uniform.csv","oscillator_alpha05.csv","oscillator_alpha10.csv","oscillator_alpha15.csv",
        "coverage.json","propagation.csv","propagation_raw.csv","stress.csv","stress_summary.json",
        "stress_design_search.csv","sensitivity.csv","unicycle_sample_counts.csv",
        "unicycle_straight_certificate_audit.json","unicycle_straight_certificate_sample_counts.csv",
        "unicycle_straight_certificate.csv","timing_oscillator_serial.csv")
def archived_library(system, linear=False):
    name=system.name+("_linear" if linear else "")
    audit=meta(name+"_audit.json")
    if system.name=="oscillator":
        system.shared_reference=np.array(meta("oscillator_audit.json")["reference"][0])
    model=Model(np.array(audit["A"]),np.array(audit["B"]))
    g=Gains(*(np.array(audit[k]) for k in ("P","K","a","kappa")),audit["lmi"])
    counts=[int(r["count"]) for r in read(system.name+"_sample_counts.csv")
            if r["kind"]=="cal" and int(r["prefix"])==system.Mcal]
    counts=np.array(counts).reshape(audit["Ncal"],audit["J"],-1)
    return Library(system,model,counts,audit["reg"],g,system.alpha,linear)


def pilot(spec):
    wall,low,high,amp,theta_low,theta_high,method,number=spec
    s=Unicycle()
    s.hx[1]=wall
    s.initial_lower[1],s.initial_upper[1]=low,high
    s.amplitude=amp
    s.initial_lower[2],s.initial_upper[2]=theta_low,theta_high
    start=time.perf_counter()
    lib=archived_library(s,method=="linear")
    try:
        metric,_=run_trials((lib,method,f"pilot_{wall}_{low}_{high}_{amp}_{method}",number),write=False,seed_offset=313)
    except RuntimeError as error:
        raise RuntimeError(f"Pilot {spec}: {error}") from error
    return {**dict(wall=wall,y_low=low,y_high=high,amplitude=amp,elapsed_s=time.perf_counter()-start),**metric}


def hashes():
    return {name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in FROZEN}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--heading-pilot",action="store_true")
    args=parser.parse_args()
    if args.pilot or args.heading_pilot:
        designs=[(.125,.089,.11,.055,.02,.069),(.128,.093,.114,.056,.02,.069),
                 (.132,.096,.116,.062,.02,.069),(.128,.089,.110,.060,.02,.069),
                 (.125,.084,.108,.057,.02,.069),(.131,.086,.116,.063,.02,.069),
                 (.123,.089,.111,.053,.02,.069),(.126,.087,.106,.057,.02,.069)]
        if args.heading_pilot:
            designs=[(.125,.084,.108,.057,.038,.090),(.123,.082,.105,.054,.038,.084),
                     (.126,.085,.108,.057,.045,.098),(.127,.085,.107,.059,.036,.09),
                     (.124,.076,.104,.056,.027,.090),(.122,.077,.101,.052,.030,.09)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tests=[(*config,m,12) for config in designs for m in ("proposed","robust","nominal","feedback","linear")]
            records=list(pool.map(pilot,tests))
        table("round3_heading_pilot.csv" if args.heading_pilot else "round3_pilot.csv",records)
        return
    start=time.perf_counter()
    before=meta("round3_frozen.json")
    if hashes()!=before["files"]:
        raise RuntimeError("Frozen results differ from the pre-run manifest")
    o,s=Oscillator(),Unicycle()
    jobs=[(archived_library(o,True),"linear","oscillator_linear",100)]
    front=archived_library(s)
    linear=archived_library(s,True)
    jobs.extend((linear if m=="linear" else front,m,"unicycle_"+m,100)
                for m in ("proposed","robust","nominal","linear","feedback"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run_trials,jobs))
    new={m["name"]:m for m,_ in results}
    old=read("performance.csv")
    table("performance.csv",sorted([r for r in old if r["name"] not in new]+list(new.values()),key=lambda r:r["name"]))
    plans=[r for r in read("representative_plans.csv") if r["benchmark"]+"_"+r["method"] not in new]
    for _,rows in results:
        plans.extend(rows)
    table("representative_plans.csv",sorted(plans,key=lambda r:(r["benchmark"],r["method"],int(r["k"]),int(r["i"]))))
    for lib in (front,linear):
        name="unicycle"+("_linear" if lib.linear else "")+"_audit.json"
        audit=meta(name)
        ref,u=s.reference(lib.model,160)
        check=lib.terminal_audit(ref,u)
        audit.update(state_b=s.hx,reference=ref,reference_inputs=u,reference_defect=check["defect"],
                     terminal_regions=check["regions"],margins=check["margins"],terminal_certified=check["verified"])
        save(name,audit)
    timing,_=run_trials((front,"proposed","timing_unicycle_serial",12))
    table("serial_timing.csv",[r for r in read("serial_timing.csv") if r["benchmark"]!="unicycle"]+[timing])
    params=meta("design_parameters.json")
    params["unicycle"].update(initial_lower=s.initial_lower,initial_upper=s.initial_upper,
                              heading_amplitude=s.amplitude,lateral_center=s.mid_y)
    save("design_parameters.json",params)
    if hashes()!=before["files"]:
        raise RuntimeError("Replay changed a frozen result")
    save("round3_execution.json",dict(replay_seconds=time.perf_counter()-start,workers=args.workers,
                                     frozen_files_verified=len(FROZEN),wall=s.hx[1]))


if __name__=="__main__":
    main()
