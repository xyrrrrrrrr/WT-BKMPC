"""Exact rollout, rowwise tube inclusions, DPP branch SOCP, and guarded return."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from numpy.linalg import norm
import cvxpy as cp

TOL = 2e-7
CONTROL_TOL = 1e-4
REL_COST_TOL = 1e-5



@dataclass
class Plan:
    z: np.ndarray
    u: np.ndarray
    r: np.ndarray
    d: np.ndarray
    w: np.ndarray
    c: list
    J: float
    hard: float
    state: float

    @property
    def full(self):
        return min(self.hard, self.state) >= -TOL


class Controller:

    def __init__(self, lib, method):
        self.lib, self.s, self.model, self.method = lib, lib.sys, lib.model, method
        self.terminal_refs, self.terminal_inputs = self.s.reference(self.model, 160)
        tracking = getattr(self.s, "tracking_reference", None)
        self.refs, self.urefs = (tracking if tracking else self.s.reference)(self.model, 160)
        self.terminal=lib.terminal_audit(self.terminal_refs,self.terminal_inputs)
        self.strict=self.terminal["verified"] and method in ("proposed","robust","uniform")
        self.soft_fallback = tracking is not None or self.s.name == "unicycle" or (
            self.s.name == "oscillator" and method == "linear")
        self.measure_initial = getattr(self.s, "measure_initial", False)
        self.gamma=lib.gamma if self.terminal["verified"] else lib.cQN
        self.H,self.hx=self.s.H.copy(),self.s.hx.copy()
        self.hnorm=lib.state_proj
        self.reset()
        self.solver = None if method == "feedback" else TubeSOCP(self)

    def reset(self):
        self.last = None
        self.counts = dict(iterations=0, passes=0, solver_ms=0., wall_solve_ms=0., solves=0,
                           solve_min_ms=0.,solve_max_ms=0.,seed_iters=0,main_iters=0,halt="not_entered")
        self.status = "not_run"

    def reference_gain(self, z, u):
        return self.lib.coefficients(z, u, 0., self.method)["K"]

    def plan(self, z0, us, d0, r0, k, measured, regions=None):
        s, l = self.s, self.lib
        z = [np.array(z0)]
        r = [max(float(r0), 0.)]
        d = [max(float(d0), 0.)]
        w = [0.]
        hard = min(d[0] - l.pnorm(z[0] - measured), r[0] - d[0])
        if self.strict: hard = min(hard, l.rinf - r[0])
        state = np.inf
        coeff = []
        for i, u in enumerate(us):
            c = l.coefficients(z[-1], u, r[-1], self.method, None if regions is None else regions[i])
            K = c["K"]
            box = s.bounds[c["s"]]
            hard = min(hard, float(np.min(np.minimum(s.umax - u, u - s.umin) - r[-1] * norm(K@l.invroot, axis=1))),
                       float(np.min(z[-1] - box[0] - r[-1]*l.coord_proj)), float(np.min(box[1] - z[-1] - r[-1]*l.coord_proj)))
            support_w = 0. if self.method == "nominal" else l.wbar
            r.append(c["a"] * r[-1] + c["d"] + support_w)
            d.append(c["a"] * d[-1] + c["d"])
            w.append(c["a"] * w[-1] + c["cap"])
            z.append(self.model.step(z[-1], u))
            radius = r[-1] if self.method == "robust" else d[-1] + w[-1]
            state = min(state, float(np.min(self.hx - self.H @ z[-1][:s.n] - self.hnorm * radius)))
            coeff.append(c)
        z, us = np.array(z), np.asarray(us)
        ref = self.refs[k:k + s.N + 1]
        ut = self.urefs[k:k + s.N]
        terminal = self.terminal_refs[k+s.N]
        hard = min(hard, s.rf - l.pnorm(z[-1] - terminal))
        J = np.sum((z[:-1, :s.n] - ref[:-1, :s.n])**2 * s.Q) + np.sum(
            (us - ut)**2 * s.R) + self.gamma * l.pnorm(z[-1] - terminal)**2
        return Plan(z, us, np.array(r), np.array(d), np.array(w), coeff, float(J), hard, state)

    def guess(self, measured, k):
        s=self.s
        z=measured
        inputs=[]
        for i in range(s.N):
            ref,u=self.refs[k+i],self.urefs[k+i]
            K=self.reference_gain(z,u)
            if self.method=="nominal":
                K=self.lib.coefficients(z,u,0.,"proposed")["K"]
            v=np.clip(u+K@(z-ref),s.umin,s.umax)
            inputs.append(v)
            z=self.model.step(z,v)
        return self.plan(measured,np.array(inputs),0.,0.,k,measured)

    def improve(self,p,measured,k,restoring=False):
        s=self.s
        limit=s.Pmax-int(restoring and self.soft_fallback)
        for _ in range(max(0,limit-self.counts["iterations"])):
            self.counts["iterations"]+=1
            self.counts["seed_iters" if restoring else "main_iters"]+=1
            solution=self.solver.solve(self,p,measured,k,restoring and not p.full)
            if solution is None:
                self.counts["halt"]="solver"
                break
            center,inputs,d0,r0=solution
            prior=p
            for j in range(s.Bmax):
                t=2.**(-j)
                z=prior.z[0]+t*(center-prior.z[0])
                dd=max(self.lib.pnorm(measured-z),prior.d[0]+t*(d0-prior.d[0]),0.)
                rr=max(dd,prior.r[0]+t*(r0-prior.r[0]),0.)
                v=np.clip(prior.u+t*(inputs-prior.u),s.umin,s.umax)
                trial=self.plan(z,v,dd,rr,k,measured, [c["s"] for c in prior.c])
                if not trial.full:
                    fresh=self.plan(z,v,dd,rr,k,measured)
                    if min(fresh.hard,fresh.state)>min(trial.hard,trial.state):
                        trial=fresh
                if trial.full and (not prior.full or trial.J<prior.J-1e-10):
                    p=trial
                    break
                if restoring and not prior.full and min(trial.hard,trial.state)>min(prior.hard,prior.state)+1e-9:
                    p=trial
                    break
            if p is prior:
                self.counts["halt"]="backtracking"
                break
            self.counts["passes"]+=1
            if restoring and p.full:
                self.counts["halt"]="seed_found"
                break
            if not restoring and p.full:
                if np.max(np.abs(p.u-prior.u))<CONTROL_TOL:
                    self.counts["halt"]="input"
                    break
                if (prior.J-p.J)/max(abs(prior.J),1e-12)<REL_COST_TOL:
                    self.counts["halt"]="cost"
                    break
        else:
            self.counts["halt"]="budget"
        return p

    def step(self,x,k,seed=None):
        measured=self.s.lift(x)
        self.counts=dict(iterations=0,passes=0,solver_ms=0.,wall_solve_ms=0.,solves=0,
                         solve_min_ms=0.,solve_max_ms=0.,seed_iters=0,main_iters=0,halt="not_entered")
        self.status="not_run"
        if self.method == "feedback":
            ref, uref = self.refs[k], self.urefs[k]
            branch = self.lib.coefficients(measured, uref, 0., "proposed")
            u = np.clip(uref + branch["K"] @ (measured-ref), self.s.umin, self.s.umax)
            # Evaluate a nominal reference rollout for the shared diagnostic schema.
            # The baseline applies only the saturated feedback above.
            p = self.plan(measured, np.tile(u, (self.s.N, 1)), 0., 0., k, measured,
                          [branch["s"]]*self.s.N)
            self.baseline = p.J
            self.status = "state_feedback"
            return u, p, "feedback", None
        old=self.last
        good=None
        if self.measure_initial and k<self.s.steps//3:
            # A measured-center full plan is an admissible initialization.
            fresh=self.guess(measured,k)
            if not fresh.full:
                fresh=self.improve(fresh,measured,k,restoring=True)
            if fresh.full:
                p=self.improve(fresh,measured,k)
                self.baseline=fresh.J
                self.last=p
                return p.u[0]+p.c[0]["K"]@(measured-p.z[0]),p,"full",good
        if old is not None and self.strict and old.hard>=-TOL:
            end=k-1+self.s.N
            ref,v=self.terminal_refs[end],self.terminal_inputs[end]
            tail=v+self.reference_gain(ref,v)@(old.z[-1]-ref)
            U=np.vstack([old.u[1:],tail])
            regions=[c["s"] for c in old.c[1:]]+[int(self.terminal["regions"][end])]
            z0,r0=old.z[1],old.r[1]
            old_tau=old.d[1]+old.w[1]
            good=bool(old.full and self.lib.pnorm(measured-z0)<=old_tau+1e-12)
            cand=self.plan(z0,U,old_tau if good else r0,r0,k,measured,regions)
            if cand.full:
                p=self.improve(cand,measured,k)
                flag="full"
            else:
                p=self.plan(z0,U,r0,r0,k,measured,regions)
                if p.hard<-TOL:
                    raise RuntimeError(f"Certified backup hard margin {p.hard:g}")
                flag="backup"
                if self.soft_fallback:
                    candidate=self.improve(cand,measured,k,restoring=True)
                    if candidate.full:
                        p=self.improve(candidate,measured,k)
                        flag="full"
            self.baseline=cand.J
        else:
            initial=seed if seed is not None else self.guess(measured,k)
            if self.soft_fallback and old is not None:
                shifted=self.plan(measured,np.vstack([old.u[1:],self.urefs[k+self.s.N-1]]),
                                  0.,0.,k,measured)
                if (shifted.full and (not initial.full or shifted.J<initial.J)
                    or not shifted.full and not initial.full
                    and min(shifted.hard,shifted.state)>min(initial.hard,initial.state)):
                    initial=shifted
            if not initial.full:
                initial=self.improve(initial,measured,k,restoring=True)
            self.baseline=initial.J
            p=self.improve(initial,measured,k) if initial.full else initial
            flag="full" if p.full else "no_plan"
        u=p.u[0]+p.c[0]["K"]@(measured-p.z[0])
        if flag=="no_plan":
            if self.soft_fallback:
                self.counts["iterations"]+=1
                self.counts["seed_iters"]+=1
                solution=self.solver.solve(self,p,measured,k,restoring=True)
                if solution is None:
                    raise RuntimeError(f"{self.method} soft MPC failed: {self.status}")
                _,inputs,_,_=solution
                p=self.plan(measured,np.clip(inputs,self.s.umin,self.s.umax),0.,0.,k,measured)
                u=p.u[0]
                flag="full" if p.full else "no_plan"
                self.last=p
                return u,p,flag,good
            u=np.clip(u,self.s.umin,self.s.umax)
            self.last=None
        else:
            self.last=p
        return u,p,flag,good


class TubeSOCP:

    def __init__(self, ctrl):
        s = ctrl.s
        N, h, m = s.N, s.h, s.m
        self.par = {}

        def par(key, shape=(), pos=False):
            p = cp.Parameter(shape, nonneg=pos)
            self.par[key] = p
            return p

        z = cp.Variable((N + 1, h))
        u = cp.Variable((N, m))
        r = cp.Variable(N + 1, nonneg=True)
        d = cp.Variable(N + 1, nonneg=True)
        w = cp.Variable(N + 1, nonneg=True)
        self.vars = (z, u, d, r)
        ref = par("ref", (N + 1, h))
        terminal = par("terminal", (h,))
        ur = par("ur", (N, m))
        stop = par("measured", (h, ))
        slack_cap=par("slack_cap",pos=True)
        weight_relax=par("weight_relax",pos=True)
        slack=cp.Variable(nonneg=True)
        metric=ctrl.lib.root
        geom=ctrl.lib.coord_proj
        shrink = ctrl.method != "nominal"
        cons = [cp.norm(metric@(z[0]-stop)) <= d[0], d[0] <= r[0], w[0] == 0,
                cp.norm(metric@(z[-1]-terminal)) <= s.rf+slack, slack<=slack_cap]
        if ctrl.strict: cons.append(r[0] <= ctrl.lib.rinf)
        if ctrl.measure_initial:
            initial_cap=par("initial_cap",pos=True)
            cons.append(r[0]<=initial_cap)
        else: cons.extend([d[0] == 0, r[0] == 0])
        hbound = par("hx", (len(ctrl.hx), ))
        for i in range(N):

            def pr(name, shape=(), pos=False):
                return par((i, name), shape, pos)

            A, B, aff = pr("A", (h, h)), pr("B", (h, m)), pr("aff", (h, ))
            a, du = pr("a", pos=True), pr("du", pos=True)
            base = pr("base")
            curvature = 0.
            if shrink and ctrl.method not in ("uniform", "linear") and ctrl.lib.reg["Hdu"] > 0:
                curvature = .5 * ctrl.lib.c * ctrl.lib.reg["Hdu"] * cp.sum_squares(u[i]) + pr("lin", (m, )) @ u[i]
            dd = base + curvature + du * r[i]
            cap = pr("riskbase") + pr("wu", pos=True) * r[i]
            if shrink and ctrl.method not in ("uniform", "linear", "robust") and ctrl.lib.reg["Lwu"] > 0:
                weights = pr("distance", (len(s.anchors), ), True)
                cap += sum(weights[j] * cp.norm(u[i] - anchor) for j, anchor in enumerate(s.anchors))
            radius = r[i + 1] if ctrl.method == "robust" else d[i + 1] + w[i + 1]
            cons.extend([
                z[i + 1] == A @ z[i] + B @ u[i] + aff, r[i + 1]
                >= a * r[i] + dd + (ctrl.lib.wbar if shrink else 0.), d[i + 1] >= a * d[i] + dd, w[i + 1]
                >= a * w[i] + cap, ctrl.H @ z[i + 1, :s.n] + ctrl.hnorm * radius <= hbound+slack,
                cp.abs(u[i] - (s.umin + s.umax) / 2) + pr("kn", (m, ), True) * r[i]
                <= (s.umax - s.umin) / 2+(slack if ctrl.soft_fallback else 0.),
                z[i] - r[i]*geom >= pr("lo", (h, ))-slack, z[i] + r[i]*geom <= pr("hi", (h, ))+slack
            ])
            if ctrl.soft_fallback:
                cons.append(cp.abs(u[i]-(s.umin+s.umax)/2)<=(s.umax-s.umin)/2)
        J = cp.sum_squares(cp.multiply(np.sqrt(s.Q), z[:-1, :s.n] - ref[:-1, :s.n]))
        J += cp.sum_squares(cp.multiply(np.sqrt(s.R),
                                        u - ur)) + ctrl.gamma * cp.sum_squares(metric@(z[-1]-terminal))
        self.prob = cp.Problem(cp.Minimize(J+weight_relax*slack), cons)
        if not self.prob.is_dpp(): raise ValueError("DPP required")
        start = perf_counter()
        self.prob.get_problem_data(cp.CLARABEL, enforce_dpp=True, canon_backend=cp.SCIPY_CANON_BACKEND)
        self.compile_ms = 1000 * (perf_counter() - start)

    def solve(self, ctrl, p, measured, k, restoring=False):
        s, l = ctrl.s, ctrl.lib
        params = self.par
        params["hx"].value = ctrl.hx
        params["slack_cap"].value=5. if restoring else 0.
        params["weight_relax"].value=10000. if restoring else 0.
        params["ref"].value = ctrl.refs[k:k + s.N + 1]
        params["terminal"].value = ctrl.terminal_refs[k+s.N]
        params["ur"].value = ctrl.urefs[k:k + s.N]
        params["measured"].value = measured
        if ctrl.measure_initial:
            params["initial_cap"].value=0. if k<s.steps//3 and p.r[0]<1e-8 else 10.
        for i, c in enumerate(p.c):
            u, z = p.u[i], p.z[i]
            A, B = ctrl.model.jac(z, u)
            vals = dict(A=A,
                        B=B,
                        aff=ctrl.model.step(z, u) - A @ z - B @ u,
                        a=c["a"],
                        du=c["du"],
                        base=c["base"],
                        kn=norm(c["K"]@l.invroot, axis=1),
                        lo=s.bounds[c["s"], 0],
                        hi=s.bounds[c["s"], 1])
            if (i, "lin") in params:
                hd = l.c*l.reg["Hdu"]
                vals["lin"] = -hd * (c["w"] @ s.anchors)
                vals["base"] += .5 * hd * (c["w"] @ np.sum(s.anchors**2, axis=1))
            use_support = c["risk"] >= l.wbar or ctrl.method == "robust"
            vals.update(riskbase=l.wbar if use_support else c["risk0"], wu=0. if use_support else c["wu"])
            if (i, "distance") in params:
                vals["distance"] = c["w"] * (0. if use_support else l.c*l.reg["Lwu"] / l.eta)
            for name, value in vals.items():
                params[i, name].value = value
        start = perf_counter()
        try:
            self.prob.solve(solver="CLARABEL",
                            enforce_dpp=True,
                            warm_start=True,
                            tol_gap_abs=1e-8,
                            tol_feas=1e-9,
                            tol_gap_rel=1e-8,
                            canon_backend=cp.SCIPY_CANON_BACKEND,
                            max_iter=110)
            ctrl.status = self.prob.status
        except cp.error.SolverError:
            ctrl.status = "solver_error"
            if restoring and ctrl.soft_fallback:
                try:
                    self.prob.solve(solver="CLARABEL",warm_start=False,enforce_dpp=True,
                                    canon_backend=cp.SCIPY_CANON_BACKEND,tol_gap_abs=1e-6,
                                    tol_gap_rel=1e-6,tol_feas=1e-7,max_iter=180)
                    ctrl.status=self.prob.status
                except cp.error.SolverError:
                    ctrl.status="solver_error"
        ctrl.counts["solves"] += 1
        ctrl.counts["wall_solve_ms"] += 1000 * (perf_counter() - start)
        if self.prob.solver_stats is not None and ctrl.status != "solver_error":
            solve_ms=1000*(self.prob.solver_stats.solve_time or 0.)
            ctrl.counts["solver_ms"]+=solve_ms
            if ctrl.counts["solves"]==1:
                ctrl.counts["solve_min_ms"]=solve_ms
            else:
                ctrl.counts["solve_min_ms"]=min(ctrl.counts["solve_min_ms"],solve_ms)
            ctrl.counts["solve_max_ms"]=max(ctrl.counts["solve_max_ms"],solve_ms)
        if ctrl.status not in ("optimal", "optimal_inaccurate"): return None
        z, u, d, r = self.vars
        return z.value[0], u.value, d.value[0], r.value[0]
