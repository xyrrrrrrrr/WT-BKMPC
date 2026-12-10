"""Strict Algorithm 1 control with free initial center, exact rollout and certified backup."""

from time import perf_counter

import cvxpy as cp
import numpy as np
from numpy.linalg import norm

from common.control import Controller, TOL


class CertifiedController(Controller):
    """Run exact pre-check, branch SOCP, exact backtracking, guarded return."""

    def __init__(self, library, method="proposed", *, strict_mode=True,
                 tracking=None, tracking_inputs=None):
        self.lib, self.s, self.model, self.method = library, library.sys, library.model, method
        length = max(200, self.s.steps + self.s.N + 2)
        self.terminal_refs, self.terminal_inputs = self.s.reference(self.model, length)
        if not strict_mode and hasattr(self.s, "comparison_terminal"):
            self.terminal_refs, self.terminal_inputs = self.s.comparison_terminal
        self.refs = self.terminal_refs if tracking is None else np.asarray(tracking)
        self.urefs = self.terminal_inputs if tracking_inputs is None else np.asarray(tracking_inputs)
        self.terminal = library.terminal_audit(self.terminal_refs, self.terminal_inputs)
        self.strict_mode = strict_mode
        self.strict = self.terminal["verified"] and method in ("proposed", "robust", "uniform")
        if strict_mode and not self.strict:
            raise ValueError("Strict Algorithm 1 requires a certified terminal library")
        if strict_mode and (tracking is not None or tracking_inputs is not None):
            raise ValueError("Strict mode uses the certified admissible reference")
        self.soft_fallback = not strict_mode
        self.measure_initial = False
        self.gamma = library.gamma
        self.H, self.hx = self.s.H.copy(), self.s.hx.copy()
        self.hnorm = library.state_proj
        self.reset()
        self.solver = CertifiedSOCP(self)

    def reset(self):
        super().reset()
        self.backup_run = 0
        self.last_flag = None
        self.diagnostics = {}

    def initial_plan(self, x, k=0, seed=None):
        """Find and verify a hard-feasible seed before strict closed-loop execution."""
        measured = self.s.lift(x)
        candidate = self.guess(measured, k) if seed is None else seed
        if not candidate.full:
            candidate = self.improve(candidate, measured, k, restoring=True)
        if not candidate.full:
            raise RuntimeError("Initial hard-feasible plan search failed")
        return candidate

    def _shift(self, old, measured, k):
        end = k - 1 + self.s.N
        ref, uref = self.terminal_refs[end], self.terminal_inputs[end]
        tail = uref + self.reference_gain(ref, uref) @ (old.z[-1] - ref)
        controls = np.vstack([old.u[1:], tail])
        regions = [c["s"] for c in old.c[1:]] + [int(self.terminal["regions"][end])]
        center, support = old.z[1], old.r[1]
        radius = old.d[1] + old.w[1]
        error = float(self.lib.pnorm(measured-center))
        good = self.last_flag == "full" and error <= radius + 1e-12
        backup = self.plan(center, controls, support, support, k, measured, regions)
        candidate = self.plan(center, controls, radius if good else support,
                              support, k, measured, regions)
        self.diagnostics = dict(previous_full=self.last_flag == "full",
                                previous_mixed_radius=float(radius),
                                previous_support_radius=float(support),
                                measured_error=error, mixed_event=bool(good),
                                shifted_full=bool(candidate.full),
                                shifted_hard_margin=float(backup.hard),
                                shifted_state_margin=float(candidate.state),
                                shifted_cost=float(backup.J))
        return backup, candidate, good

    def _soft_return(self, candidate, measured, k):
        """Use this method's own model/tubes with hard u in tracking experiments."""
        self.counts["iterations"] += 1
        self.counts["seed_iters"] += 1
        solution = self.solver.solve(self, candidate, measured, k, restoring=True)
        if solution is None:
            raise RuntimeError(f"{self.method} soft MPC solve failed")
        _, controls, _, _ = solution
        # A soft fallback applies its open-loop first action, without an
        # uncertified feedback correction. Its input box remains hard.
        controls = np.clip(controls, self.s.umin, self.s.umax)
        plan = self.plan(measured, controls, 0., 0., k, measured)
        return controls[0], plan

    def step(self, x, k, seed=None):
        measured = self.s.lift(x)
        self.counts = dict(iterations=0, passes=0, solver_ms=0., wall_solve_ms=0.,
                           solves=0, solve_min_ms=0., solve_max_ms=0.,
                           seed_iters=0, main_iters=0, halt="not_entered")
        self.status = "not_run"
        self.diagnostics = {}
        good = None
        if self.last is not None and self.strict and self.last.hard >= -TOL:
            backup, candidate, good = self._shift(self.last, measured, k)
            self.baseline = backup.J
            if self.strict_mode and backup.hard < -TOL:
                raise RuntimeError(f"Shifted backup violates hard constraints by {backup.hard:g}")
            if candidate.full:
                plan = self.improve(candidate, measured, k)
                if plan.J > self.baseline + 1e-9:
                    plan = candidate
                flag = "full"
            elif self.strict_mode:
                plan, flag = backup, "backup"
            else:
                candidate = self.improve(candidate, measured, k, restoring=True)
                if candidate.full:
                    plan, flag = self.improve(candidate, measured, k), "full"
                else:
                    action, plan = self._soft_return(candidate, measured, k)
                    flag = "full" if plan.full else "soft"
                    self.last, self.last_flag = plan, flag
                    return action, plan, flag, good
        else:
            candidate = self.guess(measured, k) if seed is None else seed
            if not candidate.full:
                candidate = self.improve(candidate, measured, k, restoring=True)
            self.baseline = candidate.J
            if candidate.full:
                plan, flag = self.improve(candidate, measured, k), "full"
            elif self.strict_mode:
                raise RuntimeError("Strict mode requires a verified initial feasible seed")
            else:
                action, plan = self._soft_return(candidate, measured, k)
                flag = "full" if plan.full else "soft"
                self.last, self.last_flag = plan, flag
                return action, plan, flag, good

        self.backup_run = self.backup_run + 1 if flag == "backup" else 0
        self.diagnostics["consecutive_backup_steps"] = self.backup_run
        if self.strict_mode and self.backup_run >= self.s.N:
            raise RuntimeError("Consecutive shifted backup exceeded the recovery bound")
        action = plan.u[0] + plan.c[0]["K"] @ (measured-plan.z[0])
        if np.any(action < self.s.umin-TOL) or np.any(action > self.s.umax+TOL):
            raise RuntimeError("Returned feedback action violates the hard input box")
        if self.strict_mode and plan.J > self.baseline + 1e-9:
            raise RuntimeError("Cost-guarded return failed")
        self.last, self.last_flag = plan, flag
        return action, plan, flag, good


class CertifiedSOCP:
    """Equation (65)-(66) with free initial center and radii as in (51)."""

    def __init__(self, controller):
        s, lib = controller.s, controller.lib
        N, h, m = s.N, s.h, s.m
        self.par = {}

        def parameter(name, shape=(), nonnegative=False):
            result = cp.Parameter(shape, nonneg=nonnegative)
            self.par[name] = result
            return result

        z = cp.Variable((N+1, h))
        u = cp.Variable((N, m))
        support = cp.Variable(N+1, nonneg=True)
        deterministic = cp.Variable(N+1, nonneg=True)
        stochastic = cp.Variable(N+1, nonneg=True)
        self.vars = z, u, deterministic, support
        ref = parameter("ref", (N+1, h))
        uref = parameter("ur", (N, m))
        terminal = parameter("terminal", (h,))
        measured = parameter("measured", (h,))
        slack_cap = parameter("slack_cap", nonnegative=True)
        slack = cp.Variable(nonneg=True)
        constraints = [
            cp.norm(lib.root @ (z[0]-measured)) <= deterministic[0],
            deterministic[0] <= support[0], stochastic[0] == 0,
            cp.norm(lib.root @ (z[-1]-terminal)) <= s.rf + slack,
            slack <= slack_cap,
        ]
        if controller.strict:
            constraints.append(support[0] <= lib.rinf)
        if controller.method == "nominal":
            constraints.extend([deterministic[0] == 0, support[0] == 0])
        state_bound = parameter("hx", (len(controller.hx),))
        for i in range(N):
            def at(name, shape=(), nonnegative=False):
                return parameter((i, name), shape, nonnegative)
            A = at("A", (h, h))
            B = at("B", (h, m))
            affine = at("aff", (h,))
            a, du = at("a", nonnegative=True), at("du", nonnegative=True)
            base = at("base")
            innovation = at("riskbase") + at("wu", nonnegative=True) * support[i]
            if controller.method not in ("nominal", "uniform", "linear", "robust") and lib.reg["Lwu"] > 0:
                distances = at("distance", (len(s.anchors),), True)
                innovation += sum(distances[j] * cp.norm(u[i]-anchor)
                                  for j, anchor in enumerate(s.anchors))
            # The requested Duffing dictionary is at most linear in velocity;
            # its conditional mean has exactly zero input curvature.
            if lib.reg["Hdu"] != 0:
                raise ValueError("CertifiedSOCP requires the certified Hdu=0 dictionary")
            defect = base + du * support[i]
            tightened_radius = support[i+1] if controller.method == "robust" else (
                deterministic[i+1] + stochastic[i+1])
            input_radius = at("kn", (m,), True) * support[i]
            input_midpoint = (s.umin+s.umax)/2
            input_halfwidth = (s.umax-s.umin)/2
            constraints.extend([
                z[i+1] == A@z[i] + B@u[i] + affine,
                support[i+1] >= a*support[i] + defect + (0. if controller.method == "nominal" else lib.wbar),
                deterministic[i+1] >= a*deterministic[i] + defect,
                stochastic[i+1] >= a*stochastic[i] + innovation,
                controller.H@z[i+1, :s.n] + controller.hnorm*tightened_radius <= state_bound+slack,
                cp.abs(u[i]-input_midpoint)+input_radius <= input_halfwidth+slack,
                cp.abs(u[i]-input_midpoint) <= input_halfwidth,
                z[i]-support[i]*lib.coord_proj >= at("lo", (h,))-slack,
                z[i]+support[i]*lib.coord_proj <= at("hi", (h,))+slack,
            ])
        objective = cp.sum_squares(cp.multiply(np.sqrt(s.Q), z[:-1, :s.n]-ref[:-1, :s.n]))
        objective += cp.sum_squares(cp.multiply(np.sqrt(s.R), u-uref))
        objective += controller.gamma * cp.sum_squares(lib.root@(z[-1]-terminal))
        objective += 10000*slack
        self.prob = cp.Problem(cp.Minimize(objective), constraints)
        if not self.prob.is_dpp():
            raise ValueError("Online Duffing SOCP must be DPP")
        start = perf_counter()
        self.prob.get_problem_data(cp.CLARABEL, enforce_dpp=True,
                                   canon_backend=cp.SCIPY_CANON_BACKEND)
        self.compile_ms = 1000*(perf_counter()-start)

    def solve(self, controller, plan, measured, k, restoring=False):
        s, lib, params = controller.s, controller.lib, self.par
        params["hx"].value = controller.hx
        params["slack_cap"].value = 5. if restoring and controller.soft_fallback else 0.
        params["ref"].value = controller.refs[k:k+s.N+1]
        params["ur"].value = controller.urefs[k:k+s.N]
        params["terminal"].value = controller.terminal_refs[k+s.N]
        params["measured"].value = measured
        for i, c in enumerate(plan.c):
            A, B = controller.model.jac(plan.z[i], plan.u[i])
            support_branch = c["risk"] >= lib.wbar or controller.method == "robust"
            values = dict(A=A, B=B, aff=controller.model.step(plan.z[i], plan.u[i])-A@plan.z[i]-B@plan.u[i],
                          a=c["a"], du=c["du"], base=c["base"],
                          riskbase=lib.wbar if support_branch else c["risk0"],
                          wu=0. if support_branch else c["wu"],
                          kn=norm(c["K"]@lib.invroot, axis=1),
                          lo=s.bounds[c["s"], 0], hi=s.bounds[c["s"], 1])
            if controller.method == "nominal":
                values["riskbase"], values["wu"] = 0., 0.
            if (i, "distance") in params:
                values["distance"] = c["w"] * (0. if support_branch else lib.c*lib.reg["Lwu"]/lib.eta)
            for name, value in values.items():
                params[i, name].value = value
        start = perf_counter()
        try:
            self.prob.solve(solver="CLARABEL", enforce_dpp=True, warm_start=True,
                            tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-9,
                            max_iter=150, canon_backend=cp.SCIPY_CANON_BACKEND)
            controller.status = self.prob.status
        except cp.error.SolverError:
            controller.status = "solver_error"
        controller.counts["solves"] += 1
        controller.counts["wall_solve_ms"] += 1000*(perf_counter()-start)
        stats = self.prob.solver_stats
        if stats is not None and controller.status != "solver_error":
            solve_ms = 1000*(stats.solve_time or 0.)
            controller.counts["solver_ms"] += solve_ms
            if controller.counts["solves"] == 1:
                controller.counts["solve_min_ms"] = solve_ms
            else:
                controller.counts["solve_min_ms"] = min(controller.counts["solve_min_ms"], solve_ms)
            controller.counts["solve_max_ms"] = max(controller.counts["solve_max_ms"], solve_ms)
        if controller.status not in ("optimal", "optimal_inaccurate"):
            return None
        z, u, deterministic, support = self.vars
        return z.value[0], u.value, deterministic.value[0], support.value[0]
