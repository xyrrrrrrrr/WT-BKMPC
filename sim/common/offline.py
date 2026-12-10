"""Identification, independent finite-sample calibration, gain SDP and error library."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from numpy.linalg import norm
import cvxpy as cp

PREFIXES = (2**12, 2**15, 2**18, 2**20, 2**22, 2**24, 2**25, 2**26)
SEEDS = dict(identification=3371, calibration=8933, propagation=21019, closed_loop=921177, stress=939317)


def vertices(box):
    return np.array(list(product(*box.T)))


@dataclass
class Model:
    A: np.ndarray
    B: np.ndarray

    def step(self, z, u):
        return (self.A + np.tensordot(u, self.B, axes=1)) @ np.r_[1., z]

    def jac(self, z, u):
        return (self.A + np.tensordot(u, self.B, axes=1))[:, 1:], (self.B @ np.r_[1., z]).T


def datasets(s):
    w, pr = s.noise()
    ids = np.random.default_rng(SEEDS["identification"]).multinomial(s.M, pr,
                                                                     (len(s.uid), len(s.idstates)))
    rng = np.random.default_rng(SEEDS["calibration"])
    counts = np.zeros((len(s.calstates), len(s.anchors), len(w)), dtype=np.int64)
    prefixes = {}
    last = 0
    for size in sorted(set(PREFIXES + (s.Mcal, ))):
        counts = counts + rng.multinomial(size - last, pr, counts.shape[:2])
        prefixes[size] = counts.copy()
        last = size
    return ids, prefixes


def fit(s, ids, linear=False):
    w, _ = s.noise()
    X = np.column_stack([np.ones(len(s.idstates)), s.lift(s.idstates)])
    Y = []
    for u, c in zip(s.uid, ids):
        succ = s.f(s.idstates, u)[:, None, :] + w[None, :, None] * s.noise_direction
        Y.append(np.einsum("ij,ijk->ik", c / s.M, s.lift(succ)))
    if linear:
        design = np.concatenate([np.column_stack([X, np.tile(u, (len(X), 1))]) for u in s.uid])
        coeff = np.linalg.lstsq(design, np.concatenate(Y), rcond=None)[0].T
        A = coeff[:, :s.h + 1]
        B = np.zeros((s.m, s.h, s.h + 1))
        B[:, :, 0] = coeff[:, s.h + 1:].T
    else:
        fits = np.array([np.linalg.lstsq(X, y, rcond=None)[0].T for y in Y])
        A = fits[0]
        B = (fits[1:] - A) / np.diag(s.uid[1:])[:, None, None]
    return Model(A, B), int(np.linalg.matrix_rank(X)), float(np.linalg.cond(X))


@dataclass
class Gains:
    P: np.ndarray
    K: np.ndarray
    a: np.ndarray
    kappa: np.ndarray
    audit: dict


def metric_factors(P):
    eig, vectors = np.linalg.eigh(P)
    return (vectors * np.sqrt(eig)) @ vectors.T, (vectors / np.sqrt(eig)) @ vectors.T


def gains(s, model, linear=False, rho=None, kbar=None):
    rho = s.rho if rho is None else rho
    kbar = s.kbar if kbar is None else kbar
    h, m = s.h, s.m
    shape = (len(s.bounds), len(s.anchors))
    points = [(i, j, model.jac(s.bounds[i,0], u)[0],
               np.array([model.jac(z, u)[1] for z in vertices(box)]))
              for i, box in enumerate(s.bounds) for j, u in enumerate(s.anchors)]
    eye = np.eye(h)
    fixed = s.fixed_metric
    X = eye if fixed else cp.Variable((h,h), symmetric=True)
    Y = [cp.Variable((m,h)) for _ in points]
    costs = []
    inner_rho=rho-7e-4
    inner_kappa=kbar-5e-5
    constraints = [] if fixed else [X >> (1+1e-7)*eye]
    for y, (i,j,A,Bs) in zip(Y,points):
        target = s.gain_target(s.anchors[j],i)
        costs.append(cp.sum_squares(y-target@X))
        constraints.append(cp.bmat([[inner_kappa**2*np.eye(m),y],[y.T,X]]) >> 0)
        for B in Bs:
            E=A@X+B@y
            constraints.append(cp.bmat([[inner_rho**2*X,E.T],[E,X]]) >> 0)
    objective = cp.sum(costs) if fixed else cp.trace(X)+.002*cp.sum(costs)
    problem = cp.Problem(cp.Minimize(objective),constraints)
    try:
        problem.solve(solver="CLARABEL",max_iter=120,tol_feas=2e-9)
        status=problem.status
    except cp.error.SolverError:
        status="solver_error"
    solved=status in ("optimal","optimal_inaccurate")
    audit=dict(status=status,rho=rho,kbar=kbar,inner_rho=inner_rho,inner_kappa=inner_kappa,vertex_blocks=sum(len(v[3]) for v in points),
               solver_ms=1000*(problem.solver_stats.solve_time or 0.) if problem.solver_stats else None)
    K=np.empty((*shape,m,h))
    av,kv=np.empty(shape),np.empty(shape)
    x=(eye if fixed or not solved else np.asarray(X.value))
    P=np.linalg.inv(x)
    root,invroot=metric_factors(P)
    eh,ek=[],[]
    for y,(i,j,A,Bs) in zip(Y,points):
        gain=y.value@P if solved else s.gain_target(s.anchors[j],i)
        K[i,j]=gain
        H=A+Bs@gain
        av[i,j]=max(norm(root@mat@invroot,2) for mat in H)
        kv[i,j]=norm(gain@invroot,2)
        if solved:
            yy=gain@x
            ek.append(float(np.linalg.eigvalsh(np.block([[kbar**2*np.eye(m),yy],[yy.T,x]]))[0]))
            for mat in H:
                e=mat@x
                eh.append(float(np.linalg.eigvalsh(np.block([[rho**2*x,e.T],[e,x]]))[0]))
    audit.update(hmin=min(eh) if eh else None,kmin=min(ek) if ek else None,
                 xmin=float(np.linalg.eigvalsh(x-eye)[0]))
    audit["verified"]=bool(solved and min(audit["hmin"],audit["kmin"],audit["xmin"])>=-5e-8
                           and np.max(av)<=rho+5e-8 and np.max(kv)<=kbar+5e-8)
    if linear and not solved:
        # A comparison method may use a finite horizon without a terminal certificate.
        audit["metric_fallback"]="identity; target gains; measured-center initialization"
    return Gains(P,K,av,kv,audit)

def calibration_radii(s, lp, size):
    beta = s.beta / (2 * len(s.calstates) * len(s.anchors))
    direction = norm(s.noise_direction)
    support = 2 * s.wmax * direction * lp
    if s.finite_support:
        # The announced W is exactly the finite support. Every physical atom is
        # its own representative, so the exact covering radius is zero.
        L=len(s.noise()[0])
        tau=0.
        logterm=L*np.log(2)+np.log1p(-2*np.exp(-L*np.log(2)))-np.log(beta)
        factor=np.sqrt(logterm/(2*size))
    else:
        cells=np.arange(2,2501,dtype=float)
        logterm=cells*np.log(2)+np.log1p(-2*np.exp(-cells*np.log(2)))-np.log(beta)
        scores=1/cells+np.sqrt(logterm/(2*size))
        i=int(np.argmin(scores))
        L,tau,factor=int(cells[i]),s.wmax*direction/cells[i],scores[i]
    ed = support * np.sqrt(2 * np.log(2 / beta) / size)
    zeta=support*min(1.,factor)
    return dict(ed=ed,ew=ed+zeta,zeta=zeta,L=L,tau_w=tau,beta_anchor=beta,
                cover="exact atoms" if s.finite_support else "equal length interval")


def extension_regularity(s, model):
    # Numerical finite differences on a reachable heading grid and all input corners.
    grid = [
        np.array([x, 0., t]) for x in [0., 2.] for t in np.linspace(-s.heading_grid, s.heading_grid, 31)
    ]

    def error(x, u):
        return s.f(x, u) - model.step(x, u)

    def derivative(x, u):
        return np.column_stack([(error(x + e * 1e-5, u) - error(x - e * 1e-5, u)) / 2e-5
                                for e in np.eye(s.n)])

    sx = max(norm(derivative(x, u), 2) for x in grid for u in s.anchors)
    su = max(
        norm(np.column_stack([error(x, u) - error(x, s.uid[0]) for u in s.uid[1:]]), "fro") for x in grid)
    return dict(Lphi=1.,
                LDphi=0.,
                Lfx=1 + s.dt,
                Lfu=s.dt,
                Hdu=0.,
                sigmax=sx,
                sigmau=su,
                Ldx=sx,
                Ldu=su,
                Lwx=0.,
                Lwu=0.)


class Library:

    def __init__(self, s, model, counts, regular, gain_data, alpha, linear=False):
        self.sys, self.model, self.linear = s, model, linear
        self.reg = regular
        self.alpha, self.eta = alpha, alpha / s.N
        self.gains=gain_data
        self.K,self.a,self.kap,self.lmi=gain_data.K,gain_data.a,gain_data.kappa,gain_data.audit
        self.P=gain_data.P
        self.root,self.invroot=metric_factors(self.P)
        self.c=float(norm(self.root,2))
        self.g=float(norm(self.invroot[:s.n],2))
        self.state_proj=norm(s.H@self.invroot[:s.n],axis=1)
        self.coord_proj=norm(self.invroot,axis=1)
        w, pr = s.noise()
        self.size = int(counts[0, 0].sum())
        self.cal = calibration_radii(s, regular["Lphi"], self.size)
        self.wbar = 2 * s.wmax * norm(s.noise_direction) * regular["Lphi"] * self.c
        nr, na = counts.shape[:2]
        self.cent = np.zeros((nr, na, s.h))
        self.ed = np.zeros((nr, na))
        self.ew = np.zeros_like(self.ed)
        self.grid = np.linspace(0, self.wbar, s.T)
        self.table = np.zeros((nr, na, s.T))
        self.delta = []
        self.audit_mean, self.audit_transport = 0., 0.
        for i, (box, x) in enumerate(zip(s.bounds, s.calstates)):
            delta = max(norm(z[:s.n] - x) for z in vertices(box))
            self.delta.append(delta)
            for j, v in enumerate(s.anchors):
                sample = s.lift(s.f(x, v) + w[:, None] * s.noise_direction) - model.step(s.lift(x), v)
                frequency = counts[i, j] / self.size
                mean = frequency @ sample
                centered = sample - mean
                self.cent[i, j] = mean
                self.ed[i, j] = self.cal["ed"] + regular["Ldx"] * delta
                self.ew[i, j] = self.cal["ew"] + regular["Lwx"] * delta
                norms = norm(centered @ self.root, axis=1)
                self.table[
                    i, j] = self.grid + frequency @ np.maximum(norms[:, None] - self.grid, 0.) / self.eta
                true_mean = pr @ sample
                self.audit_mean = max(self.audit_mean, norm(mean - true_mean))
                # Explicit ordered coupling of two discrete marginals, plus the centering translation.
                transport = sum(
                    np.abs(np.cumsum(pr - frequency)[:-1]) * norm(np.diff(sample, axis=0), axis=1))
                self.audit_transport = max(self.audit_transport, transport + norm(mean - true_mean))
        self.pcent=self.cent@self.root
        self.dmax=float(np.max(norm(self.pcent,axis=2)+self.c*self.ed)
                        +.5*self.c*regular["Hdu"]*norm(s.umax-s.umin)**2)
        self.rho,self.kbar=self.lmi["rho"],self.lmi["kbar"]
        self.reff=self.rho+regular["Ldu"]*self.kbar if self.lmi["verified"] else None
        self.rinf=(self.dmax+self.wbar)/(1-self.reff) if self.reff is not None and self.reff<1 else None
        self.screening=self.reff+self.c*self.g*regular["Ldx"] if self.reff is not None else None
        self.cQ=float(norm(np.sqrt(s.Q)[:,None]*self.invroot[:s.n],2)**2)
        self.cR=float(max(s.R)*self.kbar**2)
        self.cQN=float(norm(np.sqrt(s.QN)[:,None]*self.invroot[:s.n],2)**2)
        self.gamma=max((self.cQ+self.cR)/(1-self.rho**2),self.cQN)
        self.regions = np.array(s.bounds)
        self.diameter = norm(s.umax - s.umin)

    def pnorm(self,x,axis=None):
        return norm(np.asarray(x)@self.root,axis=axis)

    def region_margins(self,z):
        return np.min(np.minimum(z-self.regions[:,0],self.regions[:,1]-z)/self.coord_proj,axis=1)

    def terminal_audit(self,ref,inputs):
        boxes=np.array([np.argmax(self.region_margins(z)) for z in ref])
        defect=max(self.pnorm(self.model.step(z,u)-zp) for z,u,zp in zip(ref[:-1],inputs[:-1],ref[1:]))
        if self.rinf is None:
            return dict(regions=boxes,defect=defect,margins=None,verified=False)
        radius=self.sys.rf+self.rinf
        s=self.sys
        margins=dict(region=float(min(np.min(np.minimum(z-self.regions[j,0],self.regions[j,1]-z)
                                              -radius*self.coord_proj) for z,j in zip(ref,boxes))),
                     state=float(np.min(s.hx-ref[:,:s.n]@s.H.T-radius*self.state_proj)),
                     input=float(np.min(np.minimum(s.umax-inputs,inputs-s.umin)-self.kbar*radius)))
        tested=bool(self.screening<1 and defect<1e-10 and min(margins.values())>0)
        return dict(regions=boxes,defect=defect,margins=margins,verified=tested)

    def coefficients(self, z, u, r, method, forced=None):
        s = self.sys
        margins = self.region_margins(z)
        i = int(np.argmax(margins)) if forced is None else int(forced)
        weights = s.weights(u)
        gains = weights @ self.K[i].reshape(len(weights), -1)
        gain = gains.reshape(s.m, s.h)
        dist = norm(s.anchors - u, axis=1)
        uni = method in ("uniform", "linear")
        a = float(max(self.a[i]) if uni else weights @ self.a[i])
        kap = float(max(self.kap[i]) if uni else weights @ self.kap[i])
        hd = self.reg["Hdu"]
        if uni:
            base = float(max(norm(self.pcent[i], axis=1) + self.c*self.ed[i]) + .5 * self.c*hd * self.diameter**2)
            ew0 = float(max(self.ew[i]) + self.reg["Lwu"] * self.diameter)
            gamma = np.max(self.table[i], axis=0)
        else:
            base = float(norm(weights @ self.pcent[i]) + self.c*(weights @ self.ed[i]))
            ew0 = float(weights @ self.ew[i])
            gamma = weights @ self.table[i]
        curvature = 0. if uni else .5 * self.c * hd * float(weights @ (dist**2))
        ewdist = 0. if uni else self.reg["Lwu"] * float(weights @ dist)
        du = self.c * self.reg["Ldu"] * kap
        wu = self.c * self.reg["Lwu"] * kap / self.eta
        q = int(np.argmin(gamma))
        risk0 = float(gamma[q] + self.c * ew0 / self.eta)
        risk = risk0 + wu * r + self.c * ewdist / self.eta
        capped = min(self.wbar, risk)
        if method == "robust": capped = self.wbar
        if method == "nominal":
            a = base = curvature = du = wu = risk0 = risk = capped = 0.
            gain = np.zeros_like(gain)
        return dict(s=i,
                    w=weights,
                    K=gain,
                    a=a,
                    kap=kap,
                    base=base,
                    curv=curvature,
                    d=base + curvature + du * r,
                    du=du,
                    wu=wu,
                    risk0=risk0,
                    risk=risk,
                    cap=capped,
                    q=q,
                    uni=uni)
