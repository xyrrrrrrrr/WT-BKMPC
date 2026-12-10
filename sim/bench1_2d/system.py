"""Control-affine oscillator with an analytic polynomial Koopman dictionary."""

import itertools
import numpy as np
from numpy.linalg import norm


class Oscillator:
    name, n, m, h, dt = "oscillator", 2, 1, 6, .04
    N, alpha, beta = 5, .20, .05
    M, Mcal = 2**14, 2**24
    Pmax, Bmax, T = 5, 9, 161
    rho, kbar, rf = .717, 1.63, .175
    Q, R, QN = np.array([.33, .003]), np.array([1.7]), np.array([.33, .003])
    anchors = np.array([[-1.],[-.85],[-.68],[-.48],[-.25],[0.],[.45],[1.]])
    uid = np.array([[0.], [1.]])
    umax, umin = np.array([1.]), np.array([-1.])
    wmax, tail = .019, .10
    noise_direction = np.array([1., .09])
    dictionary = np.array([.28, .30, .22, .085])
    steps = 12
    mode = "strict"
    fixed_metric = True
    F_linear = np.array([[.57, .50], [0., .645]])
    cubic = .080
    G_constant = np.array([.455, 0.])
    G_state = np.array([.095, 0.])
    library_low, library_high = np.array([-.95, -.56]), np.array([.80, 1.31])
    initial_lower, initial_upper = np.array([.16, .70]), np.array([.53, 1.12])
    boundary_probability = .52
    boundary_q = (1.261, 1.2745)
    boundary_gap = (.029,.048)
    wall = .608
    reference_input = .20
    finite_support = True

    def __init__(self):
        self.idstates = np.array(list(itertools.product(
            np.linspace(self.library_low[0], self.library_high[0], 9),
            np.linspace(self.library_low[1], self.library_high[1], 11))))
        self.H = np.vstack([np.eye(2), -np.eye(2)])
        self.hx = np.array([self.wall, 1.28, .82, .55])
        self.bounds = np.array([
            [[self.library_low[0], lo, -.52, -.54, -.52, -.50],
             [self.library_high[0], hi, .66, .67, .68, .51]]
            for lo, hi in [(-.56, .545), (-.30, .921), (.37, 1.31)]
        ])
        # Cover the whole physical library, including q^4 observables near its top.
        for box in self.bounds:
            limit=max(abs(box[0,1]),abs(box[1,1]))
            box[0,3]=min(box[0,3],self.dictionary[1]*box[0,1]**3-1e-10)
            box[1,3]=max(box[1,3],self.dictionary[1]*box[1,1]**3+1e-10)
            box[1,4]=max(box[1,4],self.dictionary[2]*limit**4+1e-10)
        self.calstates = np.array([[-.06, -.02], [-.06, .324], [-.06, .906]])

    def lift(self, x):
        p, q = np.moveaxis(np.asarray(x), -1, 0)
        b2, b3, b4, bpq = self.dictionary
        return np.stack([p, q, b2*q**2, b3*q**3, b4*q**4, bpq*p*q], axis=-1)

    def f(self, x, u):
        p, q = np.moveaxis(np.asarray(x), -1, 0)
        v = np.asarray(u)[..., 0]
        a, b = self.F_linear
        return np.stack([a[0]*p+a[1]*q+self.cubic*q**3+(self.G_constant[0]+self.G_state[0]*q)*v,
                         b[1]*q+np.zeros_like(v)], axis=-1)

    def weights(self, u):
        nodes = self.anchors[:, 0]
        v = float(u[0])
        i = min(max(int(np.searchsorted(nodes, v, side="right"))-1, 0), len(nodes)-2)
        t = (v-nodes[i])/(nodes[i+1]-nodes[i])
        weights = np.zeros(len(nodes))
        weights[i:i+2] = [1-t,t]
        return weights

    def reference(self, model, steps):
        inputs = np.array([self.reference_input])
        matrix = model.A + inputs[0]*model.B[0]
        z = self.shared_reference if hasattr(self, "shared_reference") else np.linalg.solve(
            np.eye(self.h)-matrix[:, 1:],matrix[:, 0])
        return np.tile(z, (steps, 1)), np.tile(inputs,(steps,1))

    def regularity(self, model):
        """Coefficient bounds on exact residuals, and an analytic innovation coupling."""
        import sympy as sp
        p,q,u = sp.symbols("p q u")
        b2,b3,b4,bpq = self.dictionary
        ap,c = self.F_linear[0]
        aq = self.F_linear[1,1]
        g0,g1 = self.G_constant[0],self.G_state[0]
        pn=ap*p+c*q+self.cubic*q**3+(g0+g1*q)*u
        qn=aq*q
        def features(p,q):
            return [p,q,b2*q**2,b3*q**3,b4*q**4,bpq*p*q]
        dictionary=[1,*features(p,q)]
        noise,pr=self.noise()
        scale=self.noise_direction[1]
        m2,m4=pr@noise**2,pr@noise**4
        exact=[pn,qn,b2*(qn**2+scale**2*m2),
               b3*(qn**3+3*qn*scale**2*m2),
               b4*(qn**4+6*qn**2*scale**2*m2+scale**4*m4),
               bpq*(pn*qn+scale*m2)]
        residuals=[sp.Poly(exact[j]-sum((model.A[j,k]+u*model.B[0,j,k])*v
                                        for k,v in enumerate(dictionary)),p,q,u) for j in range(self.h)]
        pmax,qmax=np.max(np.abs([self.library_low,self.library_high]),axis=0)
        def bound(poly):
            return sum(abs(float(w))*pmax**i*qmax**j for (i,j,k),w in poly.terms())
        jac=np.array([[bound(e.diff(v)) for v in (p,q)] for e in residuals])
        sx=float(norm(jac,"fro"))+1e-12
        su=float(norm([bound(e.diff(u)) for e in residuals]))+1e-12
        qnext=aq*qmax+abs(scale)*self.wmax
        pnext=abs(ap)*pmax+abs(c)*qmax+abs(self.cubic)*qmax**3+g0+g1*qmax+self.wmax
        lp=np.sqrt(1+(2*b2*qnext)**2+(3*b3*qnext**2)**2+(4*b4*qnext**3)**2
                   +bpq**2*(pnext**2+qnext**2))
        ldphi=norm([2*b2,6*b3*qnext,12*b4*qnext**2,np.sqrt(2)*bpq])
        lfx=norm([[abs(ap),abs(c)+3*abs(self.cubic)*qmax**2+abs(g1)],[0.,aq]],2)
        lfu=g0+g1*qmax
        # The conditional mean is affine in u, even though the innovation
        # in the product coordinate contains bpq*(scale*pn+qn)*w.
        mean_abs=float(pr@abs(noise))
        cross_state=bpq*norm([scale*ap,
                       abs(scale)*(abs(c)+3*abs(self.cubic)*qmax**2+abs(g1))+aq])
        qnom=aq*qmax
        linear=norm([2*b2*aq*scale,6*b3*qnom*aq*scale,12*b4*qnom**2*aq*scale,cross_state])
        quadratic=norm([3*b3*aq*scale**2,12*b4*qnom*aq*scale**2])
        cubic=4*b4*aq*abs(scale)**3
        lwx=linear*mean_abs+quadratic*float(pr@abs(noise**2-m2))+cubic*float(pr@abs(noise**3))
        lwu=bpq*abs(scale)*lfu*mean_abs
        diameter=2*self.wmax*norm(self.noise_direction)
        return dict(Lphi=lp,LDphi=ldphi,Lfx=lfx,Lfu=lfu,Hdu=0.,sigmax=sx,sigmau=su,
                    Ldx=sx,Ldu=su,Lwx=lwx,Lwu=lwu,generic_Hdu=ldphi*lfu**2,
                    generic_Lwx=ldphi*diameter*lfx,generic_Lwu=ldphi*diameter*lfu)

    def noise(self):
        # A symmetric core, shoulders with 10% total mass, and rare support endpoints.
        atoms=np.array([-1.,-.59,-.41,-.26,-.031,0.,.031,.26,.41,.59,1.])
        pr=np.array([.001,.012,.022,.015,.27,.36,.27,.015,.022,.012,.001])
        return atoms*self.wmax,pr

    def initial_case(self,rng):
        if rng.random()>=self.boundary_probability:
            return rng.uniform(self.initial_lower,self.initial_upper),"approach"
        q=rng.uniform(*self.boundary_q)
        p_limit=self.wall-.001
        floor=self.f(np.array([p_limit,q]),self.umin)[0]
        available=self.wall-floor
        gap=rng.uniform(max(self.boundary_gap[0],available),max(self.boundary_gap[1],available)+.001)
        drift=self.f(np.array([0.,q]),self.umin)[0]
        p=(self.wall-gap-drift)/self.F_linear[0,0]
        return np.array([p,q]),"wall"

    def initial(self,rng):
        return self.initial_case(rng)[0]

    def drift_velocity_error(self,error):
        """Position and normalized velocity of the linear, unforced oscillator."""
        p,q=np.moveaxis(np.asarray(error),-1,0)
        shear=(1-self.F_linear[0,0])/self.F_linear[0,1]
        return np.stack([p,q-shear*p],axis=-1)

    def gain_target(self, u, region):
        v=float(u[0])
        q=self.calstates[region,1]
        g=self.G_constant[0]+self.G_state[0]*q
        # Negative controls at the active wall receive a faster target contraction.
        feedback_p=(-.34+.42*max(v,0.))/g
        feedback_q=(-.50-.095*v+(.065 if v>.5 else 0.))/g
        return np.array([[feedback_p,feedback_q,0.,-self.cubic/g/self.dictionary[1],0.,0.]])
