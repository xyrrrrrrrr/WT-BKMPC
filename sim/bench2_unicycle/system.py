"""Unicycle in coordinates translating with a positive reference cruise speed."""

import itertools
import numpy as np
from numpy.linalg import norm
from scipy.linalg import solve_discrete_are
from scipy.optimize import root


class Unicycle:
    name, n, m, h, dt = "unicycle", 3, 2, 3, .28
    M, Mcal, N, alpha, beta = 2**15, 2**25, 4, .20, .05
    Pmax, Bmax, T, steps = 5, 9, 161, 12
    Q, R, QN = np.array([2., 85., 1.8]), np.array([.24, .105]), np.array([4., 85., 2.2])
    umax, umin = np.array([.35,1.]),np.array([-.35,-1.])
    anchors = np.array([[-.35,-1.],[.35,-1.],[.35,1.],[-.35,1.]])
    uid = np.array([[0.,0.],[.35,0.],[0.,1.]])
    wmax, tail = .0065, .10
    noise_direction = np.array([0.,1.,0.])
    mode = "extension"
    finite_support = True
    fixed_metric = False
    rho, kbar, rf = .932, 4.4, .24
    cruise, frequency = .85, .21
    mid_y, phase, amplitude = .070, 3.7, .056
    heading_domain = .22
    longitudinal_scale = .20
    wall = .124
    initial_lower = np.array([-.012,.076,.027])
    initial_upper = np.array([.012,.104,.090])
    lqr_Q, lqr_R = np.array([1.4,3.5,.9]),np.array([1.,.85])

    def __init__(self):
        self.library_low=np.array([-.10,-.19,-self.heading_domain])
        self.library_high=np.array([.10,.216,self.heading_domain])
        self.hx = np.array([.085,self.wall,self.heading_domain-.012,.085,.15,self.heading_domain-.012])
        self.H = np.vstack([np.eye(3),-np.eye(3)])
        intervals=[(-.19,.082),(-.105,.154),(-.02,.216)]
        self.bounds=np.array([[[self.library_low[0],lo,self.library_low[2]],
                               [self.library_high[0],hi,self.library_high[2]]] for lo,hi in intervals])
        self.calstates=np.array([[0.,(lo+hi)/2,0.] for lo,hi in intervals])
        self.idstates=np.array(list(itertools.product(
            [-.085,-.03,.03,.085],[-.125,-.015,.12],np.linspace(-self.heading_domain,self.heading_domain,13))))

    def lift(self,x):
        return np.asarray(x)

    def f(self,x,u):
        x,u=np.asarray(x),np.asarray(u)
        theta=x[...,2]
        v=self.cruise+u[...,0]
        return x+self.dt*np.stack([self.longitudinal_scale*(v*np.cos(theta)-self.cruise),v*np.sin(theta),
                                   u[...,1]+np.zeros_like(theta)],axis=-1)

    def weights(self,u):
        a,b=(np.asarray(u)-self.umin)/(self.umax-self.umin)
        if a>=b:
            return np.array([1-a,a-b,b,0.])
        return np.array([1-b,0.,a,b-a])

    def noise(self):
        atoms=np.array([-1.,-.81,-.67,-.53,-.031,0.,.031,.53,.67,.81,1.])
        pr=np.array([.001,.012,.022,.015,.27,.36,.27,.015,.022,.012,.001])
        return atoms*self.wmax,pr

    def reference(self,model,steps):
        """A feasible physical S-shaped cruise path, represented in moving coordinates."""
        k=np.arange(steps+2)
        y=self.mid_y+self.amplitude*np.cos(self.frequency*(k-self.phase))
        difference=np.diff(y)/(self.cruise*self.dt)
        theta=np.arcsin(difference)
        x=np.r_[0.,np.cumsum(self.longitudinal_scale*self.dt*self.cruise*(np.cos(theta[:-1])-1))]
        z=np.column_stack([x,y[:steps+1],theta])[:steps]
        u=np.column_stack([np.zeros(steps),np.diff(theta)/self.dt])
        return z,u

    def initial(self,rng):
        return rng.uniform(self.initial_lower,self.initial_upper)

    def gain_target(self,u,region):
        velocity=self.cruise+u[0]
        a=np.eye(3)
        a[1,2]=velocity*self.dt
        b=self.dt*np.array([[self.longitudinal_scale,0.],[0.,0.],[0.,1.]])
        d=solve_discrete_are(a,b,np.diag(self.lqr_Q),np.diag(self.lqr_R))
        return -np.linalg.solve(np.diag(self.lqr_R)+b.T@d@b,b.T@d@a)

    def regularity(self,model):
        """Certified derivative bounds from a mesh plus an analytic remainder."""
        angles=np.linspace(-self.heading_domain,self.heading_domain,1601)
        rr=(angles[1]-angles[0])/2
        dx=0.
        for u in self.anchors:
            v=self.cruise+u[0]
            actual=np.broadcast_to(np.eye(3),(len(angles),3,3)).copy()
            actual[:,0,2]=-self.longitudinal_scale*self.dt*v*np.sin(angles)
            actual[:,1,2]=self.dt*v*np.cos(angles)
            fitted,_=model.jac(np.zeros(3),u)
            dx=max(dx,float(np.max(norm(actual-fitted,2,axis=(1,2))))+self.dt*v*rr)
        du=0.
        for x,y in itertools.product([self.library_low[0],self.library_high[0]],
                                      [self.library_low[1],self.library_high[1]]):
            zz=np.column_stack([np.ones(len(angles)),np.full(len(angles),x),
                                np.full(len(angles),y),angles])
            actual=np.zeros((len(angles),3,2))
            actual[:,0,0]=self.longitudinal_scale*self.dt*np.cos(angles)
            actual[:,1,0]=self.dt*np.sin(angles)
            actual[:,2,1]=self.dt
            fitted=np.einsum("mij,kj->kim",model.B,zz)
            du=max(du,float(np.max(norm(actual-fitted,axis=(1,2)))))
        du+=(self.dt+norm(model.B[:,:,3],"fro"))*rr
        # The lift is the identity in the reduced coordinate and the plant is affine in inputs.
        return dict(Lphi=1.,LDphi=0.,Lfx=1+self.dt*(self.cruise+self.umax[0]),Lfu=self.dt,
                    Hdu=0.,sigmax=dx+1e-12,sigmau=du+1e-12,Ldx=dx+1e-12,Ldu=du+1e-12,
                    Lwx=0.,Lwu=0.,heading_mesh_spacing=2*rr)

    def physical_error(self,error):
        return error*np.array([1/self.longitudinal_scale,1.,1.])

    def recovery_input(self,x,next_reference):
        """Bounded slow-forward fallback for all methods without a verified plan."""
        guard=2*self.wmax
        safe_y=np.clip(next_reference[1],-self.hx[4]+guard,self.hx[1]-guard)
        speed=self.cruise+self.umin[0]
        lookahead=2*self.dt*speed
        theta=np.clip(np.arctan2(safe_y-x[1],lookahead),-self.hx[5],self.hx[2])
        return np.array([self.umin[0],(theta-x[2])/self.dt])


class StraightCruise(Unicycle):
    """Separate small-signal certificate check using the same positive velocity domain."""
    name="unicycle_straight_certificate"
    dt=.35
    heading_domain=.055
    longitudinal_scale=.24
    wmax=.00025
    rf=.009
    rho,kbar=.930,4.4
    N=4
    steps=8
    mode="strict"
    wall=.049
    initial_lower=np.array([-.002,-.002,-.002])
    initial_upper=-initial_lower

    def __init__(self):
        self.H=np.vstack([np.eye(3),-np.eye(3)])
        self.library_low=np.array([-.044,-.058,-self.heading_domain])
        self.library_high=-self.library_low
        self.hx=np.array([.040,self.wall,.049,.040,self.wall,.049])
        intervals=[(-.058,-.007),(-.045,.045),(.007,.058)]
        self.bounds=np.array([[[self.library_low[0],lo,self.library_low[2]],
                               [self.library_high[0],hi,self.library_high[2]]] for lo,hi in intervals])
        self.calstates=np.array([[0.,(lo+hi)/2,0.] for lo,hi in intervals])
        self.idstates=np.array(list(itertools.product(
            [-.038,-.012,.012,.038],[-.05,-.025,0.,.025,.05],
            np.linspace(-self.heading_domain,self.heading_domain,11))))

    def reference(self,model,steps):
        def residual(parameters):
            theta,du=parameters
            z=np.array([0.,0.,theta])
            return (model.step(z,np.array([du,0.]))-z)[:2]
        fit=root(residual,[0.,0.],tol=1e-11)
        theta,du=fit.x
        return np.tile([0.,0.,theta],(steps,1)),np.tile([du,0.],(steps,1))
