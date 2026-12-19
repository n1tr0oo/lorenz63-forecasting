"""Development-only numerical checks, independent SciPy integration."""
from core import *
from scipy.integrate import solve_ivp
a=np.load(OUT/'development.npz')
mu,sd,x,v=[a[k] for k in ('mu','sd','x','val')]
assert x.shape==(64,257,3) and v.shape==(128,271,3)
assert np.max(abs(x.mean((0,1))))<1e-12 and np.max(abs(x.std((0,1))-1))<1e-12
assert len(set(map(tuple,x[:,0])) & set(map(tuple,v[:,0])))==0
assert np.allclose(histories(x,8)[250],x[1,:8])
assert np.array_equal(horizon(np.array([[.4,.41,.8],[0.,0.,0.],[np.inf,0,0]])),np.array([2,3,1])*DT)
def ode(t,st):
    u,w,z=st
    return [10*(w-u),28*u-w-u*z,u*w-z*(8/3)]
peaks=[]
for j in range(8):
    t=np.arange(241)*DT
    ref=solve_ivp(ode,(0.,6.),v[j,30]*sd+mu,method='DOP853',rtol=2e-13,atol=2e-13,t_eval=t)
    peaks.append(abs((ref.y.T-mu)/sd-v[j,30:]).max())
assert max(peaks)<.01,peaks
y,n,t=inputs(v,1832)
o=y[:,-8:]+.05*n[:,-8:]
fl=flow(learned(field(x,1e-10)))
assert np.max(abs(feat(x[0])@field(x,1e-10)-learned(field(x,1e-10))(x[0])))<1e-10
p=fit(fl,o)
obj=lambda m:((o-m)**2).sum((1,2))
assert np.all(obj(p)<=obj(path(fl,o[:,0],8))+1e-12)
assert np.max(abs(p-path(fl,p[:,0],8)))<1e-11
assert np.allclose(fit(fl,o[::2]),p[::2],atol=1e-8)
assert np.array_equal(linear(x,o,0),o)
assert np.array_equal(linear(x,o[:2],.05),linear(x,o[:2],.05))
a,b,c=inputs(v.copy(),1832)
z=v.copy()
z[:,31:]+=9000
a2,b2,c2=inputs(z,1832)
assert np.array_equal(a,a2) and np.array_equal(b,b2) and not np.array_equal(c,c2)
assert np.array_equal(fit(fl,(a+.05*b)[:3,-8:]),fit(fl,(a2+.05*b2)[:3,-8:]))
w=nvar(x,1e-10)
assert np.allclose(rollout(nstep(w),o,1)[:,0],nstep(w)(o))
assert np.isnan(rollout(lambda h:np.full((len(h),3),101.),o,3)).all()
print('PASS scaling, sequences, split, forecast origin, strict threshold, censor, failure, feature indexing, deterministic initialization, independent reference',flush=True)
print('DOP853 max standardized coordinate discrepancies',peaks)
if not (OUT/'checks.json').exists():save(OUT/'checks.json',dict(pass_dev=True,code=sha(__file__),core=sha(D/'core.py'),max_dop853=peaks))
