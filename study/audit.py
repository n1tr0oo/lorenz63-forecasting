"""Recalculate first-exit statistics and a subset of fitted trajectories without importing the model pipeline."""
from pathlib import Path
import numpy as np, hashlib,csv,json
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
d=Path(__file__).parent/'data'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f in d.glob('*_bank_lock.json'):
    p=d/(f.name.replace('_bank_lock.json','.npz'))
    assert digest(p)==json.loads(f.read_text())['sha256']
assert all((d/(n+'_bank_lock.json')).exists() for n in ['test','b0','b1','b5','b10','G41','G42','G43'])
for f in ['design_lock','release_lock']:
    for k,h in json.loads((d/(f+'.json')).read_text())['pins'].items():
        assert digest(d.parent/k)==h
test=np.load(d/'test.npz')
target=test['target']
cases=np.arange(512)
def compute(p):
    assert p.shape==(512,240,3) and np.isfinite(p).all()
    e2=((p-target)**2).sum(2)/3
    start=np.min(np.where(e2>.16,np.arange(1,241),241),axis=1)
    cap=np.minimum(start,240)/40
    return [cap,start<=80,start==241]
C={}
rows=list(csv.DictReader((d/'metrics.csv').open()))
for row in rows:
    m,s=row['method'],row['noise']
    b=np.load(d/f'b{s}.npz')
    if m.startswith('G_'):
        src=[np.load(d/f'G{j}.npz')[f'p{s}_{m[2:]}'] for j in (41,42,43)]
    else:src=[b[m]]
    hh,bb,nn=np.mean([compute(z) for z in src],0)
    for key,arr in zip(('vpt','bad','no_exit'),[hh,bb,nn]):
        np.testing.assert_allclose(np.mean(arr),float(row[key]),rtol=1e-11,atol=1e-11)
    C[(s,m)]=hh
contrast=list(csv.DictReader((d/'contrasts.csv').open()))
for r in contrast:
    q=C[(r['noise'],r['interest'])]-C[(r['noise'],r['reference'])]
    np.testing.assert_allclose(float(r['delta']),np.mean(q),atol=1e-12)
ref=C['5','N_fit']-C['5','N_raw']
rng=np.random.default_rng(144)
ci=np.quantile(np.mean(rng.choice(ref,size=(20000,512)),axis=1),[.025,.975])
assert ci[0]>.2
a=np.load(d/'development.npz')
v=np.load(d/'b5.npz')
assert np.array_equal(v['raw'],(test['y']+.05*test['noise'])[:,-8:])
# Independently refit regularized NVAR via SVD, no normal equations.
x=a['x']
def poly(z):
    return np.column_stack([np.ones(len(z)),z]+[z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i,z.shape[1])])
X=np.concatenate([x[:,:-2],x[:,1:-1]],axis=-1).reshape(-1,6)
L=poly(X)
D=(x[:,2:]-x[:,1:-1]).reshape(-1,3)
reg=json.loads((d/'choices.json').read_text())['pick']['nvar']
W=np.linalg.lstsq(np.vstack([L,np.sqrt(reg*len(X))*np.eye(L.shape[1])]),np.vstack([D,np.zeros((L.shape[1],3))]),rcond=None)[0]
maxdiff=[]
for label in ['raw','lin','fit']:
    pair=v[label][:,-2:].reshape(-1,6)
    x1=pair[:,3:]+poly(pair)@W
    dif=np.max(abs(x1-v['N_'+label][:,0]))
    maxdiff.append(float(dif))
    assert dif<1e-5
# Check test numerical integration against DOP853, same state at forecast time.
def system(time,u):
    return (10*(u[1]-u[0]),u[0]*(28-u[2])-u[1],u[0]*u[1]-(8/3)*u[2])
sd=a['sd']
mu=a['mu']
t=np.arange(1,241)/40
idx=np.arange(0,512,16)
errs=[]
for j in idx:
    traj=solve_ivp(system,(0,6),mu+sd*test['y'][j,-1],t_eval=t,method='DOP853',rtol=1e-12,atol=1e-13)
    assert traj.success
    errs.append(np.max(abs((traj.y.T-mu)/sd-target[j])))
assert max(errs)<.01
# Informative failure and disagreement counts for the two-TU crossing
raw=C['5','N_raw']<=2
z=C['5','N_fit']<=2
pairs={'rescued':int((raw&~z).sum()),'harmed':int((~raw&z).sum()),'both_failed':int((raw&z).sum()),'neither_failed':int((~raw&~z).sum())}
res=dict(metrics=len(rows),contrasts=len(contrast),new_ci=ci.tolist(),one_step_SVD_max_abs=maxdiff,DOP853_max=float(max(errs)),nref=len(idx),early=pairs)
print(res)
if not (d/'audit.json').exists():(d/'audit.json').write_text(json.dumps(res,indent=2))
