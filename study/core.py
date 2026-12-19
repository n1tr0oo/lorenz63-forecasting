"""Study C. Deterministic CPU numerical routines, no files or network on import."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import time, json, hashlib
from pathlib import Path
from functools import lru_cache
D=Path(__file__).resolve().parent
OUT=D/'data'
DT=.025
STEPS=240
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,obj):
    body=json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False,default=float)+'\n'
    with Path(path).open('x',encoding='utf8',newline='\n') as f:f.write(body)
def rk(f,x,h):
    a=f(x)
    b=f(x+h*.5*a)
    c=f(x+h*.5*b)
    d=f(x+h*c)
    return x+h/6*(a+2*b+2*c+d)
def rhs(x,rho=28.):
    a,b,c=x.T
    return np.array([10*(b-a),a*(rho-c)-b,a*b-8/3*c]).T
def bank(seed,n,k,rho=28.,sub=10,spin=20.):
    """First point at spin. Subsequent k-1 observations DT apart."""
    gen=np.random.default_rng(seed)
    x=gen.uniform([-15.,-15.,5.],[15.,15.,40.],(n,3))
    f=lambda y:rhs(y,rho)
    h=DT/sub
    for _ in range(round(spin/h)):x=rk(f,x,h)
    data=[x]
    for _ in range(k-1):
        for __ in range(sub):x=rk(f,x,h)
        data.append(x)
    return np.stack(data,axis=1)
@lru_cache(maxsize=12)
def idx(n):return np.triu_indices(n)
def feat(x):
    i,j=idx(x.shape[-1])
    return np.concatenate([np.ones_like(x[:,:1]),x,x[:,i]*x[:,j]],1)
def ridge(x,y,reg):
    return np.linalg.solve(x.T@x+len(x)*reg*np.eye(x.shape[1]),x.T@y)
def field(data,reg,extra=None):
    n,l,_=data.shape
    x=data.reshape(-1,3)
    if extra is not None:x=np.column_stack((x,np.repeat(extra,l)))
    phi=feat(x).reshape(n,l,-1)
    A=(phi[:,:-2]+4*phi[:,1:-1]+phi[:,2:])/6
    v=(data[:,2:]-data[:,:-2])/(2*DT)
    return ridge(A.reshape(-1,A.shape[-1]),v.reshape(-1,3),reg)
def learned(w,rho=None):
    # Expand symmetric quadratic into bilinear form, with row-major samples.
    if rho is not None:
        return lambda x:feat(np.column_stack((x,rho)))@w
    q=np.zeros((3,3,3))
    q[idx(3)]=w[4:]
    return lambda x:w[0]+x@w[1:4]+np.einsum('bi,ijk,bj->bk',x,q,x)
def truefield(mu,sd,rho=28.):
    return lambda x:rhs(x*sd+mu,rho)/sd
def flow(f,h=DT):
    return lambda x:rk(f,rk(f,x,h/2),h/2)
def histories(x,l=8):
    return np.lib.stride_tricks.sliding_window_view(x,l,axis=1).transpose(0,1,3,2).reshape(-1,l,3)
def linear(data,y,sigma):
    if sigma==0:return y.copy()
    mat=histories(data,y.shape[1]).reshape(-1,y.shape[1]*3)
    m=mat.mean(0)
    c=(mat-m).T@(mat-m)/len(mat)
    a=np.linalg.solve(c+sigma**2*np.eye(len(c)),c)
    return ((y.reshape(len(y),-1)-m)@a+m).reshape(y.shape)
def path(g,x,l):
    hist=[x]
    for i in range(1,l):hist.append(g(hist[-1]))
    return np.stack(hist,axis=1)
def fit(g,y,it=5):
    # Use forward-difference Jacobians so learned and known equations share the solver.
    # Do not stack perturbed cases: per-case parameters must stay aligned.
    eps=1e-6
    n,l,_=y.shape
    x=y[:,0].copy()
    z=path(g,x,l)
    for i in range(it):
        j=np.stack([((path(g,x+d,l)-z)/eps).reshape(n,-1) for d in np.eye(3)*eps],2)
        jt=j.transpose(0,2,1)
        r=(y-z).reshape(n,-1,1)
        dx=np.linalg.solve(jt@j+1e-3*np.eye(3),jt@r).squeeze(2)
        chi=np.sum((y-z)**2,axis=(1,2))
        accepted=np.zeros(n,dtype=bool)
        for a in (1.,.5,.25,.125):
            cand=x+a*dx
            trial=path(g,cand,l)
            ok=(np.sum((trial-y)**2,axis=(1,2))<chi)&~accepted
            x[ok],z[ok]=cand[ok],trial[ok]
            accepted |= ok
            if accepted.all():break
    return z
def nvar(data,reg,noisy=False):
    h=histories(data,3)
    a=h[:,:2].reshape(-1,6)
    t=h[:,2]
    if noisy:
        gen=np.random.default_rng(410)
        a=np.tile(a,(8,1))+gen.normal(0,.05,(8*len(a),6))
        t=np.tile(t,(8,1))
    return ridge(feat(a),t-a[:,3:],reg)
def nstep(w):return lambda h:h[:,-1]+feat(h[:,-2:].reshape(-1,6))@w
def fstep(f):return lambda h:f(h[:,-1])
def rollout(step,h,n=STEPS):
    h=h.copy()
    out=np.empty((len(h),n,3))
    fail=np.zeros(len(h),bool)
    for i in range(n):
        x=step(h)
        fail |= (~np.isfinite(x)).any(1) | (np.abs(x)>100).any(1)
        out[:,i]=x
        out[fail,i]=np.nan
        x[fail]=0
        h[:,:-1]=h[:,1:].copy()
        h[:,-1]=x
    return out
def errors(pred,truth):
    e=np.sqrt(((pred-truth)**2).mean(-1))
    return np.where(np.isfinite(e),e,np.inf)
def horizon(e,threshold=.4,dt=DT):
    cross=e>threshold
    return np.where(cross.any(1),cross.argmax(1)+1,e.shape[1])*dt
def inputs(v,seed):
    # bank v has 31 observations through t=0, then 240 target points
    y=v[:,:31].copy()
    return y,np.random.default_rng(seed+100000).standard_normal(y.shape),v[:,31:]
def torchinit():
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return torch
def network(torch,size):
    class GRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.g=torch.nn.GRU(3,size,batch_first=True)
            self.out=torch.nn.Linear(size,3)
        def forward(self,x):
            _,h=self.g(x)
            return self.out(h[0])
    return GRU()
def grustep(torch,net):
    @torch.no_grad()
    def step(h):
        return h[:,-1]+net(torch.as_tensor(h,dtype=torch.float32)).numpy()
    return step
def train_gru(torch,x,size,seed):
    torch.manual_seed(seed)
    net=network(torch,size)
    data=torch.tensor(histories(x,9),dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00015)
    hist=[]
    for epoch in range(50):
        total=0.
        for ii in torch.randperm(len(data)).split(512):
            batch=data[ii]
            pred=net(batch[:,:-1])
            loss=((pred-(batch[:,-1]-batch[:,-2]))**2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=float(loss.detach())*len(ii)
        sched.step()
        hist.append(total/len(data))
    return net.eval(),hist
