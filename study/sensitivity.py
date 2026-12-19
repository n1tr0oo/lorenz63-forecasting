"""Secondary/descriptive probes, run after the primary analysis. No model reselection."""
from core import *
from analyse import writecsv
from test import seen
def tangent():
    # Independent tangent direction, integrated and renormalized in blocks.
    from scipy.integrate import solve_ivp
    def func(_,s):
        x,y,z,u,v,w=s
        return [10*(y-x),x*(28-z)-y,x*y-8*z/3,10*(v-u),(28-z)*u-v-x*w,y*u+x*v-8*w/3]
    s=[1.,2.,3.,1.,0.,0.]
    logs=[]
    for i in range(520):
        r=solve_ivp(func,[0,2],s,method='DOP853',atol=2e-10,rtol=2e-10)
        assert r.success
        s=r.y[:,-1].copy()
        a=np.linalg.norm(s[3:])
        s[3:]/=a
        if i>=20:logs.append(np.log(a)/2)
    return dict(estimate=np.mean(logs),half1=np.mean(logs[:250]),half2=np.mean(logs[250:]),duration=1000,burn=40)
def metrics(pr,t,dt=DT):
    e=errors(pr,t)
    v=horizon(e,dt=dt)
    return dict(mean=v.mean(),bad=(v<=2).mean(),one=np.sqrt((e[:,0]**2).mean()),fail=int((~np.isfinite(e[:,-1])).sum()))
def corrected_mu(x,mu,sd):
    return (x-mu)/sd
def params():
    # Labels available in development, varied only at inference.
    r0=np.random.default_rng(317).uniform(-1,1,64)
    r=np.random.default_rng(318).uniform(-1,1,256)
    X=bank(901,64,257,28+2*r0)
    m,s=X.mean((0,1)),X.std((0,1))
    X=(X-m)/s
    w=field(X,1e-10,r0)
    Y=corrected_mu(bank(902,256,8+STEPS,28+2*r),m,s)
    obs=Y[:,:8]+np.random.default_rng(319).normal(0,.05,(len(Y),8,3))
    t=Y[:,8:]
    def rhs4(u):
        return np.column_stack([feat(u)@w,np.zeros(len(u))])
    g=flow(rhs4)
    def solve():
        x=np.column_stack([obs[:,0],np.zeros(len(Y))])
        ob=lambda u:path(g,u,8)[:,:,:3]
        for j in range(5):
            res=ob(x)
            e=(obs-res).reshape(len(Y),-1,1)
            J=np.stack([((ob(x+d)-res)/1e-6).reshape(len(Y),-1) for d in np.eye(4)*1e-6],2)
            jt=J.transpose(0,2,1)
            dx=np.linalg.solve(jt@J+1e-3*np.eye(4),jt@e).squeeze(2)
            old=(e**2).sum((1,2))
            done=np.zeros(len(Y),bool)
            for a in (1,.5,.25,.125):
                cand=x+dx*a
                cand[:,3]=np.clip(cand[:,3],-1,1)
                ok=(((obs-ob(cand))**2).sum((1,2))<old)&~done
                x[ok]=cand[ok]
                done|=ok
        return ob(x),x[:,3]
    fit4,rr=solve()
    out=[]
    for label,rr0 in [('known',r),('fixed28',np.zeros_like(r)),('estimated',rr)]:
        step=flow(learned(w,rr0))
        inp=fit4 if label=='estimated' else fit(step,obs)
        pred=rollout(fstep(step),inp)
        out.append(dict(condition=label,rho_mae=(2*abs(rr0-r)).mean(),endpoint=np.sqrt(((inp[:,-1]-Y[:,7])**2).mean()),**metrics(pred,t)))
    return out
def main():
    assert seen('test') and seen('b5')
    train=np.load(OUT/'development.npz')
    x=train['x']
    bank0=np.load(OUT/'test.npz')
    y,n,t=[bank0[k] for k in ['y','noise','target']]
    raw=y+.05*n
    field0=learned(field(x,1e-10))
    config=json.loads((OUT/'choices.json').read_text())['pick']
    field1=learned(field(x,config['field']))
    ns=nstep(nvar(x,config['nvar']))
    base=np.load(OUT/'b5.npz')
    rows=[]
    for gap in (1,2):
        for l in [4,8,16]:
            q=raw[:,30-(l-1)*gap:31:gap]
            make=lambda z:flow(z) if gap==1 else (lambda a:flow(z)(flow(z)(a)))
            z=fit(make(field0),q)
            pred=rollout(fstep(make(field1)),z,n=STEPS//gap)
            rows.append(dict(length=l,gap=gap*DT,endpoint=np.sqrt(((z[:,-1]-y[:,-1])**2).mean()),**metrics(pred,t[:,gap-1::gap],gap*DT)))
            if gap==1 and l==8:assert np.allclose(pred,base['V_fit'])
    writecsv('window.csv',rows)
    print('window',[(r['length'],r['gap'],round(r['mean'],3)) for r in rows],flush=True)
    # Diagnostic needs true past. Preserve realized lag-wise error marginals exactly,
    # but rearrange the preceding error, destroying state dependence and pairing.
    obs=base['fit'][:,-2:].copy()
    delta=obs[:,0]-y[:,-2]
    gen=np.random.default_rng(322)
    shuffle=[]
    for rep in range(32):
        j=gen.permutation(len(obs))
        rew=obs.copy()
        rew[:,0]=y[:,-2]+delta[j]
        np.testing.assert_allclose(rew[:,1],obs[:,1])
        shuffle.append(metrics(rollout(ns,rew),t))
    orig=metrics(base['N_fit'],t)
    # Compare local sensitivity to perturbations at each lag, to equal
    # perturbations and to displacements tangent to the learned flow.
    x0=y[:,-2:]
    f=flow(field0)
    def jac(func,z):
        return np.stack([(func(z+a)-func(z-a))/2e-6 for a in np.eye(3)*1.e-6],-1)
    pair=lambda a,b:np.stack([a,b],1)
    Jp=jac(lambda a:ns(pair(a,x0[:,1])),x0[:,0])
    Jc=jac(lambda a:ns(pair(x0[:,0],a)),x0[:,1])
    Jf=jac(f,x0[:,0])
    norm=lambda a:np.sqrt(np.mean(np.sum(a**2,(1,2)))/3)
    M=Jp+Jc@Jf
    stats=dict(fit=orig,perm_mean=np.mean([a['mean'] for a in shuffle]),perm_range=[min(a['mean'] for a in shuffle),max(a['mean'] for a in shuffle)],perm_one=np.mean([a['one'] for a in shuffle]),jac_previous=norm(Jp),jac_current=norm(Jc),independent=np.hypot(norm(Jp),norm(Jc)),tangent=norm(M),tangent_input=np.hypot(1.,norm(Jf)),equal=norm(Jp+Jc),permutations=shuffle)
    save(OUT/'pairing.json',stats)
    print('diag',stats['perm_mean'],stats['independent'],stats['tangent'],flush=True)
    p=params()
    print('parameter',p,flush=True)
    writecsv('rho.csv',p)
    ll=tangent()
    print('LLE',ll)
    save(OUT/'lyap.json',ll)
if __name__=='__main__':main()
