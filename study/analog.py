"""Post-review nonlinear control. Treat every clean training window as a Gaussian kernel centre."""
from core import *
from analyse import writecsv
from test import seen
def recon(x,r,s):
    # Posterior mean over the training windows, known noise scale, uniform mass.
    atom=histories(x,r.shape[1]).reshape(-1,3*r.shape[1])
    yy=r.reshape(len(r),-1)
    out=[]
    neff=[]
    for chunk in np.array_split(yy,8):
        logp=(chunk@atom.T-.5*(atom**2).sum(1)[None,:])/(s*s)
        weights=np.exp(logp-logp.max(1)[:,None])
        weights/=weights.sum(1)[:,None]
        out.append(weights@atom)
        neff.append(1./(weights**2).sum(1))
    return np.vstack(out).reshape(r.shape),np.concatenate(neff)
def main():
    assert seen('test') and seen('b5')
    rows=[]
    for trial in range(4):
        if not trial:
            x=np.load(OUT/'development.npz')['x']
            origins=np.load(OUT/'test.npz')
            y,n,t=[origins[k] for k in ['y','noise','target']]
            b=np.load(OUT/'b5.npz')
            base=horizon(errors(b['N_fit'],t))
        else:
            X=bank(9300+trial*2,64,257)
            m,s=X.mean((0,1)),X.std((0,1))
            x=(X-m)/s
            test=9301+trial*2
            y,n,t=inputs((bank(test,512,31+STEPS)-m)/s,test)
            base=np.load(OUT/f'refit{trial}.npz')['N_fit']
        est,eff=recon(x,(y+.05*n)[:,-8:],.05)
        ns=nstep(nvar(x,1e-10))
        e=errors(rollout(ns,est),t)
        assert np.isfinite(e).all()
        H=horizon(e)
        diff=base-H
        ci=np.percentile(np.random.default_rng(505).choice(diff,(10000,len(t))).mean(1),[2.5,97.5])
        row=dict(trial=trial,median_neff=np.median(eff),horizon=H.mean(),early=(H<=2).mean(),rmse0=np.sqrt(((est[:,-1]-y[:,-1])**2).mean()),fit_minus_analog=diff.mean(),lo=ci[0],hi=ci[1])
        rows.append(row)
        print('analog',trial,H.mean(),diff.mean(),ci,flush=True)
    writecsv('analog.csv',rows)
if __name__=='__main__':main()
