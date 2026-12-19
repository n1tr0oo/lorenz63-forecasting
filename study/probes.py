"""Robustness probes requested during review. These are descriptive, not confirmatory."""
from core import *
from analyse import writecsv
from sensitivity import metrics
from test import seen
def main():
    assert seen('test') and seen('b5')
    b=np.load(OUT/'b5.npz')
    d=np.load(OUT/'development.npz')
    test=np.load(OUT/'test.npz')
    y,n,t=[test[k] for k in ['y','noise','target']]
    x,mu,sd=d['x'],d['mu'],d['sd']
    raw=b['raw']
    cfg=json.loads((OUT/'choices.json').read_text())['pick']
    N=nstep(nvar(x,cfg['nvar']))
    k=flow(truefield(mu,sd))
    F=flow(learned(field(x,1e-10)))
    rng=np.random.default_rng(1607)
    ii=rng.integers(0,len(y),(10000,len(y)),dtype=np.int32)
    def stats(z):
        q=z[ii].mean(1)
        return dict(estimate=float(z.mean()),lo=np.percentile(q,2.5),hi=np.percentile(q,97.5))
    def H(label):return horizon(errors(b[label],t))
    c={}
    for a,v in [('N_fit','V_raw'),('N_fit','K_raw'),('N_fit','B_raw'),('V_fit','K_eq'),('N_fit','N_lin'),('N_fit','N_raw'),('B_fit','B_raw')]:
        c[a+'-'+v]=stats(H(a)-H(v))
    for a in ('N_raw','N_lin','N_fit','V_raw','B_raw','B_fit','K_eq'):
        c[a+'_early']=stats((H(a)<=2).astype(float))
    c['N_fit-N_raw_early']=stats((H('N_fit')<=2).astype(float)-(H('N_raw')<=2))
    for threshold in (.2,.4,.6):
        c['effect_'+str(threshold)]=stats(horizon(errors(b['N_fit'],t),threshold)-horizon(errors(b['N_raw'],t),threshold))
    save(OUT/'paired_checks.json',c)
    rows=[]
    for label,h,step in [('known5',b['eq'],k),('known15',fit(k,raw,15),k),('learned5',b['fit'],k),('learned15',fit(F,raw,15),k),('known16obs',fit(k,(y+.05*n)[:,-16:],15),k)]:
        pred=rollout(fstep(step),h)
        rows.append(dict(fit=label,end_rmse=np.sqrt(((h[:,-1]-y[:,-1])**2).mean()),lag_rmse=np.sqrt(((h[:,-2]-y[:,-2])**2).mean()),**metrics(pred,t)))
    print('Known ref',[(z['fit'],round(z['mean'],4)) for z in rows],flush=True)
    writecsv('reference.csv',rows)
    # Restore data with matched condition errors. 8 bins, lobe x within-lobe speed quartiles.
    q=y[:,-2]
    d0=b['fit'][:,-2]-q
    f=truefield(mu,sd)(q)
    speed=np.linalg.norm(f,axis=1)
    u=f/speed[:,None]
    group=np.zeros(len(q),dtype=int)
    for side in (0,1):
        idx=np.flatnonzero(((q*sd+mu)[:,0]>0)==bool(side))
        for i,g in enumerate(np.array_split(idx[np.argsort(speed[idx])],4)):group[g]=4*side+i
    parallel=(d0*u).sum(1,keepdims=True)*u
    perp=d0-parallel
    rng=np.random.default_rng(8438)
    rows=[]
    for rep in range(32):
        perm=np.arange(len(y))
        for i in range(8):
            j=np.flatnonzero(group==i)
            perm[j]=rng.permutation(j)
        for tag,err in [('both',d0[perm]),('parallel',perp+parallel[perm]),('transverse',parallel+perp[perm])]:
            h=b['fit'][:,-2:].copy()
            h[:,0]=q+err
            rows.append(dict(perm=rep,part=tag,lag_rms=np.sqrt((err**2).mean()),**metrics(rollout(N,h),t)))
    writecsv('stratified.csv',rows)
    print('permutations',[(part,np.mean([z['mean'] for z in rows if z['part']==part])) for part in ['both','parallel','transverse']],flush=True)
    # Detect occasional serious long-window failures. Error includes every case.
    wide=fit(lambda x:F(F(x)),(y+.05*n)[:,::2])
    e=np.sqrt(((wide[:,-1]-y[:,-1])**2).mean(-1))
    save(OUT/'wide.json',dict(median=np.median(e),max=e.max(),rms=np.sqrt((e**2).mean()),gt04=int((e>.4).sum())))
    # Long-run checks on 64 test cases. No use of these forecasts for horizon or selection.
    torch=torchinit()
    net=network(torch,int(cfg['gru']))
    net.load_state_dict(torch.load(OUT/('gru'+str(cfg['gru'])+'_41.pt'),map_location='cpu',weights_only=True))
    g=grustep(torch,net.eval())
    out=[]
    for label,step in [('K',fstep(k)),('V',fstep(flow(learned(field(x,cfg['field']))))),('N',N),('G41',g)]:
        pr=rollout(step,b['fit'][:64],1600)
        z=pr[:,400:]*sd+mu
        out.append(dict(method=label,failed=int((~np.isfinite(pr[:,-1,0])).sum()),mean_z=np.nanmean(z[:,:,2]),std_x=np.nanstd(z[:,:,0]),p_positive=np.nanmean(z[:,:,0]>0),mean_x=np.nanmean(z[:,:,0])))
    writecsv('long.csv',out)
    print('long',out,flush=True)
if __name__=='__main__':main()
