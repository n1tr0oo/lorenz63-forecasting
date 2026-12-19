"""Post-hoc CPU cost. One warm-up, five runs, 512 paired origins per batch. No I/O, loading or training."""
from core import *
from analyse import writecsv
from analog import recon
def main():
    b=np.load(OUT/'b5.npz')
    d=np.load(OUT/'development.npz')
    x=d['x']
    q=b['raw']
    cfg=json.loads((OUT/'choices.json').read_text())['pick']
    k=flow(truefield(d['mu'],d['sd']))
    g=flow(learned(field(x,1e-10)))
    ns=nstep(nvar(x,cfg['nvar']))
    torch=torchinit()
    net=network(torch,int(cfg['gru']))
    net.load_state_dict(torch.load(OUT/('gru'+str(cfg['gru'])+'_41.pt'),map_location='cpu',weights_only=True))
    gs=grustep(torch,net.eval())
    lib=histories(x,8).reshape(-1,24)
    def analog():
        mass=(q.reshape(-1,24)@lib.T-.5*(lib*lib).sum(1))/.05**2
        p=np.exp(mass-mass.max(1,keepdims=True))
        return ((p/p.sum(1,keepdims=True))@lib).reshape(q.shape)
    action={'Raw NVAR':lambda:rollout(ns,q),'Affine NVAR':lambda:rollout(ns,linear(x,q,.05)),'Fit NVAR':lambda:rollout(ns,fit(g,q)),'Fit GRU':lambda:rollout(gs,fit(g,q)),'Fit known':lambda:rollout(fstep(k),fit(k,q)),'Analog NVAR':lambda:rollout(ns,analog())}
    rows=[]
    for label,fn in action.items():
        z=fn()
        assert np.isfinite(z).all()
        times=[]
        for i in range(5):
            tic=time.perf_counter()
            z=fn()
            times.append(time.perf_counter()-tic)
        rows.append(dict(method=label,median_s=np.median(times),min_s=min(times),max_s=max(times),batch=len(q),amortized_ms=np.median(times)*1000/len(q)))
    print(rows,flush=True)
    writecsv('cost.csv',rows)
if __name__=='__main__':main()
