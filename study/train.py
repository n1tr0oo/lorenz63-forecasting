"""Train and validate. Test data are never constructed here."""
from core import *
import datetime as dt
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def main():
    start=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'choices.json').exists()
    files=['design.md','core.py','train.py']
    pins={p:sha(D/p) for p in files}
    if not (OUT/'design_lock.json').exists():save(OUT/'design_lock.json',dict(utc=utc(),pins=pins))
    assert json.loads((OUT/'design_lock.json').read_text())['pins']==pins
    torch=torchinit()
    print(utc(),'torch',torch.__version__,'numpy',np.__version__,flush=True)
    x=bank(1831,64,257)
    mu,sd=x.mean((0,1)),x.std((0,1))
    x=(x-mu)/sd
    v=(bank(1832,128,31+STEPS)-mu)/sd
    np.savez_compressed(OUT/'development.npz',x=x,mu=mu,sd=sd,val=v)
    y,n,t=inputs(v,1832)
    def score(step,noises=(0.,.05)):
        return [horizon(errors(rollout(step,(y+s*n)[:,-8:]),t)).mean() for s in noises]
    results={}
    for family,regs in [('field',[1e-10,1e-5]),('nvar',[1e-10,1e-6]),('noisy',[1e-10,1e-6])]:
        results[family]=[]
        for reg in regs:
            a=time.perf_counter()
            if family=='field':
                w=field(x,reg)
                step=fstep(flow(learned(w)))
                assert np.allclose(feat(x[0])@w,learned(w)(x[0]))
            else:
                w=nvar(x,reg,family=='noisy')
                step=nstep(w)
            duration=time.perf_counter()-a
            scores=score(step,(.05,) if family=='noisy' else (0.,.05))
            rec=dict(setting=reg,seconds=duration,scores=scores,mean=np.mean(scores))
            results[family].append(rec)
            print(family,rec,flush=True)
    results['gru']=[]
    for size in [32,64]:
        rr=[]
        for seed in (41,42,43):
            tag=f'gru{size}_{seed}'
            dest=OUT/(tag+'.json')
            if dest.exists():
                r=json.loads(dest.read_text())
                assert r['sha256']==sha(OUT/(tag+'.pt'))
            else:
                a=time.perf_counter()
                net,hist=train_gru(torch,x,size,seed)
                duration=time.perf_counter()-a
                torch.save(net.state_dict(),OUT/(tag+'.pt'))
                scores=score(grustep(torch,net))
                r=dict(seed=seed,seconds=duration,scores=scores,loss=hist,sha256=sha(OUT/(tag+'.pt')))
                save(dest,r)
            print(tag,r['seconds'],r['scores'],r['loss'][-1],flush=True)
            rr.append(r)
        results['gru'].append(dict(setting=size,mean=np.mean([r['scores'] for r in rr]),runs=rr))
    pick={k:max(v,key=lambda z:z['mean'])['setting'] for k,v in results.items()}
    save(OUT/'choices.json',dict(utc=utc(),dev_hash=sha(OUT/'development.npz'),pins=pins,validation=results,pick=pick,torch=torch.__version__,numpy=np.__version__,elapsed=time.perf_counter()-start))
    print('Validation locked',pick,utc(),flush=True)
if __name__=='__main__':main()
