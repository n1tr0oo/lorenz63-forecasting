"""Single test release after validation. A restart only fills missing, hash-checked blocks."""
from core import *
from train import utc
import sys
def freeze():
    config=json.loads((OUT/'choices.json').read_text())
    assert config['dev_hash']==sha(OUT/'development.npz')
    assert all(sha(D/p)==s for p,s in config['pins'].items())
    checks=json.loads((OUT/'checks.json').read_text())
    assert checks['pass_dev'] and checks['code']==sha(D/'check.py') and checks['core']==sha(D/'core.py')
    pins={p:sha(D/p) for p in ['core.py','test.py','data/choices.json','data/checks.json','design.md']}
    lock=OUT/'release_lock.json'
    if not lock.exists():
        if (OUT/'test.npz').exists():
            assert sha(OUT/'test.npz')=='55f56dff04c290c475f729463a0b0de71e9a58239821ed48cd00b9a3ee7f213c'
            prev=json.loads((OUT/'test_lock.json').read_text())
            assert prev['pins']=={**pins,'test.py':sha(D/'test_original.py')}
            assert not list(OUT.glob('b*.npz')) and not list(OUT.glob('G*.npz'))
            save(OUT/'test_bank_lock.json',dict(utc=utc(),sha256=sha(OUT/'test.npz'),note="Original attempt stopped on a colliding lock name before any predictions. Retain bank unchanged."))
        save(lock,dict(utc=utc(),pins=pins,seed=1833,analysis="Primary NVAR paired capped time gain. Descriptive alternate ridge, length-two fit, and z-only replacement (last state replaced, preceding kept raw)."))
    assert json.loads(lock.read_text())['pins']==pins
    return config
def record(name,fields):
    p=OUT/(name+'.npz')
    tmp=OUT/(name+'.tmp.npz')
    assert not p.exists()
    np.savez_compressed(tmp,**fields)
    tmp.rename(p)
    save(OUT/(name+'_bank_lock.json'),dict(utc=utc(),sha256=sha(p)))
def seen(name):
    p=OUT/(name+'.npz')
    if p.exists():assert sha(p)==json.loads((OUT/(name+'_bank_lock.json')).read_text())['sha256']
    return p.exists()
def main():
    config=freeze()
    pick=config['pick']
    start=time.perf_counter()
    print(utc(),'Locked settings',pick,flush=True)
    tdata=np.load(OUT/'development.npz')
    x,mu,sd=tdata['x'],tdata['mu'],tdata['sd']
    if not seen('test'):
        val=tdata['val']
        v=(bank(1833,512,31+STEPS)-mu)/sd
        assert len(set(map(tuple,np.vstack((v[:,0],val[:,0],x[:,0])))))==704
        y,n,t=inputs(v,1833)
        record('test',dict(y=y,noise=n,target=t))
    data=np.load(OUT/'test.npz')
    y,n,t=data['y'],data['noise'],data['target']
    f0=flow(learned(field(x,1e-10)))
    k=flow(truefield(mu,sd))
    steppers=dict(N=nstep(nvar(x,pick['nvar'])),V=fstep(flow(learned(field(x,pick['field'])))),K=fstep(k))
    other=nstep(nvar(x,1e-6 if pick['nvar']==1e-10 else 1e-10))
    for pct in (0,1,5,10):
        tag=f'b{pct}'
        if seen(tag):continue
        s=pct/100
        item={}
        durations={}
        def timed(key,fn):
            tic=time.perf_counter()
            item[key]=fn()
            durations[key]=time.perf_counter()-tic
            assert np.isfinite(item[key][:,0]).all(),key
        raw=(y+s*n)[:,-8:]
        timed('raw',lambda:raw)
        timed('lin',lambda:linear(x,raw,s))
        timed('fit',lambda:fit(f0,raw))
        timed('eq',lambda:fit(k,raw))
        for label,step in steppers.items():
            for init in ('raw','lin','fit')+(('eq',) if label=='K' else ()):
                timed(label+'_'+init,lambda:rollout(step,item[init]))
        if pct==5:
            aug=nstep(nvar(x,pick['noisy'],True))
            timed('A_raw',lambda:rollout(aug,raw))
            timed('A_fit',lambda:rollout(aug,item['fit']))
            for init in ('raw','lin','fit'):
                timed('B_'+init,lambda:rollout(other,item[init]))
            short=fit(f0,raw[:,-2:])
            timed('N_short',lambda:rollout(steppers['N'],short))
            endonly=raw.copy()
            endonly[:,-1]=item['fit'][:,-1]
            timed('N_end',lambda:rollout(steppers['N'],endonly))
            timed('N_eq',lambda:rollout(steppers['N'],item['eq']))
            timed('pair2',lambda:short)
        record(tag,item)
        save(OUT/(tag+'_time.json'),durations)
        print(utc(),'saved',tag,flush=True)
    torch=torchinit()
    size=int(pick['gru'])
    evaluation=next(z for z in config['validation']['gru'] if z['setting']==size)
    for r in evaluation['runs']:
        seed=r['seed']
        tag=f'G{seed}'
        if seen(tag):continue
        p=OUT/f'gru{size}_{seed}.pt'
        assert sha(p)==r['sha256']
        net=network(torch,size)
        net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        step=grustep(torch,net.eval())
        pred={}
        duration={}
        for pct in (0,1,5,10):
            b=np.load(OUT/f'b{pct}.npz')
            for init in ('raw','lin','fit'):
                key=f'p{pct}_{init}'
                tic=time.perf_counter()
                pred[key]=rollout(step,b[init])
                duration[key]=time.perf_counter()-tic
            b.close()
        record(tag,pred)
        save(OUT/(tag+'_time.json'),duration)
        print(utc(),'saved',tag,flush=True)
    if not (OUT/'tested.json').exists():
        save(OUT/'tested.json',dict(utc=utc(),seconds=time.perf_counter()-start,complete=True))
    print(utc(),'test complete')
if __name__=='__main__':main()
