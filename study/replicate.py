"""Post-review replications at 5%. Repeat training and testing with settings fixed."""
from core import *
from analyse import writecsv
from test import seen,record
from train import utc
def main():
    assert seen('test')
    cfg=json.loads((OUT/'choices.json').read_text())['pick']
    rows=[]
    torch=torchinit()
    for rep in (1,2,3):
        tag=f'refit{rep}'
        assert not (OUT/(tag+'.npz')).exists()
        train_seed=9300+2*rep
        test_seed=train_seed+1
        print(utc(),'new train/test seeds',train_seed,test_seed,flush=True)
        X=bank(train_seed,64,257)
        m,s=X.mean((0,1)),X.std((0,1))
        X=(X-m)/s
        Y=(bank(test_seed,512,31+STEPS)-m)/s
        y,n,target=inputs(Y,test_seed)
        raw=(y+.05*n)[:,-8:]
        est=fit(flow(learned(field(X,1e-10))),raw)
        lin=linear(X,raw,.05)
        known=flow(truefield(m,s))
        exactfit=fit(known,raw)
        a=time.perf_counter()
        net,hist=train_gru(torch,X,int(cfg['gru']),100+rep)
        print('GRU',rep,'time',time.perf_counter()-a,'final loss',hist[-1],flush=True)
        torch.save(net.state_dict(),OUT/(tag+'_net.pt'))
        z={}
        for label,step in [('N',nstep(nvar(X,cfg['nvar']))),('B',nstep(nvar(X,1e-6))),('V',fstep(flow(learned(field(X,cfg['field']))))),('G',grustep(torch,net)),('K',fstep(known))]:
            for mode,h in [('raw',raw),('fit',est),('lin',lin)]+([('eq',exactfit)] if label=='K' else []):
                e=errors(rollout(step,h),target)
                z[label+'_'+mode]=horizon(e)
                rows.append(dict(rep=rep,train=train_seed,test=test_seed,method=label+'_'+mode,mean=horizon(e).mean(),early=(horizon(e)<=2).mean(),no_exit=(e.max(1)<=.4).mean(),failure=int((~np.isfinite(e[:,-1])).sum())))
        record(tag,z)
        print('gain',rep,(z['N_fit']-z['N_raw']).mean(),(z['N_fit']-z['N_lin']).mean(),(z['N_fit']-z['K_eq']).mean(),flush=True)
    writecsv('replications.csv',rows)
if __name__=='__main__':main()
