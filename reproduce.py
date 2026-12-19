"""Offline, no training. Regenerate the revised tables and figures from archived outputs."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
import argparse
if not __debug__:
    raise RuntimeError("Run without -O. Scientific checks require assertions.")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--fresh',type=Path,help='Directory created by train_fresh.py')
args=parser.parse_args()
root=Path(__file__).resolve().parent
run=args.fresh.resolve() if args.fresh else root
src=run/'study'/'data'
if args.fresh and (not src.is_dir() or src.samefile(root/'study'/'data')):
    parser.error("Expected a separate completed training run")
out=run/'regenerated'
out.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(s):return np.load(src/(s+'.npz'),allow_pickle=False)
def read(name):return list(csv.DictReader((src/name).open(encoding='utf-8-sig')))
def export(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def check(a,b,tol=1.e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=0.)
def js(name):return json.loads((src/(name+'.json')).read_text('utf-8-sig'))
for line in (root/'inputs.sha256').read_text('utf8').splitlines():
    h,file=line.split('  ',1)
    if args.fresh and (file.startswith('study/data/') or Path(file).name in ('test_original.py','verify_tables.py','figures.py')):
        continue
    if sha(run/file)!=h:raise ValueError('Hash mismatch in '+file)
labels=['design_lock','choices','release_lock']
if not args.fresh:
    labels.append('test_lock')
for label in labels:
    for file,h in js(label)['pins'].items():
        if label=='test_lock' and file=='test.py':file='test_original.py'
        assert sha(src.parent/file)==h,(label,file)
assert sha(src/'test.npz')==js('test_bank_lock')['sha256']
assert sha(src/'development.npz')==js('choices')['dev_hash']
for tag in ('b0','b1','b5','b10','G41','G42','G43','refit1','refit2','refit3'):
    assert sha(src/(tag+'.npz'))==js(tag+'_bank_lock')['sha256']
assert len(set((1831,1832,1833,101832,101833,9302,9303,9304,9305,9306,9307,109303,109305,109307)))==14
x=data('development')['x']
y,noise,t=[data('test')[k] for k in ('y','noise','target')]
n=len(t)
assert (n,t.shape[1],x.shape)==(512,240,(64,257,3))
b=data('b5')
check(b['raw'],(y+.05*noise)[:,-8:])
# Recover the archived map from its inputs and first outputs, never from target labels.
ii,jj=np.triu_indices(6)
def phi(p):return np.c_[np.ones(len(p)),p,p[:,ii]*p[:,jj]]
def pair(mat):return mat[:,-2:].reshape(n,6)
X=phi(pair(b['raw']))
W,_,rank,_=np.linalg.lstsq(X,b['N_raw'][:,0]-b['raw'][:,-1],rcond=None)
assert rank==28
def step(p):return p[:,3:]+phi(p)@W
P=np.concatenate([b['fit'][:,-2:],b['N_fit']],1)
err=np.max(abs(step(np.concatenate([P[:,:-2],P[:,1:-1]],2).reshape(-1,6))-P[:,2:].reshape(-1,3)))
check(err,0)
F=phi(np.concatenate([x[:,:-2],x[:,1:-1]],2).reshape(-1,6))
Y=(x[:,2:]-x[:,1:-1]).reshape(-1,3)
normal=np.max(abs(F.T@(F@W-Y)/len(F)+1.e-10*W))
check(normal,0)
checks=dict(rank=int(rank),fitted_path_max_error=err,ridge_normal_residual=normal,cond_design=np.linalg.cond(F),cond_reg=np.linalg.cond(F.T@F/len(F)+1.e-10*np.eye(28)))
# Exact replay of the existing nonlinear control from its training library.
lib=np.stack([x[:,i:i+8] for i in range(250)],axis=1).reshape(-1,24)
weights=softmax(-cdist(b['raw'].reshape(n,-1),lib,'sqeuclidean')/(2*.05**2),axis=1)
ess=1/(weights**2).sum(1)
group=1/(weights.reshape(n,64,250).sum(2)**2).sum(1)
est=(weights@lib).reshape(n,8,3)
v=pair(est)
forecast=[]
for _ in range(240):
    h=step(v);forecast.append(h);v=np.c_[v[:,3:],h]
analog=np.stack(forecast,axis=1)
del weights
def errors(p):
    bad=(~np.isfinite(p)|(abs(p)>100)).any(2)
    return np.where(bad,np.inf,np.sqrt(np.mean((p-t)**2,2))),bad.any(1)
def score(e,q=.4,cap=6.,stride=1):
    k=int(cap*40)//stride
    c=e[:,stride-1::stride][:,:k]>q
    steps=np.where(c.any(1),c.argmax(1)+1,k)*stride
    return steps*.025,~c.any(1),steps
def bootseed(seed):
    return np.random.default_rng(seed).integers(0,n,(10000,n),dtype=np.int32)
idx=bootseed(1305)
def stats(k,d,units,seed=1305):
    # Bootstrap the original TU differences. Classify signs on the exact grid.
    assert units.shape==d.shape==(n,) and units.dtype.kind=='i'
    wins=int(np.count_nonzero(units>0))
    ties=int(np.count_nonzero(units==0))
    losses=int(np.count_nonzero(units<0))
    assert wins+ties+losses==n
    if seed==505:r=np.random.default_rng(505).choice(d,(10000,n))
    else:r=d[idx if seed==1305 else bootseed(seed)]
    lo,hi=np.percentile(r.mean(1),[2.5,97.5])
    return dict(name=k,mean=d.mean(),lo=lo,hi=hi,seed=seed,sd=d.std(ddof=1),median=np.median(d),q1=np.quantile(d,.25),q3=np.quantile(d,.75),wins=wins,ties=ties,losses=losses)
tables=[];effects=[];sens=[];cases={'case':np.arange(n)}
mets={(int(r['noise']),r['method']):r for r in read('metrics.csv')}
for s in (0,1,5,10):
    bank=data('b'+str(s))
    check(bank['raw'],(y+noise*s/100)[:,-8:])
    H={};E={};D={};T={}
    def record(key,paths):
        ticks=[];vv=[];e0=[];miss=[];bad=[];mse=[]
        for p in paths:
            e,f=errors(p);z,no,st=score(e);ticks.append(st)
            vv.append(z);e0.append((z<=2)*1.);bad.append(f);miss.append(no);mse.append((p[:,0]-t[:,0])**2)
            if len(paths)==1:E[key]=e
        # One TU = 120 thirds of a sampling step. Sum the three GRU
        # integer crossing indices before any division or time conversion.
        assert len(ticks) in (1,3)
        T[key]=np.sum(ticks,axis=0,dtype=np.int64)*(3//len(ticks))
        H[key]=np.mean(vv,0);D[key]=np.mean(e0,0)
        row=dict(noise=s,method=key,H=H[key].mean(),early=D[key].mean(),no_exit=np.mean(miss),failures=np.sum(bad),one_step_rms=np.sqrt(np.mean(mse)))
        if (s,key) in mets:
            a=mets[s,key]
            for i,j in [('H','vpt'),('early','bad'),('no_exit','no_exit'),('failures','failed')]:check(row[i],float(a[j]))
        tables.append(row)
        if s==5:
            cases[key]=H[key];cases[key+'_early']=D[key];cases[key+'_nocross']=np.mean(miss,0)
            if len(paths)>1:
                for a,h in enumerate(vv):cases[key+str(41+a)]=h
    for k in bank.files:
        if '_' in k:record(k,[bank[k]])
    for k in ['raw','lin','fit']:record('G_'+k,[data('G'+str(j))['p'+str(s)+'_'+k] for j in (41,42,43)])
    effects.append(stats('N_fit-raw_'+str(s),H['N_fit']-H['N_raw'],T['N_fit']-T['N_raw']))
    if s!=5:continue
    record('analog',[analog])
    for k,m in [('N_fit','N_lin'),('B_fit','B_raw'),('B_fit','B_lin'),('B_raw','N_raw'),('B_fit','N_fit'),('N_short','N_raw'),('N_fit','N_short'),('N_end','N_raw'),('N_fit','N_end'),('N_fit','N_eq'),('N_fit','K_eq'),('V_fit','V_raw'),('K_fit','K_raw'),('G_fit','G_raw'),('A_fit','A_raw'),('K_raw','N_raw'),('N_fit','analog')]:
        effects.append(stats(k+'-'+m,H[k]-H[m],T[k]-T[m],505 if m=='analog' else 1305))
    d=H['N_fit']-H['N_raw'];g=H['B_fit']-H['B_raw'];da=H['N_fit']-H['analog']
    interaction=(T['N_fit']-T['N_raw'])-(T['B_fit']-T['B_raw'])
    early=(T['N_fit']<=240).astype(int)-(T['N_raw']<=240).astype(int)
    effects.extend([stats('ridge_interaction',d-g,interaction,172),
                    stats('early_change',D['N_fit']-D['N_raw'],early),
                    stats('B_alternate_boot',g,T['B_fit']-T['B_raw'],1607)])
    for a in (0,1):
        for z in (0,1):checks['early_raw%d_fit%d'%(a,z)]=int(sum((D['N_raw']==a)&(D['N_fit']==z)))
    for q in (.2,.4,.6):
        for cap in (2,4,6):
            for stride in (1,2):
                values={k:score(E[k],q,cap,stride)[0] for k in ('N_raw','N_fit','N_lin','B_raw','B_fit','analog')}
                a=values['N_fit']
                sens.append(dict(threshold=q,cap=cap,eval_stride=stride,raw=a.mean()-values['N_raw'].mean(),affine=(a-values['N_lin']).mean(),analog=(a-values['analog']).mean(),strong=(values['B_fit']-values['B_raw']).mean()))
    arm=read('analog.csv')[0]
    analog_row=next(q for q in effects if q['name']=='N_fit-analog')
    check([np.median(ess),H['analog'].mean(),D['analog'].mean(),np.sqrt(np.mean((est[:,-1]-y[:,-1])**2)),da.mean(),analog_row['lo'],analog_row['hi']],[float(arm[k]) for k in ['median_neff','horizon','early','rmse0','fit_minus_analog','lo','hi']])
    effects.append(stats('ridge_interaction_common',d-g,interaction))
    effects.append(stats('N_fit-V_fit',H['N_fit']-H['V_fit'],T['N_fit']-T['V_fit']))
    resid=np.sqrt(np.mean((bank['fit']-bank['raw'])**2,axis=(1,2)))
    at0=np.sqrt(np.mean((bank['fit'][:,-1]-y[:,-1])**2,axis=1))
    cases.update(fit_residual_rms=resid,fit_error0=at0)
    checks.update(fit_residual_p50_p95_max=np.quantile(resid,[.5,.95,1]).tolist(),fit_error0_p50_p95_max=np.quantile(at0,[.5,.95,1]).tolist(),fit_error0_over_threshold=int(sum(at0>.4)),n_perm=len(js('pairing')['permutations']))
    cases.update(window_count=ess,trajectory_count=group,fit_raw=d,fit_analog=da,interaction=interaction/120,interaction_steps=interaction//3)
    checks.update(window_median=np.median(ess),window_lt2=np.mean(ess<2),trajectory_median=np.median(group),trajectory_lt2=np.mean(group<2),early_analog_change=np.mean(D['N_fit']-D['analog']))
    effects.append(stats('N_lin-N_raw',H['N_lin']-H['N_raw'],T['N_lin']-T['N_raw']))
    assert (interaction%3==0).all()
    # Independent regrouping: change in raw minus change in fitted.
    other=(T['B_raw']-T['N_raw'])-(T['B_fit']-T['N_fit'])
    np.testing.assert_array_equal(other,interaction)
    for i in (96,175,442):
        assert interaction[i]==0 and cases['interaction'][i]==0
    for key in ['G_raw','G_fit']:
        assert (T[key]>=3).all() and (T[key]<=720).all()
        np.testing.assert_array_equal(T[key],sum(np.searchsorted(np.arange(241)*.025,cases[key+str(j)]) for j in (41,42,43)))
assert len(mets)==len(tables)-1 and not any(a['failures'] for a in tables)
# Regression checks use constants only as test expectations, never as computed counts.
by_name={z['name']:z for z in effects}
for key,counts in [('ridge_interaction',(335,31,146)),('ridge_interaction_common',(335,31,146)),('N_fit-raw_5',(438,13,61)),('N_fit-analog',(292,60,160)),('G_fit-G_raw',(417,3,92))]:
    assert tuple(by_name[key][q] for q in ('wins','ties','losses'))==counts,key
print('Integer-grid sign and GRU regression checks passed.')
export('scores.csv',tables);export('contrasts.csv',effects);export('sensitivity.csv',sens)
# Exact quadratic expansion of the archived one-step forecast in standardized units.
p=pair(y);r=step(p)-t[:,0]
J=np.broadcast_to(W[1:7].T,(n,3,6)).copy();J[:,:,3:]+=np.eye(3)
for w,i,j in zip(W[7:],ii,jj):
    J[:,:,i]+=np.outer(p[:,j],w);J[:,:,j]+=np.outer(p[:,i],w)
decomp=[]
for label,z in [('raw',b['raw']),('lin',b['lin']),('fit',b['fit']),('analog',est)]:
    e=pair(z)-p
    A=np.einsum('nij,nj->ni',J[:,:,:3],e[:,:3]);B=np.einsum('nij,nj->ni',J[:,:,3:],e[:,3:])
    Q=(e[:,ii]*e[:,jj])@W[7:];L=A+B;R=Q+r;actual=step(pair(z))-t[:,0]
    check(actual,L+R)
    check(actual,(analog if label=='analog' else b['N_'+label])[:,0]-t[:,0])
    avg=np.mean
    decomp.append(dict(arm=label,lag_rms=np.sqrt(avg(e[:,:3]**2)),end_rms=np.sqrt(avg(e[:,3:]**2)),A2=avg(A*A),B2=avg(B*B),twice_AB=2*avg(A*B),linear=avg(L*L),clean_residual=avg(r*r),quadratic=avg(Q*Q),remainder=avg(R*R),twice_LR=2*avg(L*R),total=avg(actual*actual)))
export('one_step.csv',decomp)
export('paired.csv',[{k:v[i] for k,v in cases.items()} for i in range(n)])
rep=[]
for j in range(4):
    T=data('refit'+str(j)) if j else cases
    if j:
        for a in read('replications.csv'):
            if int(a['rep'])==j:
                assert int(a['train'])==9300+2*j and int(a['test'])==9301+2*j
                h=T[a['method']]
                check([h.mean(),np.mean(h<=2)],[float(a['mean']),float(a['early'])])
    rep.append(dict(bank=j,N=(T['N_fit']-T['N_raw']).mean(),B=(T['B_fit']-T['B_raw']).mean(),vs_known=(T['N_fit']-T['K_eq']).mean(),vs_analog=float(read('analog.csv')[j]['fit_minus_analog']),analog_evidence='replay' if not j else 'archived summary only'))
export('banks.csv',rep)
checks.update(bank_sd=np.std([r['N'] for r in rep],ddof=1),bank_mean=np.mean([r['N'] for r in rep]),gru_repeat_fail=sum(int(a['failure']) for a in read('replications.csv') if a['method'].startswith('G_')))
(out/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n',encoding='utf8')
print('Verified', 'fresh run' if args.fresh else 'archive', 'including locks, pairing,',len(mets),'scores, analog summary, one-step identities and repeats.')
print('Recalculated',cases['fit_raw'].mean(),(cases['B_fit']-cases['B_raw']).mean(),cases['fit_analog'].mean())
if (root/'figures.py').is_file():
    import runpy
    runpy.run_path(str(root/'figures.py'),init_globals=dict(out=out,cases=cases,rep=rep,effects=effects))
if (root/'expected').is_dir():
    for f in (root/'expected').glob('*.csv'):
        rows=list(csv.DictReader(f.open(encoding='utf-8')))
        actual=list(csv.DictReader((out/f.name).open(encoding='utf-8')))
        assert len(rows)==len(actual)
        for u,v in zip(rows,actual):
            assert list(u)==list(v)
            for k in u:
                if k in ('wins','ties','losses','interaction_steps','case','seed'):
                    assert int(u[k])==int(v[k]),(k,u[k],v[k])
                elif u[k]!=v[k]:check(float(u[k]),float(v[k]),1.e-7)
    print('Matched all supplied reference CSVs within 1e-7.')
