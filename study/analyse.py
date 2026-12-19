"""Preserve all forecasts and adverse outcomes. Pair by independent origin."""
from core import *
import csv
from test import seen
def writecsv(name,rows):
    with (OUT/name).open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def main():
    assert (OUT/'tested.json').exists() and all(seen(n) for n in ('test','G41','G42','G43','b0','b1','b5','b10'))
    b=np.load(OUT/'test.npz')
    y=b['y'][:,-1]
    t=b['target']
    sd=np.load(OUT/'development.npz')['sd']
    draws=np.random.default_rng(1305).integers(0,len(t),size=(10000,len(t)),dtype=np.int32)
    def ci(x):
        a=x[draws].mean(1)
        return [float(x.mean()),*np.percentile(a,[2.5,97.5]).tolist()]
    rows,cc,seedrows,percase,initrows=[],[],[],[],[]
    curves={}
    gs=[np.load(OUT/f'G{j}.npz') for j in (41,42,43)]
    for pct in [0,1,5,10]:
        b=np.load(OUT/f'b{pct}.npz')
        dur=json.loads((OUT/f'b{pct}_time.json').read_text())
        for name in ('raw','lin','fit','eq')+(('pair2',) if pct==5 else ()):
            delta=b[name][:,-1]-y
            e0=np.sqrt((delta**2).mean(-1))
            initrows.append(dict(noise=pct,history=name,endpoint_rms=np.sqrt((delta**2).mean()),mean_endpoint=e0.mean(),median_endpoint=np.median(e0),seconds=dur[name]))
        preds={k:[b[k]] for k in b.files if '_' in k}
        preds.update({'G_'+r:[z[f'p{pct}_{r}'] for z in gs] for r in ('raw','lin','fit')})
        times={}
        for k,v in preds.items():
            e=np.stack([errors(z,t) for z in v])
            h=np.stack([horizon(z) for z in e])
            times[k]=h.mean(0)
            if k.startswith('G_'):
                dur[k]=np.mean([json.loads((OUT/f'G{seed}_time.json').read_text())[f'p{pct}_'+k[2:]] for seed in (41,42,43)])
                for j in range(3):
                    seedrows.append(dict(noise=pct,method=k,seed=41+j,h=h[j].mean(),bad=(h[j]<=2).mean()))
            if pct==5:
                for j in range(len(t)):
                    percase.append(dict(origin=j,method=k,vpt=h[:,j].mean(),bad=(h[:,j]<=2).mean(),censor=(e[:,j].max(1)<=.4).mean()))
            m,lo,hi=ci(times[k])
            item=dict(noise=pct,method=k,vpt=m,lower=lo,upper=hi,bad=(h<=2).mean(),median=np.median(h),no_exit=(e.max(2)<=.4).mean(),failed=(~np.isfinite(e[:,:,-1])).sum(),rollouts=h.size,seconds=dur[k])
            for z in (.2,.6):
                item['vpt'+str(int(z*10))]=np.mean([horizon(r,z).mean() for r in e])
            diff=np.stack(v)-t[None,:,:,:]
            for j in (1,10,20,40,80,160,240):
                a=diff[:,:,j-1]
                if np.isfinite(a).all():
                    item[f'nrmse_{j}']=np.sqrt((a*a).mean())
                    item[f'mse_{j}']=np.mean((a*sd)**2)
                    item[f'mae_{j}']=np.mean(np.abs(a*sd))
                    item[f'rmse_{j}']=np.sqrt(item[f'mse_{j}'])
                else:
                    for z in ('nrmse','mse','mae','rmse'):item[f'{z}_{j}']=''
            rows.append(item)
            curves[f'p{pct}_{k}_surv']=np.mean(np.maximum.accumulate(e,2)<=.4,(0,1))
            curves[f'p{pct}_{k}_nrmse']=np.sqrt((e**2).mean((0,1)))
        for a,r in [('N_fit','N_raw'),('N_fit','N_lin'),('V_fit','V_raw'),('V_fit','V_lin'),('G_fit','G_raw'),('G_fit','G_lin'),('N_fit','V_fit'),('N_fit','K_eq'),('K_fit','K_eq'),('V_fit','K_fit'),('G_fit','N_fit'),('K_eq','K_raw'),('N_fit','A_raw'),('B_fit','B_raw'),('N_fit','B_raw'),('N_fit','N_short'),('N_fit','N_end'),('N_fit','N_eq')]:
            if a not in times or r not in times:continue
            d=times[a]-times[r]
            m,lo,hi=ci(d)
            cc.append(dict(noise=pct,interest=a,reference=r,delta=m,lo=lo,hi=hi,wins=(d>0).mean(),ties=(d==0).mean(),losses=(d<0).mean()))
    writecsv('metrics.csv',rows)
    writecsv('contrasts.csv',cc)
    writecsv('gru_seeds.csv',seedrows)
    writecsv('endpoints.csv',initrows)
    writecsv('origins5.csv',percase)
    np.savez_compressed(OUT/'curves.npz',**curves)
    for r in rows:
        if r['noise']==5:print(r['method'],*(round(r[a],4) for a in ['vpt','bad','no_exit','failed','nrmse_40','seconds']))
    for r in cc:
        if r['noise']==5:print(r['interest'],r['reference'],*(round(r[a],4) for a in ['delta','lo','hi','wins']))
    print('TOTAL NUMERICAL FAILURES',sum(r['failed'] for r in rows))
if __name__=='__main__':main()
