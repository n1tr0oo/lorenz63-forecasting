"""Produce editable-vector figures in the sibling paper directory."""
from core import *
import csv
os.environ.setdefault('MPLCONFIGDIR',str(D.parent/'mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
dest=D.parent/'paper'
dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.3,'axes.titleweight':'bold','axes.labelsize':7.8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#dde3e7','grid.linewidth':.48,'xtick.major.size':0,'ytick.major.size':0,'text.color':'#122635','axes.labelcolor':'#21303d','xtick.color':'#31434f','ytick.color':'#31434f','lines.linewidth':1.35})
raw='#b2440d'
fitted='#006f77'
lin='#526a99'
ink='#172835'
rows={(int(r['noise']),r['method']):r for r in csv.DictReader((OUT/'metrics.csv').open())}
curves=np.load(OUT/'curves.npz')
tt=np.arange(1,241)*DT
def export(fig,name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.025,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def settime(ax,limit=6):
    ax.set_xlim(0,limit)
    ax.set_xticks(range(limit+1))
    ax.set_xlabel('Forecast lead (time units)')
fig,ax=plt.subplots(2,1,figsize=(3.38,3.18),sharex=True,gridspec_kw={'hspace':.40})
for key,c,ls,lab in [('raw',raw,'--','Raw pair'),('lin',lin,':','Affine'),('fit',fitted,'-','Trajectory fit')]:
    ax[0].step(tt,curves['p5_N_'+key+'_surv'],color=c,ls=ls,where='post',label=lab)
    ax[1].plot(tt,curves['p5_N_'+key+'_nrmse'],color=c,ls=ls)
ax[0].set_ylim(-.02,1.02)
ax[0].set_yticks([0,.25,.5,.75,1])
ax[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax[0].set_title('(a) Forecasts still within tolerance',loc='left',pad=4)
ax[0].legend(frameon=False,loc='upper right',bbox_to_anchor=(1.03,1.1),handlelength=2.5)
ax[0].axvline(2,c='#6a7d87',lw=.7,ls='-.')
ax[1].set_ylim(0,1.56)
ax[1].set_yticks([0,.5,1,1.5])
ax[1].set_title('(b) Pooled normalized RMSE',loc='left',pad=4)
settime(ax[1])
export(fig,'curves')
fig,ax=plt.subplots(1,2,figsize=(7.03,1.88),gridspec_kw={'width_ratios':[.94,1.25],'wspace':.21})
for key,c,m,ls,lab in [('raw',raw,'s','--','Raw'),('lin',lin,'^',':','Affine'),('fit',fitted,'o','-','Trajectory fit')]:
    rr=[rows[(s,'N_'+key)] for s in [0,1,5,10]]
    mean=np.array([float(r['vpt']) for r in rr])
    err=np.abs(np.array([[float(r[k]) for r in rr] for k in ['lower','upper']])-mean)
    ax[0].errorbar([0,1,5,10],mean,yerr=err,ls=ls,c=c,marker=m,label=lab,ms=3.6,capsize=2,lw=1.15,elinewidth=.85)
ax[0].set(xlim=(-.5,10.5),ylim=(.48,5.9),xticks=[0,1,5,10],yticks=[1,2,3,4,5],xlabel='Noise SD (% of training SD)')
ax[0].set_title('(a) Mean capped horizon (time units)',pad=5,loc='left')
ax[0].legend(frameon=False,bbox_to_anchor=(1.05,1.07),loc='upper right')
b=np.load(OUT/'b5.npz')
t=np.load(OUT/'test.npz')
dev=np.load(OUT/'development.npz')
for arr,c,ls,lbl,lw in [(t['target'],ink,'-','Truth',1.85),(b['N_raw'],raw,'--','Raw',1.08),(b['N_fit'],fitted,':','Trajectory fit',1.65)]:
    ax[1].plot(tt,arr[0,:,0]*dev['sd'][0]+dev['mu'][0],c=c,ls=ls,label=lbl,lw=lw)
ax[1].set_title('(b) First test case, x coordinate at 5% noise',pad=5,loc='left')
ax[1].set(ylim=(-21,25),yticks=[-15,0,15])
ax[1].legend(frameon=False,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.05),columnspacing=1.2)
settime(ax[1])
export(fig,'trajectory')
# Supplementary mechanistic contrasts, entirely on the same horizon scale.
fig,ax=plt.subplots(figsize=(3.33,1.85))
rr=[r for r in csv.DictReader((OUT/'contrasts.csv').open()) if r['noise']=='5' and r['interest']=='N_fit']
def diff(label):
    r=next(r for r in rr if r['reference']==label)
    return [float(r[k]) for k in ('delta','lo','hi')]
analog=next(csv.DictReader((OUT/'analog.csv').open()))
contrasts=[('Raw pair',diff('N_raw')),('Raw, higher ridge',diff('B_raw')),('Affine, eight points',diff('N_lin')),('Endpoint only',diff('N_end')),('Two-point fit',diff('N_short')),('Analog, eight points',[float(analog[k]) for k in ('fit_minus_analog','lo','hi')]),('Known equations',diff('K_eq'))]
ax.grid(False)
ax.grid(axis='x',color='#d7e0e6',lw=.55)
ax.axvline(0,lw=.9,c=ink)
for i,(label,(m,l,h)) in enumerate(contrasts):
    y=len(contrasts)-1-i
    col=fitted if i==0 else lin
    ax.errorbar([m],[y],xerr=np.array([[m-l],[h-m]]),fmt='o' if i==0 else 's',color=col,ms=3.6,capsize=2)
ax.set_yticks(range(len(contrasts)),[q[0] for q in contrasts[::-1]])
ax.set_xticks([0,.5,1,1.5])
ax.set_xlim(-.09,1.55)
ax.set_ylim(-.6,len(contrasts)-.4)
ax.set_xlabel('Fitted NVAR minus comparator (time units)')
export(fig,'contrasts')
