"""Invoked by reproduce.py. Figures use individual archived or replayed pairs."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.4,
 'axes.labelsize':8,'axes.edgecolor':'#abb4bd','text.color':'#192c3c',
 'axes.labelcolor':'#182938','xtick.color':'#34495e','ytick.color':'#34495e',
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.7,
 'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':7.4})
ink='#18354f';teal='#00786d';red='#aa4722';purple='#655295'
def clean(ax,axis='y'):
    ax.grid(axis=axis,linewidth=.45,color='#e2e7ea')
    ax.set_axisbelow(True)
def save(f,k):
    f.savefig(out/(k+'.pdf'),metadata={'Creator':'Paired analysis','CreationDate':None,'ModDate':None})
    plt.close(f)
f,ax=plt.subplots(figsize=(3.42,2.21))
f.subplots_adjust(left=.146,bottom=.195,right=.979,top=.966)
u=np.arange(240)*.025
for col,key,name,line in [(ink,'N_raw','Raw pair','--'),(purple,'N_lin','Affine',':'),(red,'analog','Analog (post hoc)','-.'),(teal,'N_fit','Trajectory fit','-')]:
    ax.step(u,(cases[key][:,None]>u).mean(0),where='post',label=name,linewidth=1.55,color=col,ls=line)
ax.set(xlabel='Forecast time (TU)',ylabel='Fraction still within tolerance',xlim=(0,6),ylim=(0,1.025),xticks=range(7),yticks=np.arange(6)/5)
ax.legend(frameon=False,loc='upper right',handlelength=2.7);clean(ax)
save(f,'survival')
f,(a,b)=plt.subplots(1,2,figsize=(7.02,2.33),gridspec_kw={'width_ratios':[1.04,1]})
f.subplots_adjust(left=.165,right=.98,bottom=.203,top=.847,wspace=.31)
L=['N_fit-raw_5','B_fit-B_raw','N_fit-N_lin','N_fit-N_short','N_fit-N_end','N_fit-analog','N_fit-raw_0']
labels=['Raw, selected','Raw, stronger ridge','Affine','Two-point fit','Endpoint only','Analog (post hoc)','Raw, clean input']
a.set_title('(a)  Mean gain relative to each baseline',loc='left',fontweight='bold')
a.axvline(0,color=ink,alpha=.6,lw=.75)
for i,k in enumerate(L):
    r=next(z for z in effects if z['name']==k)
    y=len(L)-1-i;c=teal if not i else red if i in (5,6) else ink
    a.plot([r['lo'],r['hi']],[y,y],color=c,lw=1.45)
    a.scatter(r['mean'],y,s=17,marker='s' if i==5 else 'o',color=c,zorder=3)
    a.text(r['hi']+.045,y,format(r['mean'],'.3f').replace('-','−'),va='center',fontsize=7.1,color=c)
a.set(xlim=(-.24,1.99),ylim=(-.52,6.52),yticks=list(reversed(range(7))),yticklabels=labels,xticks=[0,.5,1,1.5],xlabel='Difference in H (TU)')
clean(a,'x')
b.set_title('(b)  Fit minus analog, 512 pairs',loc='left',fontweight='bold')
d=cases['fit_analog'];v=np.sort(d)
b.step(v,np.arange(1,513)/512,where='post',lw=1.45,color=red)
b.axvline(0,lw=.8,color=ink,ls='--')
b.plot([np.median(d)],[.5],marker='o',ms=4,color=ink)
b.annotate('Median +0.025',xy=(np.median(d),.5),xytext=(.67,.31),fontsize=7.2,arrowprops=dict(arrowstyle='-',color=ink,lw=.7))
b.text(.026,.942,'160 losses\n60 ties\n292 wins',transform=b.transAxes,va='top',fontsize=7.5)
b.set(xlim=(-5.8,5.8),xticks=[-4,-2,0,2,4],ylim=(-.02,1.025),yticks=np.arange(6)/5,xlabel='Paired difference (TU)',ylabel='Cumulative fraction')
clean(b)
save(f,'comparators')
